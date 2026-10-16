"""Tests for config, prompt and genre loading and cross-validation."""

import re
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest

from longform_writer.config import ConfigError, load_workspace
from longform_writer.genres import Genre, load_genres
from longform_writer.prompts import has_guidance_slot

from .conftest import (
    MINIMAL_CONFIG,
    MINIMAL_PROMPTS,
    REPO_ROOT,
    TITLE_CONFIG,
    TITLE_PROMPTS,
    write_workspace,
)

if TYPE_CHECKING:
    from longform_writer.config import ReasoningEffort, Workspace


def test_shipped_workspace_loads():
    workspace = load_workspace(REPO_ROOT / "config.yaml")
    assert [s.name for s in workspace.config.steps] == [
        "brainstorm",
        "plan",
        "critique",
        "final_plan",
        "characters",
        "lore_brief",
        "chapters",
        "title",
    ]
    assert workspace.config.planner_model in workspace.config.models
    assert workspace.config.writer_model in workspace.config.models
    assert "Space Western" in workspace.genres


def test_shipped_models_take_their_own_reasoning():
    config = load_workspace(REPO_ROOT / "config.yaml").config
    assert set(config.model_efforts) == set(config.models)  # each lists its efforts
    for model_id, settings in config.models.items():
        own = settings.get("openrouter_reasoning", {})
        if "effort" in own:
            assert config.effort_problem(model_id, own["effort"]) is None
        if own.get("enabled") is False:
            assert config.effort_problem(model_id, "none") is None


class TestModelEfforts:
    EFFORTS_CONFIG = MINIMAL_CONFIG.replace(
        "  test/other:\n", "  test/other:\n    efforts: [none, low]\n"
    )

    def test_listed_under_a_model_and_not_sent_with_it(self, tmp_path: Path):
        config = load_workspace(write_workspace(tmp_path, config=self.EFFORTS_CONFIG)).config
        assert config.models["test/other"] == {"openrouter_reasoning": {"effort": "low"}}
        assert config.model_efforts == {"test/other": ("none", "low")}
        assert config.effort_problem("test/other", "high") == (
            "test/other takes reasoning none, low, not high"
        )
        fine: list[tuple[str, ReasoningEffort | None]] = [
            ("test/other", "low"),
            ("test/other", None),  # the model's own
            ("x/y", "high"),  # unlisted: any
        ]
        for model_id, effort in fine:
            assert config.effort_problem(model_id, effort) is None

    def test_unknown_effort_is_rejected(self, tmp_path: Path):
        config = self.EFFORTS_CONFIG.replace("[none, low]", "[low, extreme]")
        with pytest.raises(ConfigError, match="model_efforts"):
            load_workspace(write_workspace(tmp_path, config=config))

    def test_not_listed_apart_from_the_models(self, tmp_path: Path):
        config = MINIMAL_CONFIG + "model_efforts:\n  test/other: [low]\n"
        with pytest.raises(ConfigError, match="under it in `models`"):
            load_workspace(write_workspace(tmp_path, config=config))


class TestForcedToolChoice:
    def test_set_under_a_model_and_not_sent_with_it(self, tmp_path: Path):
        config = MINIMAL_CONFIG.replace(
            "  test/other:\n", "  test/other:\n    forced_tool_choice: false\n"
        )
        loaded = load_workspace(write_workspace(tmp_path, config=config)).config
        assert loaded.models["test/other"] == {"openrouter_reasoning": {"effort": "low"}}
        assert loaded.model_forced_tool_choice == {"test/other": False}

    def test_not_set_apart_from_the_models(self, tmp_path: Path):
        config = MINIMAL_CONFIG + "model_forced_tool_choice:\n  test/other: false\n"
        with pytest.raises(ConfigError, match="forced_tool_choice` under it in `models`"):
            load_workspace(write_workspace(tmp_path, config=config))

    def test_must_be_true_or_false(self, tmp_path: Path):
        config = MINIMAL_CONFIG.replace(
            "  test/other:\n", "  test/other:\n    forced_tool_choice: sometimes\n"
        )
        with pytest.raises(ConfigError, match="model_forced_tool_choice"):
            load_workspace(write_workspace(tmp_path, config=config))


def test_empty_step_values_mean_defaults(workspace: Workspace):
    brainstorm = workspace.config.steps[0]
    assert brainstorm.prompt_names == ("brainstorm",)
    assert brainstorm.label == "Brainstorm"
    assert brainstorm.config.model is None
    assert workspace.config.models["test/default"] == {}


def test_chapters_step_uses_default_chapter_prompts(workspace: Workspace):
    chapters = workspace.config.steps[-1]
    assert chapters.is_chapters
    assert chapters.prompt_names == ("chapter_first", "chapter", "chapter_last")


def test_relative_paths_resolve_against_config_dir(tmp_path: Path):
    workspace = load_workspace(write_workspace(tmp_path))
    assert workspace.config.prompts_dir == tmp_path / "prompts"
    assert workspace.config.database_path == tmp_path / "data" / "longform.db"


def test_paths_are_absolute_for_a_relative_config_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    write_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = load_workspace(Path("config.yaml")).config
    assert config.exports_dir.is_absolute()
    assert config.exports_dir == tmp_path.resolve() / "data" / "exports"


def test_missing_prompt_file_is_reported(tmp_path: Path):
    prompts = {k: v for k, v in MINIMAL_PROMPTS.items() if k != "plan"}
    with pytest.raises(ConfigError, match=r"step 'plan': prompt file 'plan'.md not found"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))


def test_unknown_placeholder_is_reported(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Plan for {protagonist}."}
    with pytest.raises(ConfigError, match=r"unknown placeholder \{protagonist\}"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))


def test_chapter_number_only_allowed_in_chapter_prompts(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Plan chapter {chapter_number}."}
    with pytest.raises(ConfigError, match=r"unknown placeholder \{chapter_number\}"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))


def test_placeholder_nested_in_format_spec_is_checked(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Plan {story_prompt:{protagonist}}."}
    with pytest.raises(ConfigError, match=r"unknown placeholder \{protagonist\}"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))


def test_unbalanced_braces_are_reported(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Use JSON like {this"}
    with pytest.raises(ConfigError, match="malformed placeholder"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))


@pytest.mark.parametrize(
    "pipeline",
    [
        "pipeline:\n  brainstorm:\n",
        "pipeline:\n  brainstorm:\n  a:\n    type: chapters\n  b:\n    type: chapters\n",
    ],
)
def test_pipeline_requires_exactly_one_chapters_step(tmp_path: Path, pipeline: str):
    config = MINIMAL_CONFIG.split("pipeline:")[0] + pipeline
    with pytest.raises(ConfigError, match="exactly one `type: chapters` step"):
        load_workspace(write_workspace(tmp_path, config=config))


@pytest.mark.parametrize(
    ("old", "moved"),
    [
        ("default_model: test/default\n", "`default_model` -> `planner.model and writer.model`"),
        ("planner_model: test/default\n", "`planner_model` -> `planner.model`"),
        ("writer_model: test/default\n", "`writer_model` -> `writer.model`"),
        ("generation:\n  writer_reasoning: none\n", "`generation.writer_reasoning` -> "),
        ("generation:\n  http_retries: 1\n", "`generation.http_retries` -> `retries.http`"),
    ],
)
def test_old_keys_say_where_they_moved(tmp_path: Path, old: str, moved: str):
    # a generation key goes in the existing block; the others, at the top
    if old.startswith("generation:"):
        config = MINIMAL_CONFIG.replace("generation:\n", old)
    else:
        config = old + MINIMAL_CONFIG
    with pytest.raises(ConfigError, match="settings have moved: " + re.escape(moved)):
        load_workspace(write_workspace(tmp_path, config=config))


def test_roles_and_retries_make_a_runs_defaults(tmp_path: Path):
    config = MINIMAL_CONFIG.replace(
        "writer:\n  model: test/default\n", "writer:\n  model: test/default\n  reasoning: none\n"
    )
    defaults = load_workspace(write_workspace(tmp_path, config=config)).config.run_defaults
    assert (defaults.planner_reasoning, defaults.writer_reasoning) == (None, "none")
    assert (defaults.n_chapters, defaults.min_response_chars) == (3, 5)
    assert (defaults.content_retries, defaults.http_retries) == (3, 2)
    assert defaults.retry_backoff_seconds == 1


@pytest.mark.parametrize(
    ("addition", "problem"),
    [
        ("planner:\n  model: test/other\n  reasoning: xhigh\n", "planner: test/other takes"),
        ("editor:\n  model: test/other\n  reasoning: max\n", "editor: test/other takes"),
        # the plan's own model, with the planner's reasoning
        ("planner:\n  model: test/default\n  reasoning: high\n", "pipeline.plan: test/other"),
    ],
)
def test_a_default_effort_its_model_doesnt_take_is_refused(
    tmp_path: Path, addition: str, problem: str
):
    config = MINIMAL_CONFIG.replace(
        "  test/other:\n", "  test/other:\n    efforts: [none, low]\n"
    ).replace("planner:\n  model: test/default\n", "")
    if not addition.startswith("planner"):
        config = "planner:\n  model: test/default\n" + config
    with pytest.raises(ConfigError, match=re.escape(problem)):
        load_workspace(write_workspace(tmp_path, config=addition + config))


def test_a_title_steps_effort_is_checked_against_the_writer(tmp_path: Path):
    config = MINIMAL_CONFIG.replace(
        "  test/other:\n", "  test/other:\n    efforts: [none, low]\n"
    ).replace("writer:\n  model: test/default\n", "writer:\n  model: test/other\n")
    config += "  title:\n    type: title\n    reasoning: high\n"
    with pytest.raises(ConfigError, match=r"pipeline\.title: test/other takes"):
        load_workspace(write_workspace(tmp_path, config=config))


def test_unknown_step_key_is_rejected(tmp_path: Path):
    config = MINIMAL_CONFIG.replace("    temperature: 0.3", "    temprature: 0.3")
    with pytest.raises(ConfigError, match="temprature"):
        load_workspace(write_workspace(tmp_path, config=config))


def test_guidance_for_unknown_prompt_is_reported(tmp_path: Path):
    genres = "Noir:\n  steps:\n    epilogue: Something.\n"
    with pytest.raises(ConfigError, match="guidance for 'epilogue'"):
        load_workspace(write_workspace(tmp_path, genres=genres))


def test_guidance_for_prompt_without_slot_is_reported(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Make the plan."}
    genres = "Noir:\n  steps:\n    plan: Be bleak.\n"
    with pytest.raises(ConfigError, match=r"no \{genre_guidance\} slot"):
        load_workspace(write_workspace(tmp_path, prompts=prompts, genres=genres))


def test_custom_step_can_use_a_differently_named_prompt(tmp_path: Path):
    config = MINIMAL_CONFIG + "  titles:\n    prompt: title_maker\n    label: Titles\n"
    prompts = {**MINIMAL_PROMPTS, "title_maker": "Title each chapter."}
    workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=prompts))
    titles = workspace.config.steps[-1]
    assert titles.prompt_names == ("title_maker",)
    assert titles.label == "Titles"


class TestLoadGenres:
    def test_keeps_order_and_drops_blank_guidance(self, tmp_path: Path):
        path = tmp_path / "genres.yaml"
        path.write_text(
            "Zeta:\n  example: A prompt.\n  steps:\n    brainstorm: z\n    plan: '  '\n"
            "Alpha:\n"
            "Mid:\n  steps:\n"
        )
        genres = load_genres(path)
        assert list(genres) == ["Zeta", "Alpha", "Mid"]
        assert genres["Zeta"] == Genre(example="A prompt.", steps={"brainstorm": "z"})
        assert genres["Alpha"] == Genre()
        assert genres["Mid"] == Genre()

    def test_blank_example_and_background_are_none(self, tmp_path: Path):
        path = tmp_path / "genres.yaml"
        path.write_text("Noir:\n  example: '  '\n  background:\n")
        assert load_genres(path)["Noir"] == Genre()

    def test_background(self, tmp_path: Path):
        path = tmp_path / "genres.yaml"
        path.write_text("Noir:\n  background: |\n    The city never forgets.\n")
        assert load_genres(path)["Noir"].background == "The city never forgets."

    @pytest.mark.parametrize(
        "content",
        [
            "Noir:\n  steps:\n    brainstorm: [a, b]\n",
            "Noir:\n  brainstorm: Old flat format.\n",  # guidance must be under steps
        ],
    )
    def test_rejects_invalid_genres(self, tmp_path: Path, content: str):
        path = tmp_path / "genres.yaml"
        path.write_text(content)
        with pytest.raises(ValueError, match="Invalid genres file"):
            load_genres(path)

    def test_shipped_genres_all_have_examples(self):
        genres = load_genres(REPO_ROOT / "genres.yaml")
        assert genres
        assert all(genre.example for genre in genres.values())


class TestTitleStep:
    def test_title_step_after_chapters(self, title_workspace: Workspace):
        title = title_workspace.config.steps[-1]
        assert (title.name, title.config.type, title.prompt_names) == ("title", "title", ("title",))

    def test_title_step_must_follow_chapters(self, tmp_path: Path):
        config = MINIMAL_CONFIG.replace("pipeline:\n", "pipeline:\n  title:\n    type: title\n")
        with pytest.raises(ConfigError, match="must come after the chapters step"):
            load_workspace(write_workspace(tmp_path, config=config, prompts=TITLE_PROMPTS))

    def test_at_most_one_title_step(self, tmp_path: Path):
        config = TITLE_CONFIG + "  blurb:\n    type: title\n"
        with pytest.raises(ConfigError, match="at most one `type: title` step"):
            load_workspace(write_workspace(tmp_path, config=config, prompts=TITLE_PROMPTS))


class TestLore:
    LORE_PROMPTS: ClassVar = {**MINIMAL_PROMPTS, "brief": "Brief.", "more": "More."}

    def test_the_lore_step_must_come_before_the_chapters(self, tmp_path: Path):
        config = MINIMAL_CONFIG + "  brief:\n    type: lore\n"
        with pytest.raises(ConfigError, match="must come before the chapters step"):
            load_workspace(write_workspace(tmp_path, config=config, prompts=self.LORE_PROMPTS))

    def test_at_most_one_lore_step(self, tmp_path: Path):
        steps = "  brief:\n    type: lore\n  more:\n    type: lore\n  chapters:\n"
        config = MINIMAL_CONFIG.replace("  chapters:\n", steps)
        with pytest.raises(ConfigError, match="at most one `type: lore` step"):
            load_workspace(write_workspace(tmp_path, config=config, prompts=self.LORE_PROMPTS))

    def test_lore_folders_are_relative_to_the_config(self, tmp_path: Path):
        config = MINIMAL_CONFIG + (
            "lore:\n"
            "  - name: World\n    path: ../world\n    glossary: glossary.md\n"
            "  - name: Home\n    path: ~/world\n"
        )
        world, home = load_workspace(write_workspace(tmp_path, config=config)).config.lore
        assert (world.name, world.path, world.glossary) == (
            "World",
            tmp_path.parent / "world",
            "glossary.md",
        )
        assert (home.path, home.glossary) == (Path.home() / "world", None)

    def test_there_is_no_lore_by_default(self, tmp_path: Path):
        config = load_workspace(write_workspace(tmp_path)).config
        assert (config.lore, config.find_lore("World")) == ([], None)

    @pytest.mark.parametrize(
        ("names", "error"),
        [(["World", "World"], "must be unique"), (["None"], "choice of no lore")],
    )
    def test_lore_names_must_be_unique_and_not_none(
        self, tmp_path: Path, names: list[str], error: str
    ):
        entries = "".join(f"  - name: {name}\n    path: lore\n" for name in names)
        with pytest.raises(ConfigError, match=error):
            load_workspace(write_workspace(tmp_path, config=MINIMAL_CONFIG + "lore:\n" + entries))


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("Write.\n\n{genre_guidance}", True),
        ("Write {genre_guidance:>10}.", True),
        ("Literal braces: {{genre_guidance}}", False),
        ("No slot here.", False),
        ("Malformed {genre_guidance", False),
    ],
)
def test_has_guidance_slot(template: str, expected: bool):
    assert has_guidance_slot(template) is expected


def test_escaped_guidance_slot_is_not_a_slot(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Make the plan. Literal: {{genre_guidance}}"}
    genres = "Noir:\n  steps:\n    plan: Be bleak.\n"
    with pytest.raises(ConfigError, match=r"no \{genre_guidance\} slot"):
        load_workspace(write_workspace(tmp_path, prompts=prompts, genres=genres))


class TestEditorAndRevise:
    def test_shipped_editor_sees_the_final_plan_characters_and_lore_brief(self):
        editor = load_workspace(REPO_ROOT / "config.yaml").config.editor
        assert (editor.context_steps, editor.recent_chapters) == (
            ["final_plan", "characters", "lore_brief"],
            2,
        )

    def test_shipped_sequel_carries_the_characters(self):
        sequel = load_workspace(REPO_ROOT / "config.yaml").config.sequel
        assert sequel.context_steps == ["characters"]

    @pytest.mark.parametrize("key", ["editor", "sequel"])
    @pytest.mark.parametrize("step", ["chapters", "epilogue"])
    def test_context_steps_must_come_before_the_chapters(self, tmp_path: Path, key: str, step: str):
        config = MINIMAL_CONFIG + f"{key}:\n  context_steps: [plan, {step}]\n"
        with pytest.raises(
            ConfigError, match=rf"{key}.context_steps .* before the chapters, found \['{step}'\]"
        ):
            load_workspace(write_workspace(tmp_path, config=config))

    @pytest.mark.parametrize("name", ["editor", "revise"])
    def test_prompt_file_is_required(self, tmp_path: Path, name: str):
        prompts = {k: v for k, v in MINIMAL_PROMPTS.items() if k != name}
        with pytest.raises(ConfigError, match=rf"prompt file '{name}'.md \(.*\) not found"):
            load_workspace(write_workspace(tmp_path, prompts=prompts))

    @pytest.mark.parametrize(
        ("name", "template", "bad"),
        [
            ("editor", "Edit chapter {chapter_number}.", "chapter_number"),
            ("revise", "Revise for {story_prompt}: {feedback}", "story_prompt"),
        ],
    )
    def test_placeholders_are_checked(self, tmp_path: Path, name: str, template: str, bad: str):
        prompts = {**MINIMAL_PROMPTS, name: template}
        with pytest.raises(ConfigError, match=rf"prompt '{name}': unknown placeholder \{{{bad}\}}"):
            load_workspace(write_workspace(tmp_path, prompts=prompts))

    def test_genres_can_guide_the_editor(self, tmp_path: Path):
        prompts = {**MINIMAL_PROMPTS, "editor": "Edit it.\n\n{genre_guidance}"}
        genres = "Noir:\n  steps:\n    editor: Keep the slang.\n"
        workspace = load_workspace(write_workspace(tmp_path, prompts=prompts, genres=genres))
        assert workspace.genres["Noir"].steps == {"editor": "Keep the slang."}


def test_revise_story_prompt_is_required_and_checked(tmp_path: Path):
    prompts = {k: v for k, v in MINIMAL_PROMPTS.items() if k != "revise_story"}
    with pytest.raises(ConfigError, match=r"prompt file 'revise_story'.md \(.*\) not found"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))
    prompts = {**MINIMAL_PROMPTS, "revise_story": "Revise chapter {chapter_number}."}
    with pytest.raises(ConfigError, match=r"prompt 'revise_story': unknown placeholder"):
        load_workspace(write_workspace(tmp_path / "bad", prompts=prompts))
