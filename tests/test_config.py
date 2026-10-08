"""Tests for config and prompt loading and cross-validation."""

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from longform_writer.config import ConfigError, load_workspace
from longform_writer.genres import SHIPPED_GENRES
from longform_writer.prompts import has_guidance_slot
from longform_writer.ui import _guidance_slots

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
        "chapters",
        "title",
    ]
    assert workspace.config.planner_model in workspace.config.models
    assert workspace.config.writer_model in workspace.config.models


def test_shipped_genres_guide_prompts_with_a_slot():
    # what an upgraded database gets (see db._add_shipped_genres): the Genres tab has a box
    # for all their guidance
    slots = {name for name, _ in _guidance_slots(load_workspace(REPO_ROOT / "config.yaml"))}
    assert {genre.name for genre in SHIPPED_GENRES} >= {"Space Western", "Erotica"}
    assert all(set(genre.guidance) <= slots for genre in SHIPPED_GENRES)


def test_genres_file_is_refused(tmp_path: Path):
    config = "genres_file: genres.yaml\n" + MINIMAL_CONFIG
    with pytest.raises(ConfigError, match="genres are kept in the database now"):
        load_workspace(write_workspace(tmp_path, config=config))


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


def test_old_default_model_says_what_replaced_it(tmp_path: Path):
    config = MINIMAL_CONFIG.replace(
        "planner_model: test/default\nwriter_model: test/default", "default_model: test/default"
    )
    with pytest.raises(ConfigError, match="`default_model` is now two settings"):
        load_workspace(write_workspace(tmp_path, config=config))


def test_unknown_step_key_is_rejected(tmp_path: Path):
    config = MINIMAL_CONFIG.replace("    temperature: 0.3", "    temprature: 0.3")
    with pytest.raises(ConfigError, match="temprature"):
        load_workspace(write_workspace(tmp_path, config=config))


def test_custom_step_can_use_a_differently_named_prompt(tmp_path: Path):
    config = MINIMAL_CONFIG + "  titles:\n    prompt: title_maker\n    label: Titles\n"
    prompts = {**MINIMAL_PROMPTS, "title_maker": "Title each chapter."}
    workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=prompts))
    titles = workspace.config.steps[-1]
    assert titles.prompt_names == ("title_maker",)
    assert titles.label == "Titles"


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


class TestEditorAndRevise:
    def test_shipped_editor_sees_the_final_plan_and_characters(self):
        editor = load_workspace(REPO_ROOT / "config.yaml").config.editor
        assert (editor.context_steps, editor.recent_chapters) == (["final_plan", "characters"], 2)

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


def test_revise_story_prompt_is_required_and_checked(tmp_path: Path):
    prompts = {k: v for k, v in MINIMAL_PROMPTS.items() if k != "revise_story"}
    with pytest.raises(ConfigError, match=r"prompt file 'revise_story'.md \(.*\) not found"):
        load_workspace(write_workspace(tmp_path, prompts=prompts))
    prompts = {**MINIMAL_PROMPTS, "revise_story": "Revise chapter {chapter_number}."}
    with pytest.raises(ConfigError, match=r"prompt 'revise_story': unknown placeholder"):
        load_workspace(write_workspace(tmp_path / "bad", prompts=prompts))
