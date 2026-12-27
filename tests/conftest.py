"""Shared pytest fixtures for longform_writer test suite."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from pydantic_ai import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
    models,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.db import Repository
from longform_writer.domain import Genre, NewRun
from longform_writer.pipeline import plan_editor, plan_steps

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from longform_writer.config import EditorStyle, Workspace
    from longform_writer.domain import EditorSettings, PlannedStep, RunMode

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
models.ALLOW_MODEL_REQUESTS = False

REPO_ROOT = Path(__file__).parent.parent

MINIMAL_CONFIG = """\
models:
  test/default:
  test/other:
    openrouter_reasoning: {effort: low}
planner:
  model: test/default
writer:
  model: test/default
generation:
  n_chapters: 3
  temperature: 0.7
  min_p: 0.1
  min_response_chars: 5
retries:
  content: 3
  http: 2
  backoff_seconds: 1
pipeline:
  brainstorm:
  plan:
    model: test/other
    temperature: 0.3
  chapters:
    type: chapters
"""

MINIMAL_PROMPTS = {
    "brainstorm": "Genre: {genre_name}\n\n{genre_guidance}\n\n{background_context}\n\n"
    "Prompt: {story_prompt}\nPlan {n_chapters} chapters of {words_per_chapter} words.",
    "plan": "Make the plan.\n\n{genre_guidance}",
    "chapter_first": "Write chapter 1.\n\n{genre_guidance}",
    "chapter": "Write chapter {chapter_number}.\n\n{genre_guidance}",
    "chapter_last": "Finish with chapter {chapter_number}.\n\n{genre_guidance}",
    "editor": "Edit this {genre_name} chapter.",
    "editor_deslop": "De-slop this {genre_name} chapter.",
    "chapter_title": "Title chapter {chapter_number} of {story_title}.\n\n{chapter}",
    "revise": "Revise it: {feedback}",
    "revise_story": "Revise this {genre_name} story.",
}

NOIR = Genre(
    "Noir",
    context_name="Noir",
    background="The city never forgets.",
    guidance={"brainstorm": "Rain and regret.", "chapter_last": "End badly."},
)
PLAIN = Genre("Plain", context_name="Plain")
# the `repo` fixture's genres
GENRES = {genre.name: genre for genre in (NOIR, PLAIN)}


def write_workspace(
    root: Path,
    *,
    config: str = MINIMAL_CONFIG,
    prompts: dict[str, str] | None = None,
) -> Path:
    """Write a config dir to `root` and return the config.yaml path."""
    (root / "prompts").mkdir(parents=True, exist_ok=True)
    for name, text in (MINIMAL_PROMPTS if prompts is None else prompts).items():
        (root / "prompts" / f"{name}.md").write_text(text)
    config_path = root / "config.yaml"
    config_path.write_text(config)
    return config_path


def make_steps(
    workspace: Workspace,
    *,
    genre: str = "Noir",
    overrides: dict[str, str] | None = None,
    n_chapters: int | None = None,
    background: str = "",
) -> list[PlannedStep]:
    settings = workspace.config.run_defaults
    if n_chapters is not None:
        settings = settings.model_copy(update={"n_chapters": n_chapters})
    return plan_steps(
        workspace,
        genre_name=genre,
        story_prompt="  A detective who is also the victim.  ",
        planner_model="run/model",
        writer_model="run/model",
        settings=settings,
        model_overrides=overrides,
        genre_guidance=GENRES[genre].guidance,
        background=background,
    )


def create_run(
    repo: Repository,
    workspace: Workspace,
    run_id: str = "run1",
    *,
    mode: RunMode = "one-shot",
    editor: EditorSettings | None = None,
) -> str:
    steps = make_steps(workspace)
    repo.create_run(
        NewRun(
            id=run_id,
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance=NOIR.guidance,
            story_prompt="A detective who is also the victim.",
            settings=workspace.config.run_defaults,
            mode=mode,
            editor=editor,
            genre_id=NOIR.id,
        ),
        steps,
    )
    return run_id


def make_editor(
    workspace: Workspace, model_id: str = "ed/model", style: EditorStyle = "standard"
) -> EditorSettings:
    return plan_editor(
        workspace,
        model_id=model_id,
        genre_name="Noir",
        story_prompt="A detective who is also the victim.",
        settings=workspace.config.run_defaults,
        style=style,
    )


def finish_run(repo: Repository, run_id: str = "run1") -> None:
    """Mark pending steps done (titles in the old title-and-teaser format), run completed."""
    for record in repo.get_steps(run_id):
        if record.status == "done":
            continue
        output = "Title: Old\nTeaser: Old." if record.step.kind == "title" else "Done."
        repo.promote_step(run_id, record.step.index, output=output)
    repo.set_status(run_id, "completed")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return load_workspace(write_workspace(tmp_path))


# with a max_tokens, which MINIMAL_CONFIG leaves unset (no limit)
CAPPED_CONFIG = MINIMAL_CONFIG.replace("  n_chapters: 3\n", "  n_chapters: 3\n  max_tokens: 8000\n")


@pytest.fixture
def capped_workspace(tmp_path: Path) -> Workspace:
    """A workspace whose runs have `max_tokens: 8000`."""
    return load_workspace(write_workspace(tmp_path, config=CAPPED_CONFIG))


TITLE_CONFIG = MINIMAL_CONFIG + "  title:\n    type: title\n"
TITLE_PROMPTS = {**MINIMAL_PROMPTS, "title": "Title it.\n\n{genre_guidance}"}
TITLE_REPLY = """\
Title: The Last Witness
Teaser: She solved every case but her own.
Synopsis:
A detective investigates her own murder.

She names the killer in the last chapter.
Author's notes:
Noir, rain and regret. The city is a character."""


@pytest.fixture
def title_workspace(tmp_path: Path) -> Workspace:
    """A workspace whose pipeline ends with a `type: title` step."""
    return load_workspace(write_workspace(tmp_path, config=TITLE_CONFIG, prompts=TITLE_PROMPTS))


def title_llm() -> FakeLLM:
    """Echoes prompts, but answers the title prompt in the expected format."""
    return FakeLLM(reply=lambda _m, p: TITLE_REPLY if p.startswith("Title it") else p)


@pytest.fixture
def repo(tmp_path: Path) -> Repository:
    """A new database, with GENRES."""
    repository = Repository(tmp_path / "data" / "test.db")
    for genre in GENRES.values():
        repository.save_genre(genre)
    return repository


type Edits = list[dict[str, str]]
type Reply = Mapping[str, object]  # the Revise chat's structured reply


@dataclass
class FakeLLM:
    """
    Model factory producing FunctionModels that record every call.

    Writer calls get `reply(model_id, prompt)`. Calls with an output tool get structured
    replies: the editor's `edits(editor_message)`, and the Revise chat's
    `revise(user_message)` (a `{message, edits}` dict).
    """

    calls: list[tuple[str, list[ModelMessage]]] = field(default_factory=list)
    reply: Callable[[str, str], str] = lambda model_id, prompt: f"[{model_id}] {prompt}"
    edits: Callable[[str], Edits] = lambda _message: []
    editor_calls: list[tuple[str, list[ModelMessage]]] = field(default_factory=list)
    revise: Callable[[str], Reply] = lambda _message: {"message": "OK.", "edits": []}
    revise_calls: list[tuple[str, list[ModelMessage]]] = field(default_factory=list)

    def __call__(self, model_id: str) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if info.output_tools:
                tool = info.output_tools[0]
                if "message" in tool.parameters_json_schema.get("properties", {}):
                    self.revise_calls.append((model_id, messages))
                    args = dict(self.revise(user_prompts(messages)[-1]))
                else:
                    self.editor_calls.append((model_id, messages))
                    args = {"edits": self.edits(user_prompts(messages)[-1])}
                return ModelResponse(parts=[ToolCallPart(tool.name, args)])
            self.calls.append((model_id, messages))
            return ModelResponse(parts=[TextPart(self.reply(model_id, last_prompt(messages)))])

        return FunctionModel(respond, model_name=model_id)


def user_prompts(messages: list[ModelMessage]) -> list[str]:
    """Every user prompt in a conversation, in order."""
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def last_prompt(messages: list[ModelMessage]) -> str:
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    part = request.parts[-1]
    assert isinstance(part, UserPromptPart)
    assert isinstance(part.content, str)
    return part.content


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
