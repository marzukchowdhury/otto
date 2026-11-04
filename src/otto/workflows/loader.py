"""Workflow specs.

A workflow is a YAML file::

    name: price_compare
    title: Compare a product's price across shops
    inputs:
      product: {description: Product to look for, required: true}
      shops: {description: Comma-separated shop URLs, required: true}
    task: |
      Find "{product}" on each of these shops: {shops} ...
    safety: {confirm_policy: deny}
    budget: {max_steps: 25, max_cost_usd: 0.75}

Workflows are found in the built-in folder, ``./workflows`` and ``<data_dir>/workflows``
(later folders override earlier ones by name).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from otto.config import OttoSettings
from otto.llm.base import LLMProvider, Message, ToolSpec

BUILTIN_DIR = Path(__file__).parent / "builtin"


class WorkflowInput(BaseModel):
    description: str = ""
    required: bool = False
    default: str | None = None
    example: str | None = None


class Workflow(BaseModel):
    name: str
    title: str = ""
    description: str = ""
    inputs: dict[str, WorkflowInput] = Field(default_factory=dict)
    task: str
    start_url: str | None = None
    safety: dict[str, Any] = Field(default_factory=dict)
    budget: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    path: str | None = Field(None, exclude=True)

    def resolve_inputs(self, given: dict[str, str]) -> dict[str, str]:
        unknown = set(given) - set(self.inputs)
        if unknown:
            raise ValueError(f"Unknown input(s) for {self.name}: {', '.join(sorted(unknown))}")
        values: dict[str, str] = {}
        for key, spec in self.inputs.items():
            value = given.get(key, spec.default)
            if value is None or str(value).strip() == "":
                if spec.required:
                    raise ValueError(f"Missing required input {key!r}: {spec.description}")
                value = ""
            values[key] = str(value)
        return values

    def render_task(self, given: dict[str, str]) -> str:
        return _fill(self.task, self.resolve_inputs(given)).strip()

    def render_start_url(self, given: dict[str, str]) -> str | None:
        return (
            _fill(self.start_url, self.resolve_inputs(given)).strip() or None
            if self.start_url
            else None
        )

    def apply(self, settings: OttoSettings, given: dict[str, str] | None = None) -> OttoSettings:
        """Return settings with this workflow's safety and budget overrides layered on top."""
        values = self.resolve_inputs(given or {})
        safety = {k: _fill(v, values) if isinstance(v, str) else v for k, v in self.safety.items()}
        if isinstance(safety.get("allowed_domains"), list):
            safety["allowed_domains"] = [_fill(d, values) for d in safety["allowed_domains"]]
        return settings.model_copy(
            update={
                "safety": settings.safety.model_copy(update=_coerce(settings.safety, safety)),
                "budget": settings.budget.model_copy(update=self.budget),
            }
        )


def _coerce(model: BaseModel, update: dict[str, Any]) -> dict[str, Any]:
    """Validate an update dict through the model so strings like 'a.com,b.com' become lists."""
    return (
        type(model).model_validate({**model.model_dump(), **update}).model_dump(include=set(update))
    )


class _SafeDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _fill(template: str, values: dict[str, str]) -> str:
    return template.format_map(_SafeDict(values))


def _search_dirs(settings: OttoSettings | None = None) -> list[Path]:
    dirs = [BUILTIN_DIR, Path.cwd() / "workflows"]
    if settings is not None:
        dirs.append(settings.data_dir / "workflows")
    return dirs


def list_workflows(settings: OttoSettings | None = None) -> dict[str, Workflow]:
    found: dict[str, Workflow] = {}
    for folder in _search_dirs(settings):
        if folder.is_dir():
            for path in sorted(folder.glob("*.y*ml")):
                wf = _load_file(path)
                found[wf.name] = wf
    return found


def load_workflow(name_or_path: str, settings: OttoSettings | None = None) -> Workflow:
    path = Path(name_or_path)
    if path.suffix in {".yaml", ".yml"} and path.exists():
        return _load_file(path)
    workflows = list_workflows(settings)
    if name_or_path not in workflows:
        raise KeyError(
            f"No workflow named {name_or_path!r}. Available: {', '.join(sorted(workflows))}"
        )
    return workflows[name_or_path]


def _load_file(path: Path) -> Workflow:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("name", path.stem)
    wf = Workflow.model_validate(data)
    wf.path = str(path)
    return wf


# ---------------------------------------------------------------------- natural language
_SAVE_TOOL = ToolSpec(
    name="save_workflow",
    description="Save the workflow spec.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "snake_case identifier"},
            "title": {"type": "string"},
            "description": {"type": "string"},
            "inputs": {
                "type": "object",
                "description": "Map of input name -> {description, required, default, example}.",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "required": {"type": "boolean"},
                        "default": {"type": "string"},
                        "example": {"type": "string"},
                    },
                },
            },
            "task": {
                "type": "string",
                "description": "Detailed task instructions for the browser agent, with {input_name} placeholders. "
                "Say what to collect, where to save deliverables (write_file) and what to return in done().",
            },
            "start_url": {"type": "string"},
            "allowed_domains": {"type": "array", "items": {"type": "string"}},
            "max_steps": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "title", "task", "inputs"],
    },
)


async def draft_workflow(description: str, llm: LLMProvider, out_dir: Path) -> Path:
    """Turn a plain-English description into a workflow YAML file (for the user to review)."""
    response = await llm.complete(
        system="You design reusable workflows for Otto, a browser agent. Write precise, safe task "
        "instructions: never send, submit or pay unless the description explicitly says so, and draft "
        "messages rather than sending them. Use the save_workflow tool.",
        messages=[Message.user(f"Design a workflow for: {description}")],
        tools=[_SAVE_TOOL],
        max_tokens=6_000,
    )
    call = next((c for c in response.tool_calls if c.name == "save_workflow"), None)
    if call is None:
        raise RuntimeError("The model did not return a workflow.")
    spec = dict(call.arguments)
    name = (
        re.sub(r"[^a-z0-9_]+", "_", str(spec.get("name", "custom_workflow")).lower()).strip("_")
        or "custom_workflow"
    )
    spec["name"] = name
    safety = {"allowed_domains": spec.pop("allowed_domains")} if spec.get("allowed_domains") else {}
    budget = {"max_steps": spec.pop("max_steps")} if spec.get("max_steps") else {}
    spec.pop("allowed_domains", None)
    spec.pop("max_steps", None)
    if safety:
        spec["safety"] = safety
    if budget:
        spec["budget"] = budget
    Workflow.model_validate(spec)  # fail fast on a malformed draft
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8"
    )
    return path
