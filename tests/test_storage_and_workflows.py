from __future__ import annotations

import pytest

from otto.config import OttoSettings
from otto.storage import MemoryStore, TrajectoryStore
from otto.types import (
    ActionOutcome,
    ElementInfo,
    PageObservation,
    RunResult,
    RunStatus,
    StepRecord,
    Usage,
)
from otto.workflows import list_workflows, load_workflow


# ---------------------------------------------------------------- trajectory store
def test_trajectory_round_trip(tmp_path):
    store = TrajectoryStore(tmp_path / "otto.db", tmp_path / "runs")
    run_dir = store.start_run("r1", "find things", workflow=None, model="m", tags=["eval"])
    assert (run_dir / "screenshots").is_dir()
    shot = store.save_screenshot("r1", 1, b"jpeg")
    store.record_step(
        "r1",
        StepRecord(
            index=1,
            url="http://x",
            status="Looking around",
            screenshot_path=shot,
            actions=[
                ActionOutcome(tool="click", arguments={"element_id": 3}, ok=True, message="Clicked")
            ],
            usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.01),
        ),
    )
    store.finish_run(
        RunResult(
            run_id="r1",
            task="find things",
            status=RunStatus.FAILED,
            success=False,
            steps=1,
            failure_category="element_not_found",
            usage=Usage(cost_usd=0.01),
        )
    )
    run = store.get_run("r1")
    assert run["status"] == "failed" and run["steps_detail"][0]["actions"][0]["tool"] == "click"
    stats = store.stats("eval")
    assert (
        stats["runs"] == 1
        and stats["success_rate"] == 0
        and stats["failure_modes"] == [("element_not_found", 1)]
    )
    assert (run_dir / "result.json").exists()


# ---------------------------------------------------------------- memory
def test_memory_search_upsert_and_scopes(tmp_path):
    mem = MemoryStore(tmp_path / "otto.db")
    mem.remember("me", "signature", "Sign outreach as Marzuk")
    mem.remember("me", "acme careers", "acme.example lists jobs at /jobs")
    mem.remember("other", "signature", "Sign as someone else")
    hits = mem.search("me", "draft outreach for acme", 5)
    assert {m.key for m in hits} == {"signature", "acme careers"}
    mem.remember("me", "signature", "Sign as M.")
    assert [m.content for m in mem.all("me") if m.key == "signature"] == ["Sign as M."]
    assert mem.forget("me") == 2 and mem.all("other")


# ---------------------------------------------------------------- perception rendering
def test_sensitive_values_never_reach_the_prompt():
    obs = PageObservation(
        url="u",
        title="t",
        elements=[
            ElementInfo(
                id=1, tag="input", type="password", name="Password", value="***", sensitive=True
            ),
            ElementInfo(
                id=2, tag="a", role="link", name="Docs", href="https://x/docs", in_viewport=False
            ),
        ],
    )
    text = obs.render(50, 100)
    assert "value=<hidden>" in text and "***" not in text
    assert '[2] link "Docs" -> https://x/docs (offscreen)' in text


# ---------------------------------------------------------------- workflows
def test_builtin_workflows_load_and_render():
    wfs = list_workflows()
    assert {"company_outreach", "form_filler", "price_compare", "job_scout", "demo_tour"} <= set(
        wfs
    )
    wf = wfs["company_outreach"]
    task = wf.render_task({"company": "linear.app", "sender": "I'm Sam"})
    assert "linear.app" in task and "the founder or CEO" in task and '{"facts"' in task


def test_workflow_input_validation():
    wf = load_workflow("price_compare")
    with pytest.raises(ValueError, match="product"):
        wf.render_task({"shops": "a.com"})
    with pytest.raises(ValueError, match="Unknown"):
        wf.render_task({"product": "x", "shops": "y", "colour": "red"})


def test_workflow_overrides_settings():
    s = OttoSettings(_env_file=None)
    wf = load_workflow("demo_tour")
    applied = wf.apply(s, {"site": "http://127.0.0.1:1"})
    assert applied.safety.allowed_domains == ["127.0.0.1", "localhost"]
    assert applied.safety.confirm_policy == "deny" and applied.budget.max_steps == 30
    assert s.safety.confirm_policy == "ask"  # original untouched
    assert (
        load_workflow("form_filler").render_start_url({"url": "http://f", "details": "x"})
        == "http://f"
    )
