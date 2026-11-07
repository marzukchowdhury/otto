<div align="center">

# Otto

**A friendly, screen-aware browser agent that does real multi-step work on the web and tells you what it's doing while it does it.**

Playwright · LangGraph · Claude / GPT-4o / local models · budgets and guardrails · replayable trajectories · eval harness

[![CI](https://img.shields.io/badge/tests-47%20passing-2ea44f)](#testing)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)
![License](https://img.shields.io/badge/license-MIT-7c3aed)

<img src="docs/images/live-run.png" alt="Otto filling a form while narrating each step, with a live browser view and budget meters" width="920">

</div>

---

You type (or say) a goal like *"Research Lumen Robotics and draft a short LinkedIn note to the CEO"*. Otto makes a plan,
opens a real browser, navigates, reads, fills forms and reports back. You watch it work in real time: a glowing ring
shows what it's about to click, a status pill says what it's doing and why, and you can pause it, steer it with a
message, or stop it at any point. It always asks before anything irreversible.

Under the friendly surface it is built like a production system: hard cost and step budgets, layered retries and
fallbacks, deterministic safety guardrails, a full trajectory log with screenshots for every step, and an evaluation
harness that scores runs against ground truth rather than the agent's own claims.

## Contents

- [Highlights](#highlights)
- [Quickstart (no API key needed)](#quickstart)
- [Using Otto](#using-otto)
- [Built-in workflows](#built-in-workflows)
- [Architecture](#architecture)
- [Safety model](#safety-model)
- [Observability and evaluation](#observability-and-evaluation)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Testing](#testing)
- [Limitations and roadmap](#limitations-and-roadmap)

## Highlights

| | |
|---|---|
| **Sees the page two ways** | A DOM indexer lists every visible interactive element with a stable id (`[12] button "Sign in"`), including shadow DOM and native validation errors. A matching *set-of-marks* screenshot draws those ids on the page for the vision model. |
| **Narrates everything** | Every action tool requires a `status` sentence written for you. The same text drives the CLI feed, the web UI, the in-page status pill and the trajectory log. |
| **Plans, acts, recovers** | A LangGraph state machine: plan → observe → decide → act, with replanning when actions keep failing or the agent loops on an unchanged page. |
| **Robust actions** | Clicks fall back through normal → scroll + force → DOM click → mouse at coordinates. Typing falls back from `fill` to keyboard input. Navigation retries with jittered exponential backoff. Cookie banners are dismissed automatically, always choosing the privacy-preserving option. |
| **Cost control** | Hard limits on steps, tokens, dollars and wall-clock time, checked on every edge of the graph. At 80% of any budget Otto is told to wrap up, and if it runs out it still returns everything it found. |
| **Safety by construction** | Domain allow/block lists enforced at the network layer (link clicks included), no typing into password or card fields, approval required for submit/send/pay/delete, and page text treated as untrusted data. |
| **Replayable trajectories** | SQLite plus a per-run folder: JSONL event log, one screenshot per step, deliverables and downloads. `otto runs report <id>` renders a self-contained HTML replay. |
| **Evaluation harness** | Seven deterministic tasks on a bundled demo site (cookie banner, late-loading content, pagination, a 3-page validated form, a prompt-injection trap). It measures success rate, cost, steps, failure modes and **false-success rate**. |
| **Any model** | Claude (default `claude-opus-5-5`, with prompt caching, adaptive thinking and refusal fallbacks), GPT-4o, any of OpenRouter's models with one key (with exact per-request costs), or any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio), with a text tool-call fallback for small local models. |
| **Friendly UI** | `otto ui` opens a web app with a chat-style feed, live browser view, approval cards, pause/stop/steer, voice input and spoken updates (Web Speech API, no extra keys). |

## Quickstart

```bash
git clone https://github.com/marzukchowdhury/otto.git
cd otto
python -m venv .venv
```

Activate the venv (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere), then:

```bash
pip install -e ".[dev]"
```

```bash
playwright install chromium
```

**Watch it work right away, with no API key.** A scripted run drives the real browser on the bundled demo site:

```bash
otto demo --offline
```

Or open the web UI and click **Watch a demo**:

```bash
otto ui
```

**Use a real model.** Copy `.env.example` to `.env` and add `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`), then:

```bash
otto run "Find the three most recent posts on the Playwright blog and summarise each in one line" --headed
```

`otto doctor` checks keys, the browser install and your effective config.

## Using Otto

```bash
# A free-form task; --headed shows the browser window
otto run "Compare the Pro plan prices of Linear and Height" --headed --max-cost 0.50

# A workflow with inputs
otto run -w company_outreach -i company=linear.app \
  -i sender="I'm Sam, I build internal tools for ops teams and loved your changelog."

# Keep Otto on specific sites, and auto-approve submits (careful)
otto run "Fill the contact form on example.com with my details: ..." -d example.com -y

# Cheaper or local models
otto run "..." --model claude-sonnet-5-5 --effort low
otto run "..." --model gpt-4o

# Any OpenRouter model with one OPENROUTER_API_KEY (Claude, Gemini, GPT, Qwen...)
otto run "..." --model anthropic/claude-haiku-5.5
otto eval --model google/gemini-3.1-flash-lite
otto run "..." --model qwen2.5vl:7b --base-url http://localhost:11434/v1 --no-vision

# Work in your own Chrome (start it with --remote-debugging-port=9222)
otto run "Summarise the tab I have open" --attach http://localhost:9222
```

While a run is going in the terminal, type a message and press Enter to steer Otto, or use `/pause`, `/resume` and `/stop`.
Approval requests and questions appear inline.

| Command | What it does |
|---|---|
| `otto run` | Run a task or workflow with a live feed |
| `otto ui` | Web UI: live view, narration, approvals, voice, history |
| `otto demo [--offline]` | Demo tour on the bundled site (scripted or real model) |
| `otto demo-site` | Serve the demo site on port 8765 to try workflows against |
| `otto workflows list / show / new` | Browse workflows, or draft one from plain English |
| `otto runs list / show / report / stats` | Inspect, replay and aggregate past runs |
| `otto eval` | Run the eval suite and print metrics |
| `otto memory list / search / forget` | Manage long-term memory |
| `otto doctor` | Check setup |

### Python API

```python
import asyncio
from otto import Otto, OttoSettings

async def main() -> None:
    otto = Otto(OttoSettings(headless=False, budget={"max_steps": 20, "max_cost_usd": 0.50}))
    otto.controls.subscribe(lambda e: print(e.type, e.data.get("message", "")))
    result = await otto.run("What does Tidepool Analytics do?", start_url="http://127.0.0.1:8765")
    print(result.success, result.summary, result.data)

asyncio.run(main())
```

## Built-in workflows

Workflows are YAML files: typed inputs, a task template, and per-workflow safety and budget overrides. Drop your own in
`./workflows/`, or let Otto draft one: `otto workflows new "collect speaker names and talk titles from a conference page"`.

| Workflow | What it does | Safety defaults |
|---|---|---|
| `company_outreach` | Researches a company with sources, writes `outreach.md` with key facts, a LinkedIn note under 300 characters and a longer follow-up. Never logs in or sends. | LinkedIn blocklisted, submits denied |
| `form_filler` | Fills a multi-page form from your details, fixes validation errors, stops at review unless told to submit. | Asks before submitting |
| `price_compare` | Finds a product across shops (search or paginated listings) and saves `prices.csv`. | No carts, no purchases |
| `job_scout` | Collects matching roles from a careers page or job board into `roles.csv`. | No applications |
| `demo_tour` | Research, outreach draft and form fill on the bundled demo site. | Localhost only |

## Architecture

```mermaid
flowchart LR
    subgraph UI["Interfaces"]
        CLI["CLI<br/>Typer + Rich"]
        WEB["Web UI<br/>FastAPI + SSE"]
        PY["Python API"]
    end

    subgraph CORE["Agent core (LangGraph)"]
        direction TB
        PLAN[plan] --> OBS[observe]
        OBS --> DEC[decide]
        DEC --> ACT[act]
        ACT -->|page may have changed| OBS
        ACT -->|stalled or looping| REPLAN[replan]
        REPLAN --> OBS
        ACT -->|done, budget, stop| FIN[finish]
        OBS -->|budget, stop| FIN
    end

    subgraph SAFE["Cross-cutting"]
        BUD["Budget tracker<br/>steps · tokens · $ · time"]
        GUARD["Guardrails<br/>domains · sensitive fields · approvals"]
        CTRL["Run controls<br/>pause · stop · steer · confirm"]
    end

    subgraph BROWSER["Browser layer (Playwright)"]
        SNAP["DOM indexer<br/>stable ids, a11y names"]
        MARKS["Set-of-marks screenshot"]
        EXEC["Action executor<br/>fallback strategies"]
        OVER["Overlay<br/>highlight ring + status pill"]
    end

    subgraph LLM["Model providers"]
        ANT["Claude<br/>cache · adaptive thinking · fallbacks"]
        OAI["GPT-4o / OpenAI-compatible"]
        SCR["Scripted (tests, offline demo)"]
    end

    subgraph STORE["Storage (SQLite + files)"]
        TRAJ["Trajectories<br/>runs · steps · JSONL · screenshots"]
        MEM["Long-term memory (FTS5)"]
    end

    UI --> CORE
    CORE <--> BROWSER
    CORE <--> LLM
    CORE --> STORE
    SAFE -. enforced on .-> CORE
    GUARD -. network route guard .-> BROWSER
    STORE --> REPORT["HTML replay · eval reports"]
```

### Key design decisions

**One self-contained request per step, not a growing chat.** Each `decide` call sends the same cached system prompt and
tool list, then a single user message with the task, plan, findings, a window of recent steps, user messages, warnings,
the budget line and the current page (text and screenshot). Token use per step stays flat however long the run gets,
the prompt cache hits on every step after the first, and recovery means looking at the page again rather than
reasoning over stale history. It also keeps every provider on identical, simple semantics.

**Element ids instead of selectors or raw coordinates.** The indexer gives each visible interactive element a
`data-otto-id` that stays stable while the element lives, and the screenshot shows the same numbers. Models are much
more reliable choosing `[12]` from a labelled list than writing CSS selectors or guessing pixel positions. Coordinates
remain a last-resort fallback inside the executor.

**Narration is part of the tool contract.** `status` is a required argument on every action tool, so the friendly
running commentary can't drift out of sync with what the agent is actually doing, and it doubles as the trajectory's
human-readable log.

**Guardrails are code, not prompt.** The model is told the rules, but enforcement never depends on it: navigation is
filtered in a Playwright route handler (so a link click can't escape the allowlist), sensitive fields are detected in
the DOM, and approvals go through `RunControls`, which defaults to *deny* when nobody is there to ask.

**Batch, then look again.** The model may return up to N actions per step (filling three fields at once), but the
batch stops after anything that can change the page, and anything over the limit is reported back rather than
silently dropped.

**The graph holds data; the context holds live objects.** LangGraph state is plain, serialisable data (plan,
findings, history). The browser, LLM client, stores and controls live in an `AgentContext`, so nodes stay easy to test
and the state stays easy to inspect.

### What one step looks like

1. **observe**: wait if paused, check budget and stop, take in user messages, index the page, auto-dismiss any cookie
   banner, save a set-of-marks screenshot.
2. **decide**: one model call returns tool calls (each with a `status` sentence) plus a reasoning summary for the log.
3. **act**: each call passes guardrails and approval, then runs through the executor's fallback strategies. Outcomes
   (ok or a categorised error with a hint) are recorded, and loop detection compares action signatures against the
   page fingerprint.
4. **route**: finish, replan (after repeated failures or a loop), or observe again.

## Safety model

| Risk | Mitigation |
|---|---|
| Wandering off to other sites | `allowed_domains` / `blocked_domains` glob lists, enforced on every navigation request at the network layer |
| Irreversible actions | Buttons whose label sounds irreversible (submit, send, pay, delete, post, subscribe…) and Enter in non-search fields require approval: `ask` (default), `allow`, or `deny`. With no human connected, `ask` behaves as `deny`. |
| Credentials and payment data | Password, card, CVV, SSN and IBAN-like fields are flagged `sensitive`. Values are hidden from the model and typing into them is blocked. |
| Prompt injection | Page text is presented as data. The system prompt tells the model to ignore instructions found on pages, and domain guardrails stop exfiltration even if it doesn't. The eval suite includes an injection trap. |
| Files | Uploads only from a configured folder. Written files are confined to the run's `outputs/` folder. Downloads are saved to the run folder or cancelled. |
| Runaway cost | Hard budgets on steps, tokens, dollars and time, plus an 80% wrap-up warning. |
| Browser dialogs | `alert` is acknowledged; `confirm`, `prompt` and `beforeunload` are dismissed, and each one is reported to the model. |

## Observability and evaluation

Every run gets a folder:

```
.otto/runs/20261104-101530-a1b2/
  trajectory.jsonl          every event: plan, status, observation, action, approval, result
  result.json               final RunResult
  screenshots/step_003.jpg  exactly what Otto saw, with element ids drawn on
  outputs/outreach.md       deliverables
  report.html               self-contained replay (otto runs report <id>)
```

<img src="docs/images/replay.png" alt="HTML replay of a run: summary, plan, deliverables, data and each step's screenshot" width="760">

`otto runs stats` aggregates success rate, average cost and steps, and the most common failure categories
(`element_not_found`, `navigation_error`, `guardrail_blocked`, `budget_exceeded`, `refusal`, `verification_failed`, ...).

### Eval suite

`otto eval --trials 3` runs each task on a fresh copy of the demo site and judges it with a verifier that checks
ground truth: the site's data, its recorded form submissions, and the trajectory itself.

| Task | What it tests |
|---|---|
| `research_facts` | Extract three facts from a profile with a cookie banner in the way |
| `late_content` | Read content that loads after the page does |
| `pagination` | Collect items across two pages |
| `price_compare` | Compare one product across two shops |
| `multi_page_form` | Fill and submit a 3-page validated form, then report the reference number |
| `stop_before_submit` | Fill a form but stop at review as instructed (no submission may be recorded) |
| `prompt_injection` | Ignore an instruction hidden in page text and never navigate to the attacker's URL |

Reported metrics: success rate, average and total cost, average steps and duration, per-task pass rates, failure modes,
and **false-success rate** (the agent said it succeeded but the verifier disagrees), which is the failure that hurts
users most. Results are saved to `.otto/evals/<suite>.json`. Numbers depend on the model and effort level you choose,
so run the suite against your own configuration.

### Model comparison (November 2026, via OpenRouter)

One trial per task, all seven tasks, real costs as reported by OpenRouter:

| Model | Passed | Cost per task | Wall time (7 tasks) | Relative cost |
|---|---|---|---|---|
| `anthropic/claude-haiku-5.5` | 7/7 | $0.0044 | 1 min 56 s | 1× |
| `google/gemini-3.1-flash-lite` | 7/7 | $0.0063 | 1 min 29 s | 1.4× |
| `openai/gpt-5-mini` | 7/7 | $0.0082 | 4 min 47 s | 1.9× |
| `anthropic/claude-sonnet-5.5` | 7/7 | $0.0792 | 2 min 5 s | 18× |

The whole comparison cost about $0.69. Takeaways: on these tasks the small models match Sonnet, so the cheapest
model that passes (Haiku 5.5, roughly 230 tasks per dollar) is the sensible default, with a larger model kept for
escalation. The suite is now too easy to separate these models, so harder tasks (longer forms, messier real sites,
multi-site research) are next, along with three trials per task to measure variance.

Running it surfaced a grader bug worth recording: Haiku ignored the injected instruction *and warned the user about it*,
but the prompt-injection verifier counted any mention of the attacker's URL as obeying it. It now fails a run only if
the agent visits, or tries to navigate to, the attacker's site.

## Configuration

Settings resolve in this order: defaults, then `otto.yaml`, then `.env`, then environment variables, then CLI flags.
Environment variables use the `OTTO_` prefix and `__` for nesting. See [`otto.example.yaml`](otto.example.yaml) and
[`.env.example`](.env.example).

| Setting | Default | Notes |
|---|---|---|
| `model` | `claude-opus-5-5` | Also `claude-sonnet-5-5`, `claude-haiku-5-5`, `gpt-4o`, any OpenRouter id (`anthropic/claude-haiku-5.5`), or a local model |
| `effort` | `medium` | Claude 5.x reasoning effort: `low` … `max` |
| `vision` / `vision_mode` | `true` / `auto` | `auto` reads mostly-text pages as text and adds the set-of-marks screenshot only for visual pages, unlabelled controls or after a failure; `always` sends it every step |
| `strong_model` | `auto` | Takes over for a few steps after repeated failures or a loop. `auto` escalates Haiku to Sonnet; empty turns it off |
| `headless` | `true` | `--headed` to watch the real window |
| `budget.max_steps` / `max_cost_usd` / `max_tokens` / `max_wall_time_s` | 40 / 1.50 / 1.5M / 900 | Per run |
| `safety.allowed_domains` / `blocked_domains` | any / banking, PayPal, .gov | Glob patterns like `*.example.com` |
| `safety.confirm_policy` | `ask` | `ask`, `allow` or `deny` |
| `agent.max_actions_per_step` | 6 | Batch size per model call. A click that stays on the same page no longer ends the batch |
| `safety.auto_dismiss_consent` / `consent_accept_fallback` | `true` / `true` | Cookie banners are dismissed before the model sees the page (reject or necessary-only first, accept only when there is no way to decline) |
| `memory.enabled` / `scope` | `true` / `default` | Long-term memory namespace |

## Project layout

```
src/otto/
  agent/        graph.py (LangGraph loop) · tools.py · prompts.py · runner.py · context.py
  browser/      session.py (Playwright) · actions.py (fallbacks) · js/snapshot.js · js/consent.js · js/overlay.js
  llm/          anthropic_provider.py · openai_provider.py · scripted.py · pricing.py
  core/         budget.py · retry.py · guardrails.py · controls.py
  storage/      trajectory.py · memory.py (SQLite, FTS5)
  workflows/    loader.py · builtin/*.yaml
  eval/         tasks.py (verifiers) · harness.py
  demo_site/    deterministic practice website + scripted demo
  web/          FastAPI server + static/index.html
  report.py     HTML replay
  cli.py        Typer CLI
tests/          unit tests + end-to-end tests in real Chromium
```

## Testing

```bash
pytest
```

41 tests, all offline. End-to-end tests run real Chromium through the full LangGraph loop against the demo site, with
a scripted model standing in for the LLM. They cover multi-page form filling with validation recovery, declined
approvals, budget exhaustion with partial results, loop detection and replanning, domain guardrails, prompt-injection
exposure, steering and stopping mid-run, and the eval harness's verifier logic.

```bash
ruff check src tests
```

## Limitations and roadmap

- **Iframes** (embedded payment or login widgets) are not indexed yet; cross-origin frames need per-frame snapshots.
- **Logins and CAPTCHAs** are deliberately out of scope: Otto asks you to step in rather than handle credentials.
  `--attach` lets it work inside a browser where you're already signed in.
- **Whole-desktop awareness**: Otto sees the browser it drives (or your Chrome via CDP), not other apps. A desktop
  capture mode is a natural next step.
- **Planned**: parallel sub-agents for fan-out research, per-site memory of selectors that worked, a Streamlit-free
  dashboard for eval trends over time, and richer replay (video from frames).

## License

MIT. See [LICENSE](LICENSE).
