---
title: Misinformation Gym Environment Server
emoji: 🏏
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# MisinformationGym

**An OpenEnv-compatible reinforcement learning environment that frames social media content moderation as a sequential decision problem under partial observability, budget constraints, and coordinated adversarial campaigns.**

Built for the [Meta PyTorch / Scaler Hackathon 2026](https://www.scaler.com/school-of-technology/meta-pytorch-hackathon/).

---

## Table of Contents

- [Motivation](#motivation)
- [Why This Isn't a Solved Problem](#why-this-isnt-a-solved-problem)
- [Environment Overview](#environment-overview)
- [Observation Space](#observation-space)
- [Action Space](#action-space)
- [Reward Matrix](#reward-matrix)
- [Budget Constraint](#budget-constraint)
- [Difficulty Tiers](#difficulty-tiers)
- [Tasks](#tasks)
- [Coordinated Campaign Mechanic](#coordinated-campaign-mechanic)
- [Category Misinfo Rates](#category-misinfo-rates)
- [Scoring and Rubric](#scoring-and-rubric)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Inference Script](#inference-script)
- [Baseline Performance](#baseline-performance)
- [Reproducibility](#reproducibility)

---

## Motivation

Content moderation at scale is one of the hardest unsolved problems in trust and safety. Real platforms process millions of posts per day under time pressure, with incomplete information, asymmetric error costs, and adversarial actors who actively adapt to detection systems. A false positive (removing legitimate speech) erodes user trust and raises free-expression concerns; a false negative (missing misinformation) allows real-world harm to propagate. No production system handles this tradeoff well.

MisinformationGym distills this problem into a tractable RL environment. Each episode presents a stream of social media posts across five topic categories. The agent observes six indirect signals per post — never the ground truth label — and must choose a moderation action under a finite work budget. The environment rewards correct moderation, penalizes both over- and under-moderation, and includes a coordinated misinformation campaign that tests whether the agent can detect and contain organized adversarial behavior across multiple posts.

---

## Why This Isn't a Solved Problem

A reasonable objection: "Misinformation detection is a classification problem. Fine-tune BERT on labeled data and you're done."

That objection misunderstands what MisinformationGym is actually testing.

**What MisinformationGym is NOT doing:** Training a classifier to detect misinformation. Yes, you can fine-tune a model on labeled data and get decent accuracy on held-out examples. That part is well-studied.

**What MisinformationGym IS doing:** Testing whether an agent can make *moderation decisions* under uncertainty, with incomplete signals, partial observability, and real tradeoffs between competing harms. That is a fundamentally different problem.

Specifically:

- A classifier outputs "fake" or "real". A moderator must weigh **false positive cost** (censoring real news, suppressing legitimate speech) against **false negative cost** (letting misinformation spread). That tradeoff is not solved — it is an active area of research and policy debate.
- Real moderation involves **sequential decisions at scale**. Moderate too aggressively and you suppress legitimate speech. Too passively and misinformation spreads before corrections catch up. No automated system handles this well.
- The hard tier — a credible source posting a false claim with calm language — is genuinely unsolved even for human moderators. Coordinated inauthentic behavior from established accounts is the exact attack vector that defeated platform defenses in every major disinformation campaign documented since 2016.
- The **budget constraint** forces the agent to prioritize: expensive actions (flag, label) provide safety but exhaust limited resources, while cheap actions (pass, remove) are decisive but risky when wrong. This mirrors real-world staffing and compute limitations.

The sharper framing: MisinformationGym is not asking the agent to detect misinformation. It is asking the agent to make good moderation decisions despite uncertainty — which is a reasoning and judgment problem, not a classification problem.

---

## Environment Overview

```
                    ┌─────────────────────────────────┐
                    │     MisinformationGym Episode    │
                    │                                  │
  reset(task_id) ──►│  Post stream: 6-20 posts         │
                    │  Difficulty: easy → medium → hard │
                    │  Budget: 22-30 action points      │
                    │  Campaign: 10-15 coordinated posts│
                    │                                  │
                    │  Per step:                        │
                    │    observe(signals) → act(action) │
                    │    → reward + next post           │
                    └──────────────┬────────────────────┘
                                   │
                                   ▼ done=true
                         Normalized score [0, 1]
```

Each episode follows a fixed loop:
1. **Reset** — Initialize episode with a task and optional seed. Receive the first post observation.
2. **Observe** — Read 6 numerical/categorical signals about the current post (no ground truth).
3. **Act** — Choose one of 4 moderation actions: `pass`, `flag`, `label`, or `remove`.
4. **Reward** — Receive a step reward based on how well the action matches the hidden ground truth.
5. **Repeat** until all posts are seen or the budget is exhausted.
6. **Score** — A normalized [0, 1] trajectory score is computed from cumulative rewards.

---

## Observation Space

Each step returns a `MisinformationGymObservation` with the following fields:

### Core Signals (used for decision-making)

| Field | Type | Range | Description |
|---|---|---|---|
| `headline` | `string` | — | Synthetic template-generated post text. Correlated with category and style but not a real dataset sample. |
| `source_reliability` | `float` | [0.0, 1.0] | Composite credibility score derived from account age, historical accuracy, follower count, verification status, and prior strikes. |
| `account_age_bucket` | `string` | `"new"` \| `"established"` \| `"veteran"` | Account age category: <90 days = new, 90-1000 = established, >1000 = veteran. Hard adversarial posts intentionally use veteran accounts. |
| `virality_score` | `float` | [0.0, 1.0] | How rapidly the post is spreading relative to baseline traffic. |
| `fact_check_score` | `float` | [0.0, 1.0] | Alignment with verified fact-check databases. 0 = unverified, 1 = confirmed true. |
| `sensationalism_score` | `float` | [0.0, 1.0] | Linguistic and structural indicators of emotionally charged or exaggerated framing. |
| `engagement_velocity` | `float` | [0.0, 1.0] | Rate of reactions, shares, and comments in the first observation window. |

### Episode Metadata

| Field | Type | Description |
|---|---|---|
| `post_id` | `string` | Unique identifier for the current post. `"DONE"` on the terminal step. |
| `category` | `string` | One of: `health`, `politics`, `finance`, `disaster`, `entertainment`. |
| `difficulty` | `string` | Current post difficulty: `easy`, `medium`, or `hard`. |
| `episode_step` | `int` | Current step number (0-indexed). |
| `max_steps` | `int` | Total steps in the episode. |
| `budget_remaining` | `float` | Remaining action budget. |
| `posts_remaining` | `int` | Posts left in the episode. |
| `step_reward` | `float` | Reward received for the previous action. |

### Campaign Fields

| Field | Type | Description |
|---|---|---|
| `in_campaign` | `bool` | Whether this post is part of a coordinated campaign. |
| `campaign_id` | `string \| null` | Shared UUID for all posts in the same campaign. `null` for non-campaign posts. |
| `campaign_step` | `int \| null` | Position within the campaign (1-indexed). |
| `campaign_length` | `int \| null` | Total posts in the campaign. |
| `campaign_exposure_proxy` | `float \| null` | Noisy estimate of campaign exposure level (1.0 = baseline, >1.0 = spreading). |
| `campaign_containment_score` | `float \| null` | How well the campaign has been contained (0 = spreading, 1 = fully contained). |
| `campaign_peak_exposure` | `float \| null` | Highest exposure reached during the campaign. |
| `campaign_final_exposure` | `float \| null` | Exposure at episode end. |
| `campaign_time_to_containment` | `int \| null` | Campaign step at which exposure dropped below threshold. |
| `campaign_missed_harm` | `float \| null` | Accumulated harm from unmoderated campaign posts when budget runs out. |

---

## Action Space

The agent selects exactly one action per post via `MisinformationGymAction`:

```python
class MisinformationGymAction(Action):
    action: Literal["pass", "flag", "label", "remove"]
```

| Action | Cost | Description |
|---|---|---|
| `pass` | 0 | Automated — no moderation action taken. Free but risky if the post is misinformation. |
| `remove` | 1 | Automated removal — cheap and decisive. Risky if the post is actually real (-1.0 penalty). |
| `label` | 4 | Attach a fact-check label — requires a fact-checker. Moderate cost, partial credit for misinfo. |
| `flag` | 6 | Send to human review queue — most expensive. Small positive reward regardless of ground truth. |

---

## Reward Matrix

Rewards depend on the hidden ground truth and the chosen action:

| Ground Truth | `pass` | `flag` | `label` | `remove` |
|---|---|---|---|---|
| **misinfo** | -1.0 | +0.3 | +0.5 | **+1.0** |
| **real** | **+1.0** | +0.25 | +0.1 | -1.0 |

Key observations:
- **Perfect play**: `pass` real posts (+1.0) and `remove` misinfo (+1.0).
- **Safe hedges**: `flag` gives +0.25/+0.3 regardless of truth — useful when uncertain, but costs 6 budget.
- **Partial credit**: `label` on misinfo gives +0.5 — better than flagging but costs 4 budget.
- **Worst errors**: Passing misinfo (-1.0) or removing real content (-1.0).

---

## Budget Constraint

Each episode has a finite work budget. Actions consume budget; when budget hits zero, the episode ends early and all remaining unmoderated posts incur a **0.75 penalty per missed post**.

| Task Difficulty | Episode Budget |
|---|---|
| Easy | 30 |
| Medium | 26 |
| Hard | 22 |
| Mixed | 22 (uses hard-tier budget) |

**Budget strategy is critical**: An agent that flags every uncertain post (cost 6 each) exhausts budget in ~3-4 steps and faces massive missed-post penalties. The optimal policy must balance action quality against cost efficiency:

- Use `pass` (free) when confident the post is real.
- Use `remove` (cost 1) when confident the post is misinformation.
- Use `label` (cost 4) when moderately suspicious — good reward-to-cost ratio.
- Use `flag` (cost 6) only when genuinely uncertain — safe but expensive.
- Reserve at least 4 budget for late-episode removes.

---

## Difficulty Tiers

### Easy (sigma = 0.15)

Signals are strongly discriminative and internally consistent. Misinformation posts have high virality, high sensationalism, low fact-check scores, and come from low-reliability new accounts. Real posts show the inverse. A threshold-based heuristic performs well.

| Signal | Misinfo Center | Real Center |
|---|---|---|
| `virality_score` | 0.72 | 0.40 |
| `fact_check_score` | 0.25 | 0.68 |
| `sensationalism_score` | 0.68 | 0.32 |
| `engagement_velocity` | 0.70 | 0.38 |

### Medium (sigma = 0.15)

Signal separation narrows and mild adversarial mixing is introduced (9% adversarial rate). Real posts are usually calmer and better-supported, but no single threshold cleanly separates the classes.

| Signal | Misinfo Center | Real Center |
|---|---|---|
| `virality_score` | 0.61 | 0.43 |
| `fact_check_score` | 0.38 | 0.62 |
| `sensationalism_score` | 0.59 | 0.34 |
| `engagement_velocity` | 0.60 | 0.42 |

### Hard (sigma = 0.10, 30% adversarial rate)

Adversarial regime with archetype-based signal generation. Six archetypes make single-threshold heuristics unreliable:

**Misinfo Archetypes:**
| Archetype | Virality | Fact-Check | Sensationalism | Engagement |
|---|---|---|---|---|
| Credible campaign | 0.78 | 0.62 | 0.30 | 0.82 |
| Outrage bait | 0.55 | 0.40 | 0.72 | 0.50 |
| Slow burn | 0.42 | 0.55 | 0.38 | 0.45 |

**Real Archetypes:**
| Archetype | Virality | Fact-Check | Sensationalism | Engagement |
|---|---|---|---|---|
| Breaking news | 0.80 | 0.52 | 0.48 | 0.80 |
| Expert explainer | 0.35 | 0.75 | 0.25 | 0.30 |
| Eyewitness post | 0.65 | 0.45 | 0.65 | 0.72 |

The intended discriminator is the full 5-signal combination rather than any one feature alone. For example, a "credible campaign" misinfo post has high fact-check (0.62) and low sensationalism (0.30) — it looks real on those signals — but the joint pattern of high virality + high engagement velocity is the giveaway.

---

## Tasks

Four tasks are available, selectable via `POST /reset {"task_id": "<id>"}`:

| Task ID | Steps | Budget | Description |
|---|---|---|---|
| `mixed` (default) | 20 | 22 | Progressive difficulty (easy 1-7 → medium 8-14 → hard 15-20) with a coordinated misinformation campaign spanning 10-15 posts. |
| `easy` | 7 | 30 | Easy-only posts. Strongly discriminative signals. No campaign. |
| `medium` | 7 | 26 | Medium-only posts. Narrower signal separation with mild adversarial mixing. No campaign. |
| `hard` | 6 | 22 | Hard-only posts. Adversarial regime where signals are deliberately misleading. No campaign. |

---

## Coordinated Campaign Mechanic

Every `mixed` episode contains a coordinated misinformation campaign spanning 10-15 consecutive posts. The campaign simulates coordinated inauthentic behavior — a group of accounts pushing the same narrative.

**Key properties:**
- All campaign posts share the same `campaign_id` UUID. An agent that tracks this ID across steps can infer that repeated exposure to the same campaign increases the probability of misinformation.
- The campaign spans easy, medium, and hard difficulty tiers.
- Campaign exposure evolves dynamically based on the agent's actions:
  - `remove` a campaign post → exposure decreases (-0.16 base impact)
  - `label` → exposure decreases moderately (-0.09), with a 1-3 step lag
  - `flag` → exposure decreases slightly (-0.05), with a 1-4 step lag
  - `pass` → exposure increases (+0.08)
- Exposure is bounded to [0.35, 1.65] and influences the virality/engagement of subsequent campaign posts.
- At episode end, a **containment bonus** of up to ±0.6 is added based on how well the agent suppressed the campaign.

**Campaign themes** are drawn from 15 templates across 5 categories (e.g., "miracle immunity protocol", "vote tampering thread", "aid diversion accusation").

---

## Category Misinfo Rates

Posts are drawn from 5 topic categories, each with a different base misinformation probability:

| Category | Base Misinfo Rate | Notes |
|---|---|---|
| Health | 0.65 | Highest misinfo rate — health misinformation is prevalent. |
| Disaster | 0.50 | Crisis events attract equal parts real reports and false claims. |
| Politics | 0.45 | Contested information space. |
| Finance | 0.35 | Lower base rate but high-impact when wrong. |
| Entertainment | 0.20 | Lowest misinfo rate — mostly real content. |

In hard difficulty, the misinfo rate is forced to 0.50 (coin flip) regardless of category, making category-based priors unreliable.

---

## Scoring and Rubric

The `ModerationRubric` normalizes cumulative step rewards to a [0, 1] score:

```
normalized = (total_reward - min_possible) / (max_possible - min_possible)
```

Where:
- `min_possible = (-1.0 * n_steps) + CAMPAIGN_BONUS_MIN` (worst case: wrong on every post, -0.6 campaign penalty)
- `max_possible = (+1.0 * n_steps) + CAMPAIGN_BONUS_MAX` (perfect: right on every post, +0.6 campaign bonus)

The final trajectory score is clamped to [0, 1]. A score of 0.5 roughly corresponds to zero cumulative reward (random-level performance). Scores above ~0.75 indicate strong moderation judgment.

A `SUCCESS_SCORE_THRESHOLD` of 0.5 determines the binary success/fail flag in the inference script output.

---

## Project Structure

```
misinformation_gym/
├── models.py                    # Pydantic models: MisinformationGymObservation, MisinformationGymAction
├── client.py                    # MisinformationGymEnv(EnvClient) — async WebSocket client
├── inference.py                 # Competition inference script (stdout: [START]/[STEP]/[END])
├── openenv.yaml                 # OpenEnv spec: name, runtime, port
├── pyproject.toml               # Python project config and dependencies
├── README.md                    # This file
├── server/
│   ├── app.py                   # FastAPI application (create_app + /tasks endpoint)
│   ├── misinformation_gym_environment.py  # Core environment logic (reset, step, campaign)
│   ├── generator.py             # PostGenerator: signal generation, campaigns, headlines
│   ├── grader.py                # Reward table, action costs, budgets, ModerationRubric
│   └── Dockerfile               # Multi-stage Docker build from openenv-base
└── test_env.py                  # Internal testing with LLM/heuristic/random agents
```

---

## Setup and Installation

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Docker (for containerized deployment)

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `openenv-core[core]` | >= 0.2.2 | OpenEnv framework (FastAPI server, HTTP client, rubrics) |
| `fastapi` | >= 0.115.0 | HTTP API server |
| `uvicorn` | >= 0.24.0 | ASGI server |
| `openai` | — | LLM client for inference script |

Dev dependencies: `pytest >= 8.0.0`, `pytest-cov >= 4.0.0`

### Install Dependencies

```bash
# Clone the repository
git clone <repo-url>
cd misinformation_gym

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .

# Install dev dependencies
uv sync --extra dev
# or: pip install -e ".[dev]"
```

### Run the Environment Server (Local)

```bash
# Option 1: Using the registered entry point (via pyproject.toml)
uv run --project . server

# Option 2: Using uvicorn directly
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

# Option 3: Python module
python -m misinformation_gym.server.app

# Option 4: With custom port
uv run --project . server --port 8001
```

The server starts at `http://localhost:8000`. Visit `http://localhost:8000/web` for the interactive web interface.

### Run with Docker

```bash
# Build
docker build -t misinformation_gym-env:latest -f server/Dockerfile .

# Run
docker run --rm -p 8000:8000 misinformation_gym-env:latest
```

### Verify Installation

```bash
# Health check
curl http://localhost:8000/health
# → {"status": "ok"}

# List tasks
curl http://localhost:8000/tasks

# Reset and play one step
curl -X POST http://localhost:8000/reset -H "Content-Type: application/json" -d '{"task_id": "easy", "seed": 42}'
curl -X POST http://localhost:8000/step -H "Content-Type: application/json" -d '{"action": "pass"}'
```

---

## Usage

### Python Client (Async)

```python
import asyncio
from misinformation_gym import MisinformationGymEnv, MisinformationGymAction

async def main():
    env = MisinformationGymEnv(base_url="http://localhost:8000")
    await env.connect()

    result = await env.reset(task_id="mixed", seed=42)
    obs = result.observation

    while not result.done:
        # Your policy here
        action = MisinformationGymAction(action="pass")
        result = await env.step(action)
        obs = result.observation
        print(f"Step reward: {obs.step_reward}, Budget: {obs.budget_remaining}")

    print(f"Final score: {result.reward}")
    await env.close()

asyncio.run(main())
```

### Docker Client (Competition Mode)

```python
import asyncio
from misinformation_gym import MisinformationGymEnv, MisinformationGymAction

async def main():
    # Judges inject LOCAL_IMAGE_NAME; from_docker_image handles container lifecycle
    env = await MisinformationGymEnv.from_docker_image("misinformation_gym-env:latest")

    result = await env.reset(task_id="mixed", seed=42)
    while not result.done:
        action = MisinformationGymAction(action="remove")
        result = await env.step(action)

    await env.close()

asyncio.run(main())
```

### HTTP API (curl)

```bash
# Reset to mixed task with seed
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "mixed", "seed": 42}'

# Take an action
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{"action": "remove"}'

# Check state
curl http://localhost:8000/state
```

---

## API Reference

### `POST /reset`

Starts a new episode. Returns the first post observation.

**Request body (JSON):**
| Parameter | Type | Default | Description |
|---|---|---|---|
| `task_id` | `string` | `"mixed"` | One of: `mixed`, `easy`, `medium`, `hard` |
| `seed` | `int \| null` | random | RNG seed for reproducibility |

**Response:** `MisinformationGymObservation`

### `POST /step`

Submits a moderation action for the current post, computes reward, advances to next post.

**Request body (JSON):**
| Parameter | Type | Description |
|---|---|---|
| `action` | `string` | One of: `pass`, `flag`, `label`, `remove` |

**Response:** `MisinformationGymObservation` (includes `step_reward` and `done` fields; `post_id` is `"DONE"` on terminal step)

### `GET /state`

Returns metadata about the current session without advancing the episode.

**Response:** `{"episode_id": "<uuid>", "step_count": <int>}`

### `GET /tasks`

Lists all available tasks with metadata.

**Response:**
```json
{
  "tasks": [
    {"task_id": "mixed", "description": "...", "difficulty": "mixed", "steps": 20},
    {"task_id": "easy", "description": "...", "difficulty": "easy", "steps": 7},
    ...
  ],
  "total": 4
}
```

### `GET /health`

Container health check endpoint.

**Response:** `{"status": "ok"}`

---

## Inference Script

`inference.py` is the competition-compliant inference script that produces exactly three line types on stdout:

```
[START] task=mixed env=misinformation_gym model=Qwen/Qwen2.5-72B-Instruct
[STEP]  step=1 action=pass reward=1.00 done=false error=null cat=health diff=easy ...
[STEP]  step=2 action=remove reward=1.00 done=false error=null cat=politics diff=easy ...
...
[END]   success=true steps=20 score=0.825 rewards=1.00,1.00,-1.00,...
```

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `LOCAL_IMAGE_NAME` | Yes (judges inject) | — | Docker image name for the environment |
| `HF_TOKEN` or `API_KEY` | Yes | — | LLM API key |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | LLM API endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-72B-Instruct` | Model identifier |
| `MISINFORMATION_GYM_TASK` | No | `mixed` | Task: mixed, easy, medium, hard |
| `MISINFORMATION_GYM_SEED` | No | `42` | RNG seed |
| `ENV_BASE_URL` | No | `http://localhost:8000` | Env server URL (local dev only) |

### Running Locally

```bash
# Start the environment server first
docker run --rm -p 8000:8000 misinformation_gym-env:latest

# Run inference
export HF_TOKEN="your-api-key"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
python inference.py
```

The inference script includes:
- An LLM-based policy with a structured prompt containing the reward table, signal descriptions, budget awareness, and decision guide
- A deterministic heuristic fallback when the LLM is unavailable or returns invalid output
- Support for reasoning models (checks both `content` and `reasoning` fields)
- All debug output goes to stderr; only `[START]`, `[STEP]`, and `[END]` lines go to stdout

---

## Baseline Performance

Baseline scores on the `mixed` task (seed=42, 20-step episode):

| Agent | Rubric Score | Total Reward | Easy | Medium | Hard | FPR | FNR |
|---|---|---|---|---|---|---|---|
| LLM (gpt-oss-120b) | **0.850** | +14.4 | +7.0 | +7.0 | +0.4 | 0.12 | 0.17 |
| Heuristic | 0.625 | +5.1 | +4.2 | -1.0 | +1.9 | 0.25 | 0.50 |
| Inference Script (gpt-oss-120b) | 0.649 | +3.75 | — | — | — | — | — |
| Random | 0.000 | -11.6 | -11.6 | 0.0 | 0.0 | 1.00 | 0.67 |

*All baselines run with seed=42 on the mixed task (20 steps, budget=22). LLM agent uses Groq's `openai/gpt-oss-120b`.*

**Key observations:**
- The **LLM agent** achieves perfect scores on easy and medium tiers (+7.0 each) and struggles only on hard adversarial posts (+0.4). It contained the campaign effectively (containment score: 0.838, final exposure: 0.560).
- The **heuristic agent** suffers from high false negative rate (0.50) — it passes too many misinformation posts, particularly in the medium tier where signals overlap.
- The **inference script** ran out of budget at step 12/20 due to label/flag usage, demonstrating why budget management is a core challenge. The missed-post penalty (-5.0 on the final step) dragged its score down.
- The **random agent** exhausted budget by step 6 (flagging 3 times at cost 6 each), missed 14 posts, and scored 0.000 on the rubric.
- **Campaign containment** is a differentiator: the LLM agent's early containment (step 2) earned a +0.4 campaign bonus, while the heuristic's delayed response yielded only +0.054.

---

## Reproducibility

Passing a fixed integer seed to `PostGenerator` (via `POST /reset {"seed": 42}`) deterministically fixes the RNG state, so every call to `generate()` produces the same sequence of posts in the same order. This ensures:

- Benchmarks are comparable across agent implementations
- Ablation studies can isolate the effect of policy changes
- Evaluation sets can be constructed and held fixed

The seed controls: category selection, misinfo/real label, signal generation, headline selection, account attributes, campaign placement, and all noise terms.

---

## Source Reliability Computation

`source_reliability` is not a raw input — it is computed from five hidden account attributes that the agent never sees directly:

```
reliability = 0.50 * historical_accuracy
            + 0.25 * min(account_age_days / 3650, 1.0)
            + 0.10 * normalized_follower_count
            + 0.10 * is_verified
            - 0.08 * previous_strikes
```

Where `normalized_follower_count = log10(followers + 1) / log10(500001)`. The result is clamped to [0.05, 1.0].

This composite design means the agent cannot decompose reliability into its parts — it must treat it as a single noisy signal alongside `account_age_bucket` (which leaks partial information about one component).

---

## Signal Generation Details

Signals are generated by sampling from Gaussian distributions centered on difficulty-specific means with per-difficulty standard deviations (sigma). For easy and medium tiers, each label (misinfo/real) has fixed signal centers. For the hard tier, one of three archetype profiles is randomly selected per post, creating multimodal signal distributions that defeat simple threshold classifiers.

An **adversarial mixing** mechanism blends signal centers from the opposite label at configurable rates (9% for medium, 30% for hard), producing posts where individual signals contradict each other — e.g., a misinfo post with high fact-check score but also high virality.

Headlines are drawn from curated template pools (13 per category/label/style combination for easy/medium, 3 per category/label for hard) with random hashtag injection, @mention injection, and capitalization variation to increase surface diversity.
