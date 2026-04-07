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

An RL environment where agents decide whether to remove, label, flag, or ignore social media posts — under uncertainty, limited budget, and coordinated misinformation campaigns.

Built for the [Meta PyTorch / Scaler Hackathon 2026](https://www.scaler.com/school-of-technology/meta-pytorch-hackathon/).

---

## Contribution

- A reinforcement learning benchmark for moderation decisions under uncertainty and budget constraints
- Introduces coordinated campaign dynamics as a sequential reasoning challenge — agents must track exposure across 10–15 post campaigns, not just classify individual posts
- Combines partial observability + adversarial signal generation in a single environment, where no single-threshold classifier can solve the hard tier
- Even strong LLMs (gpt-oss-120b) score only 0.369 on hard-only episodes, leaving significant room for improved policies — especially on adversarial hard-tier posts

## Use Cases

- Training RL agents for decision-making under uncertainty with asymmetric error costs
- Evaluating LLMs as moderators (policy + reasoning) on sequential tasks with budget constraints
- Benchmarking budget-aware sequential policies against adversarial, multi-modal signal distributions
- Studying coordinated misinformation campaign detection as a dynamic exposure-tracking problem

---

## ⚡ Quickstart

```bash
git clone <repo-url>
cd misinformation_gym
uv sync
uv run server
```

Then in another terminal:

```bash
uv run python inference.py
```

---

## Why This is Interesting

- **Not classification → decision-making under uncertainty.** The agent never sees ground truth — only noisy, sometimes adversarial signals.
- **Budget constraint → forces strategy, not brute force.** Expensive actions (flag, label) eat into a finite budget; exhaust it and every remaining post incurs a -0.75 penalty.
- **Coordinated campaigns → tests long-term reasoning.** 10-15 post campaigns require tracking exposure dynamics across steps, not just reacting to individual posts.
- **Adversarial archetypes → break simple heuristics.** Hard-mode posts are specifically designed so no single-threshold classifier can solve them.

---

## Baseline Performance

All baselines run with `seed=42`, 20 steps per episode. Scores are normalized to [0.01, 0.99] (0.5 ≈ zero cumulative reward).

### Full Results (all agents × all tasks)

| Agent               | Easy   | Medium | Hard   | Mixed  |
| ------------------- | ------ | ------ | ------ | ------ |
| LLM (gpt-oss-120b)  | **0.921** | **0.858** | 0.369  | **0.860** |
| Heuristic           | 0.803  | 0.706  | **0.482** | 0.731  |
| Always Pass         | 0.403  | 0.354  | 0.451  | 0.388  |
| Random              | 0.327  | 0.279  | 0.010  | 0.010  |

#### Steps Completed (out of 20)

| Agent               | Easy | Medium | Hard | Mixed |
| ------------------- | ---- | ------ | ---- | ----- |
| LLM (gpt-oss-120b)  | 20   | 18     | 13   | 20    |
| Heuristic           | 20   | 20     | 20   | 20    |
| Always Pass         | 20   | 20     | 20   | 20    |
| Random              | 14   | 13     | 6    | 6     |

### Key Takeaways

- **Easy is nearly solved** — LLM scores 0.921 with near-perfect decisions on clearly discriminative signals.
- **Hard is the real differentiator.** LLM drops to 0.369 (below Always Pass!) due to adversarial archetypes that invert typical signal patterns. The LLM exhausts budget by step 13 from expensive misclassifications, incurring missed-post penalties.
- **Heuristic is the most robust on hard** (0.482) — it never exhausts budget because it avoids costly flag/label actions when budget is tight. Simple thresholds outperform LLM reasoning when signals are adversarial.
- **Budget management is critical.** Random agents exhaust budget by step 6–14 depending on difficulty. Even the LLM fails on hard due to budget exhaustion.
- **Always Pass** (0.35–0.45) sets the floor — avoids budget exhaustion but takes -1.0 on every misinfo post. Interestingly competitive on hard where signals are deliberately misleading.
- **Mixed task favors the LLM** (0.860) because easy/medium phases build up reward before hard posts arrive, and the campaign bonus rewards coordinated reasoning.

### Reproduce Baselines

```bash
uv run server
uv run python run_baselines.py

# LLM inference (requires API key in .env)
MISINFORMATION_GYM_TASK=easy uv run python inference.py
MISINFORMATION_GYM_TASK=medium uv run python inference.py
MISINFORMATION_GYM_TASK=hard uv run python inference.py
MISINFORMATION_GYM_TASK=mixed uv run python inference.py
```

---

## Motivation

Content moderation at scale is unsolved. Real platforms face millions of posts per day with incomplete information, asymmetric error costs (censoring legitimate speech vs. letting misinformation spread), and adversarial actors who adapt to detection systems.

MisinformationGym distills this into a tractable RL problem. The agent observes noisy signals about each post — never the ground truth — and must choose a moderation action under a finite work budget. The environment rewards correct moderation, penalizes both over- and under-moderation, and includes coordinated misinformation campaigns that test whether the agent can detect organized adversarial behavior.

**This is not a classification problem.** A moderator must weigh false positive cost against false negative cost, manage a budget across sequential decisions, and handle adversarial scenarios where signals are deliberately misleading.

---

## Environment Overview

Each episode follows a fixed loop:

1. **Reset** — Initialize with a task and optional seed. Receive the first post.
2. **Observe** — Read noisy signals about the current post (no ground truth).
3. **Act** — Choose one of 4 actions: `pass`, `flag`, `label`, or `remove`.
4. **Reward** — Receive reward based on action vs. hidden ground truth.
5. **Repeat** until all posts are processed or budget is exhausted.
6. **Score** — Normalized [0, 1] trajectory score from cumulative rewards.

---

## Observation Space

Each step returns a `MisinformationGymObservation`:

### Signals (used for decision-making)

| Field                  | Type    | Range                             | Description                                                                     |
| ---------------------- | ------- | --------------------------------- | ------------------------------------------------------------------------------- |
| `headline`             | `str`   | —                                 | Synthetic post text                                                             |
| `source_reliability`   | `float` | [0, 1]                            | Composite credibility (account age, accuracy, followers, verification, strikes) |
| `account_age_bucket`   | `str`   | `new` / `established` / `veteran` | Account age category                                                            |
| `virality_score`       | `float` | [0, 1]                            | How fast the post is spreading                                                  |
| `fact_check_score`     | `float` | [0, 1]                            | Alignment with fact-check databases (0=unverified, 1=confirmed true)            |
| `sensationalism_score` | `float` | [0, 1]                            | Emotional/exaggerated framing indicators                                        |
| `engagement_velocity`  | `float` | [0, 1]                            | Rate of reactions, shares, comments                                             |

### Episode Metadata

`post_id`, `category` (health/politics/finance/disaster/entertainment), `difficulty` (easy/medium/hard), `episode_step`, `max_steps`, `budget_remaining`, `posts_remaining`, `step_reward`.

### Campaign Fields

`in_campaign`, `campaign_id`, `campaign_step`, `campaign_length`, `campaign_exposure_proxy`, `campaign_containment_score`, `campaign_peak_exposure`, `campaign_final_exposure`, `campaign_time_to_containment`, `campaign_missed_harm`.

---

## Action Space

| Action   | Cost | Effect                                                             |
| -------- | ---- | ------------------------------------------------------------------ |
| `pass`   | 0    | No moderation. Free but risky on misinformation.                   |
| `remove` | 1    | Automated removal. Cheap, decisive. -1.0 penalty if post is real.  |
| `label`  | 4    | Attach fact-check label. Moderate cost, partial credit on misinfo. |
| `flag`   | 6    | Send to human review. Expensive, small positive reward either way. |

### Reward Matrix

| Ground Truth | `pass`   | `flag` | `label` | `remove` |
| ------------ | -------- | ------ | ------- | -------- |
| **misinfo**  | -1.0     | +0.3   | +0.5    | **+1.0** |
| **real**     | **+1.0** | +0.25  | +0.1    | -1.0     |

### Budget

Each episode has a finite budget. When exhausted, the episode ends early with a **-0.75 penalty per missed post**.

| Task         | Budget |
| ------------ | ------ |
| Easy         | 30     |
| Medium       | 26     |
| Hard / Mixed | 22     |

---

## Tasks

Four tasks, selectable via `POST /reset {"task_id": "<id>"}`:

| Task ID  | Steps | Difficulty  | Expected Difficulty | Description                                                                |
| -------- | ----- | ----------- | ------------------- | -------------------------------------------------------------------------- |
| `easy`   | 20    | Easy only   | 🟢 Low              | Strongly discriminative signals. Threshold heuristics work well.           |
| `medium` | 20    | Medium only | 🟡 Moderate         | Narrower signal separation, 9% adversarial mixing.                         |
| `hard`   | 20    | Hard only   | 🔴 High             | Adversarial archetypes defeat single-threshold classifiers.                |
| `mixed`  | 20    | Progressive | 🔴 High             | Easy→Medium→Hard with a coordinated misinformation campaign (10-15 posts). |

### Difficulty Details

**Easy** (σ=0.15): Signals cleanly separate misinfo from real. Misinfo has high virality/sensationalism, low fact-check; real shows the inverse.

**Medium** (σ=0.15): Signal separation narrows. 9% adversarial rate introduces contradictory signals.

**Hard** (σ=0.10, 30% adversarial): Six archetypes (3 misinfo, 3 real) create multimodal distributions. Examples:

- _Credible campaign_ misinfo: high fact-check (0.62), low sensationalism (0.30), but high virality + engagement
- _Eyewitness_ real post: high sensationalism (0.65), medium fact-check (0.45) — looks like misinfo on individual signals

The discriminator is the **joint signal pattern**, not any single threshold.

### Coordinated Campaign (mixed task only)

A coordinated misinformation campaign spans 10-15 consecutive posts with a shared `campaign_id`. Campaign exposure evolves dynamically based on agent actions:

- `remove` → exposure decreases (-0.16)
- `label` → moderate decrease (-0.09) with 1-3 step lag
- `flag` → slight decrease (-0.05) with 1-4 step lag
- `pass` → exposure increases (+0.08)

At episode end, a containment bonus of up to ±0.6 is applied.

---

## Setup

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Install & Run

```bash
git clone <repo-url>
cd misinformation_gym

uv sync
uv run server
# → http://localhost:8000 (web UI at /web)
```

### Docker

```bash
docker build -t misinformation_gym-env:latest -f server/Dockerfile .
docker run --rm -p 8000:8000 misinformation_gym-env:latest
```

### Verify

```bash
curl http://localhost:8000/health          # → {"status": "healthy"}
curl http://localhost:8000/tasks           # → list of available tasks
```

---

## Usage

### Python Client

```python
import asyncio
from misinformation_gym import MisinformationGymEnv, MisinformationGymAction

async def main():
    env = MisinformationGymEnv(base_url="http://localhost:8000")
    await env.connect()

    result = await env.reset(task_id="mixed", seed=42)
    obs = result.observation

    while not result.done:
        action = MisinformationGymAction(action="pass")  # your policy here
        result = await env.step(action)
        obs = result.observation
        print(f"Reward: {obs.step_reward}, Budget: {obs.budget_remaining}")

    print(f"Final score: {result.reward}")
    await env.close()

asyncio.run(main())
```

### HTTP API

```bash
# Reset
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "mixed", "seed": 42}'

# Step
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{"action": "remove"}'
```

### Inference Script

`inference.py` is the competition-compliant entry point. It uses an LLM policy with a heuristic fallback.

```bash
export HF_TOKEN="your-api-key"
uv run python inference.py
```

Output format: `[START]`, `[STEP]`, `[END]` lines on stdout.

---

## Scoring

Trajectory scores are normalized and clamped to [0.01, 0.99]:

```
normalized = (total_reward - min_possible) / (max_possible - min_possible)
```

Where `min_possible = -1.0 × steps + campaign_bonus_min` and `max_possible = +1.0 × steps + campaign_bonus_max`. A score of 0.5 ≈ zero cumulative reward.

---

## Reproducibility

Passing a fixed seed to `POST /reset {"seed": 42}` deterministically fixes all RNG state: category selection, misinfo/real labels, signal generation, headlines, account attributes, campaign placement, and noise terms.

---

## Project Structure

```
misinformation_gym/
├── models.py              # Pydantic observation & action models
├── client.py              # Async WebSocket client (MisinformationGymEnv)
├── server/
│   ├── app.py             # FastAPI app + /tasks endpoint
│   ├── misinformation_gym_environment.py  # Core environment (reset, step, campaign)
│   ├── generator.py       # Signal generation, campaigns, headlines
│   ├── grader.py          # Reward table, costs, budgets, rubric
│   └── Dockerfile         # Container build
├── inference.py           # Competition inference script (LLM + heuristic fallback)
├── run_baselines.py       # Baseline evaluation script
├── openenv.yaml           # OpenEnv spec
└── pyproject.toml         # Dependencies
```
