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

> **About this fork.** This is my copy of **MisinformationGym**, which I built with Naman Bansal for the **Meta PyTorch / Scaler Hackathon 2026**. The original is [namanbnsl/misinformation_gym](https://github.com/namanbnsl/misinformation_gym).
>
> **My part:** the inference and baseline-scoring script (`inference.py`), work on the episode generator and grader (`server/generator.py`, `server/grader.py`) and the submission write-up.

# MisinformationGym

An RL environment where agents decide whether to remove, label, flag, or ignore social media posts — under uncertainty, limited budget, and coordinated misinformation campaigns.

Built for the [Meta PyTorch / Scaler Hackathon 2026](https://www.scaler.com/school-of-technology/meta-pytorch-hackathon/).

---

## Contribution

**MisinformationGym treats content moderation as a budget-constrained sequential decision problem under adversarial signal manipulation.**

Unlike prior moderation benchmarks that frame the task as binary classification on static datasets, this environment requires agents to:

- **Manage finite resources** across sequential decisions — actions have asymmetric costs (pass=0, remove=1, flag=2, label=3), forcing budget-aware strategy rather than brute-force classification
- **Track coordinated campaigns** spanning 10–15 posts with shared exposure dynamics, requiring long-horizon reasoning beyond per-post reactions
- **Reason under adversarial noise** — hard-tier posts use six archetypes that defeat any single-threshold classifier, demanding joint signal pattern analysis
- **All four actions are strategically necessary** — flag (cost=2, +0.4 on either outcome) is the optimal hedge for uncertain posts, creating genuine multi-action depth

## Use Cases

- Training RL agents for decision-making under uncertainty with asymmetric error costs
- Evaluating LLMs as moderators (policy + reasoning) on sequential tasks with budget constraints
- Benchmarking budget-aware sequential policies against adversarial, multi-modal signal distributions
- Studying coordinated misinformation campaign detection as a dynamic exposure-tracking problem

---

## ⚡ Quickstart

Requires [uv](https://docs.astral.sh/uv/) — a fast Python package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
git clone https://github.com/Anvay2011/Meta_Hackathon.git
cd Meta_Hackathon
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

All baselines run with `seed=42`, 20 steps per episode.

| Agent                  | Easy      | Medium    | Hard      | Mixed     |
| ---------------------- | --------- | --------- | --------- | --------- |
| LLM (gpt-oss-120b)     | **0.880** | **0.800** | **0.650** | 0.766     |
| Heuristic              | 0.797     | 0.753     | 0.550     | **0.879** |
| Random                 | 0.560     | 0.502     | 0.486     | 0.489     |
| Always Pass            | 0.400     | 0.350     | 0.450     | 0.388     |

Every agent completes all 20 steps, except Random, which runs out of budget early on medium (15 steps) and hard (18 steps).

### Key Takeaways

- **LLM leads on easy/medium/hard** — signal-level reasoning beats the threshold heuristic on every single-difficulty task. Hard mode (0.650 vs 0.550) is the sharpest differentiator.
- **Hard is the real test.** Six adversarial archetypes create a multimodal signal distribution that no single threshold can solve. The LLM reasons about budget and signal uncertainty jointly; the heuristic relies on fixed thresholds and `flag` as a conservative hedge.
- **Heuristic wins on mixed (0.879 vs 0.766)** — the mixed task rewards consistent budget discipline across 20 steps with a coordinated campaign. The deterministic heuristic never misclassifies; the LLM accumulates a few -1.0 errors in the medium/hard phases that compound against the campaign containment bonus.
- **`flag` raises the floor for uncertain agents.** Random (0.486–0.560) beats Always Pass on hard and medium because random flag draws (+0.4 on either outcome) cushion the downside of wrong guesses.
- **Always Pass** sets a meaningful lower bound — it avoids budget exhaustion but takes -1.0 on every misinfo post.

### Hard Mode: Budget Discipline is the Skill

On hard mode the six adversarial signal archetypes are specifically designed so no single-threshold classifier reliably separates misinfo from real. The correct response is **budget-conservative hedging** with `flag` (cost=2, +0.4 regardless) rather than committing to `remove`/`pass` on ambiguous signals. Agents that exhaust their 22-unit budget incur -0.75 per missed post — the environment is explicitly testing whether an agent can recognize when *not* to act confidently.

### Reproduce Baselines

```bash
uv run server

# In another terminal: heuristic on all four tasks, random and always-pass on mixed
uv run python run_baselines.py

# LLM (the table used gpt-oss-120b; without MODEL_NAME the script uses Qwen/Qwen2.5-72B-Instruct)
export HF_TOKEN="your-api-key"
export MODEL_NAME="openai/gpt-oss-120b"
MISINFORMATION_GYM_TASK=easy uv run python inference.py
MISINFORMATION_GYM_TASK=medium uv run python inference.py
MISINFORMATION_GYM_TASK=hard uv run python inference.py
MISINFORMATION_GYM_TASK=mixed uv run python inference.py
```

For the random and always-pass scores on the other tasks, change `task="mixed"` in `main()` of `run_baselines.py`.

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

Each action has a distinct optimal regime:

| Action   | Cost | Optimal when…                                      | Effect                                                          |
| -------- | ---- | -------------------------------------------------- | --------------------------------------------------------------- |
| `pass`   | 0    | Confident the post is real (p_misinfo < 30%)       | Free, +1.0 on real, -1.0 on misinfo                            |
| `remove` | 1    | Highly confident it's misinfo (p_misinfo > 70%)    | Cheap, decisive. +1.0 on misinfo, -1.0 on real                 |
| `flag`   | 2    | Genuinely uncertain (30% < p_misinfo < 70%)        | Hedge: **+0.4 regardless** of ground truth. Safe under noise.  |
| `label`  | 3    | Moderately confident it's misinfo (p_misinfo > 55%)| Partial credit. +0.5 on misinfo, +0.1 on real                  |

### Reward Matrix

| Ground Truth | `pass`   | `flag`   | `label` | `remove` |
| ------------ | -------- | -------- | ------- | -------- |
| **misinfo**  | -1.0     | **+0.4** | +0.5    | **+1.0** |
| **real**     | **+1.0** | **+0.4** | +0.1    | -1.0     |

`flag` is the only action that guarantees positive reward on either outcome — it exists specifically to handle the adversarial and uncertain regimes where committing to `pass` or `remove` risks a -1.0 penalty.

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
git clone https://github.com/Anvay2011/Meta_Hackathon.git
cd Meta_Hackathon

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

- `HF_TOKEN` must be exported in the shell. The script does not read a `.env` file.
- With no `MISINFORMATION_GYM_TASK`, it runs all four tasks.
- If the model can't be reached, the script falls back to the heuristic and says so on stderr (`model_call_failed`), so check for that before trusting a score.
- The `openai` package it uses is installed by `uv sync`, as a dependency of `openenv-core`.

Output format: `[START]`, `[STEP]`, `[END]` lines on stdout.

---

<details>
<summary><strong>Scoring Details</strong></summary>

Trajectory scores are normalized and clamped to [0.01, 0.99]:

```
normalized = (total_reward - min_possible) / (max_possible - min_possible)
```

Where `min_possible = -1.0 × steps + campaign_bonus_min` and `max_possible = +1.0 × steps + campaign_bonus_max`. A score of 0.5 ≈ zero cumulative reward.

See [`server/grader.py`](server/grader.py) for the full implementation.

</details>

---

## Reproducibility

Passing a fixed seed to `POST /reset {"seed": 42}` deterministically fixes all RNG state: category selection, misinfo/real labels, signal generation, headlines, account attributes, campaign placement, and noise terms.

---

## Project Structure

```
<repo root>
├── misinformation_gym/    # Thin wrappers so the code also imports as a package from a checkout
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


## Licence

MIT, see [LICENSE](LICENSE).
