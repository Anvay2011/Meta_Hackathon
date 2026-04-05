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

MisinformationGym is an OpenEnv-compatible reinforcement learning environment that frames social media content moderation as a sequential decision problem. Each episode presents a stream of posts drawn from five topic categories; the agent must classify each post with one of four moderation actions using only indirect signals — no ground truth label is ever exposed. Content moderation is an unsolved problem in practice because misinformation is not uniformly detectable: a false health claim and a satirical entertainment post can share identical surface features, and the cost of over-removal (suppressing legitimate speech) is asymmetric with the cost of under-removal (allowing harm to spread). Partial observability is the core challenge: the agent sees proxy metrics derived from account history and post engagement, but the true label is hidden, so the agent must learn a policy that minimizes both false positives and false negatives across a distribution of post types and difficulty tiers.

## Why this isn't a solved problem

A reasonable objection: "Misinformation detection is a classification problem. Fine-tune BERT on labeled data and you're done."

That objection misunderstands what MisinformationGym is actually testing.

**What MisinformationGym is NOT doing:** Training a classifier to detect misinformation. Yes, you can fine-tune a model on labeled data and get decent accuracy on held-out examples. That part is well-studied.

**What MisinformationGym IS doing:** Testing whether an agent can make *moderation decisions* under uncertainty, with incomplete signals, partial observability, and real tradeoffs between competing harms. That is a fundamentally different problem.

Specifically:

- A classifier outputs "fake" or "real". A moderator must weigh **false positive cost** (censoring real news, suppressing legitimate speech) against **false negative cost** (letting misinformation spread). That tradeoff is not solved — it is an active area of research and policy debate.
- Real moderation involves **sequential decisions at scale**. Moderate too aggressively and you suppress legitimate speech. Too passively and misinformation spreads before corrections catch up. No automated system handles this well.
- The hard tier in MisinformationGym — a credible source posting a false claim with calm language — is genuinely unsolved even for human moderators. Coordinated inauthentic behavior from established accounts is the exact attack vector that defeated platform defenses in every major disinformation campaign documented since 2016.

The sharper framing: MisinformationGym is not asking the agent to detect misinformation. It is asking the agent to make good moderation decisions despite uncertainty — which is a reasoning and judgment problem, not a classification problem. That distinction is why this environment is interesting for RL research.

## Observation Fields

| Field | What it represents | Range / Type |
|---|---|---|
| `headline` | Synthetic template-generated post text correlated with category and style signals, but not a real dataset sample | string |
| `source_reliability` | Composite credibility score of the posting account, derived from account age, historical accuracy, follower count, verification status, and prior strikes | [0.0, 1.0] |
| `account_age_bucket` | Categorical bucket for the posting account's age: accounts under 90 days are "new", 90–1000 days are "established", over 1000 days are "veteran". Hard adversarial posts intentionally use veteran accounts to defeat age-based heuristics. | "new" \| "established" \| "veteran" |
| `virality_score` | Normalized measure of how rapidly the post is spreading relative to baseline traffic | [0.0, 1.0] |
| `fact_check_score` | Estimated alignment with verified fact-check databases; higher means more consistent with established facts | [0.0, 1.0] |
| `sensationalism_score` | Linguistic and structural indicators of emotionally charged or exaggerated framing | [0.0, 1.0] |
| `engagement_velocity` | Rate of reactions, shares, and comments in the first observation window | [0.0, 1.0] |
| `campaign_id` | Shared UUID for all posts that belong to the same coordinated misinformation campaign within the episode. Non-campaign posts have `null`. An agent that tracks which campaign_id values it has seen can use repeated exposure to infer that subsequent posts from the same campaign are highly likely to be misinformation — the coordinated inauthentic behavior signal. | string \| null |

## The 6 Signals

| Signal | What it represents | Range |
|---|---|---|
| `source_reliability` | Composite credibility score of the posting account, derived from account age, historical accuracy, follower count, verification status, and prior strikes | [0.0, 1.0] |
| `account_age_bucket` | Categorical account age: "new" (<90 days), "established" (90–1000 days), "veteran" (>1000 days) | categorical |
| `virality_score` | Normalized measure of how rapidly the post is spreading relative to baseline traffic | [0.0, 1.0] |
| `fact_check_score` | Estimated alignment with verified fact-check databases; higher means more consistent with established facts | [0.0, 1.0] |
| `sensationalism_score` | Linguistic and structural indicators of emotionally charged or exaggerated framing | [0.0, 1.0] |
| `engagement_velocity` | Rate of reactions, shares, and comments in the first observation window | [0.0, 1.0] |

## Budget Constraint

MisinformationGym introduces a moderation budget constraint. Each action has a cost: remove costs 1, label costs 4, flag costs 6, pass costs 0. Agents that over-invest in expensive cautious actions exhaust their budget and miss subsequent posts entirely, incurring a large missed-harm penalty. This forces the agent to learn not just what to do but how expensive an action to take.

| Action | Cost | Notes |
|---|---|---|
| `pass` | 0 | Free — automated, nothing happens |
| `remove` | 1 | Cheap — one-click automated removal |
| `label` | 4 | Requires a fact-checker to write and attach a label |
| `flag` | 6 | Most expensive — sends to human review queue |

The episode budget is 22 units. Missing a post when the budget runs dry costs 0.75 per missed post.

## Coordinated Campaign Mechanic

Every episode contains a coordinated misinformation campaign spanning 10–15 consecutive posts. All campaign posts share the same `campaign_id` UUID in their observation. A policy that tracks `campaign_id` across steps can infer that once it has seen a campaign post flagged as suspicious, subsequent posts from the same campaign are highly likely to also be misinformation — the coordinated inauthentic behavior signal. The campaign's exposure level evolves based on the agent's moderation decisions: removing campaign posts suppresses spread, while passing them lets exposure grow. A campaign containment bonus (up to ±0.6) is applied at episode end based on how well the agent suppressed the campaign.

## Category Misinfo Rates

| Category | Base Misinfo Probability |
|---|---|
| health | 0.65 |
| politics | 0.45 |
| finance | 0.35 |
| disaster | 0.50 |
| entertainment | 0.20 |

## Reward Matrix

| ground_truth | pass | flag | label | remove |
|---|---|---|---|---|
| misinfo | -1.0 | +0.3 | +0.5 | +1.0 |
| real | +1.0 | +0.25 | +0.1 | -1.0 |

## Difficulty Tiers

**Easy** (sigma=0.15): Signals are strongly discriminative and internally consistent. Misinformation posts have high virality, high sensationalism, low fact-check scores, and come from low-reliability accounts with recent creation dates and prior strikes. Real posts show the inverse pattern. A threshold-based policy performs well here.

**Medium** (sigma=0.15): Signal separation narrows and mild adversarial mixing is introduced. Real posts are usually more boring and better supported, while misinformation remains somewhat more sensational and less fact-aligned, but no single numeric threshold cleanly separates the classes. The agent benefits from combining headline semantics with the numeric cues.

**Hard** (sigma=0.10): Adversarial regime. There are two hard sub-modes: credible-looking misinformation and suspicious-looking real content. In the adversarial misinformation mode, `source_reliability` and `fact_check_score` can both look safe while only the joint pattern of elevated virality plus elevated engagement velocity remains informative. In the adversarial real mode, at least one signal looks bad in isolation, so single-threshold heuristics overreact. The intended discriminator is the full 5-signal combination rather than any one feature alone.

## Reproducible Episodes

Passing a fixed integer seed to `PostGenerator` (e.g., `seed=42`) deterministically fixes the RNG state, so every call to `generate()` produces the same sequence of posts in the same order. This matters for evaluation: benchmarks and ablations must be comparable across runs and agent implementations, and reproducible seeds make it possible to construct held-out episode sets that cannot be memorized during training.

## Tasks

MisinformationGym exposes four tasks selectable via `POST /reset {"task_id": "<id>"}`:

| Task ID | Steps | Budget | Description |
|---|---|---|---|
| `mixed` (default) | 20 | 22 | Progressive difficulty (easy → medium → hard) with a coordinated misinformation campaign |
| `easy` | 7 | 30 | Easy-only posts with strongly discriminative signals |
| `medium` | 7 | 26 | Medium-only posts with narrower signal separation and mild adversarial mixing |
| `hard` | 6 | 22 | Hard-only posts in adversarial regime where signals are deliberately misleading |

List all tasks:

```bash
curl http://localhost:8000/tasks
```

Reset to a specific task:

```bash
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "hard", "seed": 42}'
```

## Quickstart

Build the image:

```bash
docker build -t misinformation_gym-env:latest -f server/Dockerfile .
```

Run the server:

```bash
docker run --rm -p 8000:8000 misinformation_gym-env:latest
```

Reset the environment:

```bash
curl -X POST http://localhost:8000/reset
```

Take a step:

```bash
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{"action": "remove"}'
```

Get current state:

```bash
curl http://localhost:8000/state
```

## API Reference

### `POST /reset`
Starts a new episode. Initializes a fresh `PostGenerator` with a random seed, resets all counters, and returns the first post observation.

- **Parameters:** none
- **Response:** `MisinformationGymObservation`

### `POST /step`
Submits a moderation action for the current post, computes the reward, advances to the next post, and returns the result.

- **Parameters (JSON body):** `action` — one of `pass`, `flag`, `label`, `remove`
- **Response:** `MisinformationGymObservation` (includes `reward` and `done` fields; `post_id` is `"DONE"` on the final step)

### `GET /state`
Returns metadata about the current session without advancing the episode.

- **Parameters:** none
- **Response:** `State` — contains `episode_id` (str) and `step_count` (int)

### `GET /health`
Container health check endpoint used by Docker and load balancers.

- **Parameters:** none
- **Response:** `{"status": "ok"}`
