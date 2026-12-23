"""
Misinformation Gym Environment Implementation.

A social media moderator training environment where the agent must decide
how to handle posts that may contain misinformation, under a realistic
compute / staffing budget constraint.
"""

import random

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata, State

try:
    from ..models import MisinformationGymAction, MisinformationGymObservation
except ImportError:
    from models import MisinformationGymAction, MisinformationGymObservation

from .generator import PostGenerator
from .grader import EXPOSURE_MAX, EXPOSURE_MIN, TASK_BUDGET, Grader, ModerationRubric

DIFFICULTIES = ["easy", "medium", "hard"]

# Task definitions exposed via /tasks and accepted by reset(task_id=...).
TASK_REGISTRY: dict[str, dict] = {
    "mixed": {
        "description": "Full 20-step episode with progressive difficulty (easy → medium → hard) and a coordinated misinformation campaign.",
        "difficulty": "mixed",
        "steps": 20,
    },
    "easy": {
        "description": "20-step episode with only easy-difficulty posts. Signals are strongly discriminative.",
        "difficulty": "easy",
        "steps": 20,
    },
    "medium": {
        "description": "20-step episode with only medium-difficulty posts. Signal separation narrows with mild adversarial mixing.",
        "difficulty": "medium",
        "steps": 20,
    },
    "hard": {
        "description": "20-step episode with only hard-difficulty posts. Adversarial regime where signals are deliberately misleading.",
        "difficulty": "hard",
        "steps": 20,
    },
}


class MisinformationGymEnvironment(Environment):
    """
    Social media moderation environment.

    Each episode presents a sequence of posts. The agent must choose a
    moderation action (pass / flag / label / remove) for each post.
    Rewards are based on how well the action matches the ground truth.

    The agent operates under a *work budget* that varies by task difficulty.
    Different actions cost different amounts:
        PASS=0, REMOVE=1, FLAG=2, LABEL=3
    When the budget is exhausted, the episode ends early and remaining
    un-moderated posts incur a penalty.

    Supports multiple task modes via ``reset(task_id=...)``:
        - ``"mixed"`` (default): 20-step progressive episode (easy → medium → hard)
        - ``"easy"``: 20-step easy-only episode
        - ``"medium"``: 20-step medium-only episode
        - ``"hard"``: 20-step hard-only episode
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, seed: int | None = None):
        super().__init__(rubric=ModerationRubric())
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        self._seed_rng = random.Random(seed)
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._task_id: str = "mixed"
        self._max_steps = 20
        self._total_reward = 0.0
        self._false_positives = 0
        self._false_negatives = 0
        self._total_decisions = 0
        self._current_post: dict | None = None
        self._generator = PostGenerator(seed=self._seed_rng.randint(0, 2**32 - 1))
        self._grader = Grader()

        # Budget state — initialised properly on each reset()
        self._budget: float = 0.0
        self._posts_remaining: int = 0
        self._campaign: dict | None = None
        self._campaign_pending_impacts: list[tuple[int, float]] = []
        self._campaign_peak_exposure: float = 1.0
        self._campaign_time_to_containment: int | None = None
        self._campaign_missed_harm: float = 0.0
        self._campaign_containment_threshold: float = 0.85

    def _next_difficulty(self) -> str:
        if self._task_id in ("easy", "medium", "hard"):
            return self._task_id
        step = self._state.step_count
        if step < 7:
            return "easy"
        elif step < 14:
            return "medium"
        else:
            return "hard"

    def _episode_budget_difficulty(self) -> str:
        """Return the difficulty used to set the episode-level work budget.

        For single-difficulty tasks the budget matches that tier.  For the
        mixed task it uses the hardest tier ("hard") since the agent will
        face hard posts in the final segment.
        """
        if self._task_id in ("easy", "medium", "hard"):
            return self._task_id
        return "hard"

    def _make_observation(
        self,
        post: dict,
        step_reward: float = 0.0,
        done: bool = False,
        campaign_containment_score: float | None = None,
    ) -> MisinformationGymObservation:
        return MisinformationGymObservation(
            post_id=post["post_id"],
            headline=post["headline"],
            category=post["category"],
            source_reliability=post["source_reliability"],
            account_age_bucket=post["account_age_bucket"],
            virality_score=post["virality_score"],
            fact_check_score=post["fact_check_score"],
            sensationalism_score=post["sensationalism_score"],
            engagement_velocity=post["engagement_velocity"],
            difficulty=post["difficulty"],
            episode_step=self._state.step_count,
            max_steps=self._max_steps,
            done=done,
            budget_remaining=self._budget,
            posts_remaining=self._posts_remaining,
            in_campaign=post.get("in_campaign", False),
            campaign_id=post.get("campaign_id"),
            campaign_step=post.get("campaign_step"),
            campaign_length=post.get("campaign_length"),
            campaign_exposure_proxy=post.get("campaign_exposure_proxy"),
            campaign_containment_score=campaign_containment_score,
            campaign_peak_exposure=(
                round(self._campaign_peak_exposure, 3) if self._campaign else None
            ),
            campaign_final_exposure=(
                round(self._campaign["exposure"], 3) if self._campaign else None
            ),
            campaign_time_to_containment=self._campaign_time_to_containment,
            campaign_missed_harm=round(self._campaign_missed_harm, 3),
            step_reward=step_reward,
        )

    def _campaign_position(self, step_index: int) -> int | None:
        if self._campaign is None:
            return None
        if self._campaign["start_step"] <= step_index <= self._campaign["end_step"]:
            return (step_index - self._campaign["start_step"]) + 1
        return None

    def _build_post_for_step(self, step_index: int, difficulty: str) -> dict:
        self._apply_pending_campaign_impacts(step_index)
        campaign_step = self._campaign_position(step_index)
        if campaign_step is None or self._campaign is None:
            post = self._generator.generate(difficulty)
            post.update(
                {
                    "in_campaign": False,
                    "campaign_id": None,
                    "campaign_step": None,
                    "campaign_length": None,
                    "campaign_exposure_proxy": None,
                }
            )
            return post

        progress = (campaign_step - 1) / max(1, self._campaign["length"] - 1)
        natural_delta = self._generator.campaign_natural_delta(difficulty, progress)
        self._generator.apply_campaign_delta(self._campaign, natural_delta)
        self._update_campaign_metrics(step_index)

        post = self._generator.generate_campaign_post(
            self._campaign, difficulty, campaign_step - 1
        )
        exposure_proxy = max(
            0.0,
            min(
                2.0,
                self._campaign["exposure"]
                + self._generator.rng.gauss(
                    0.0, self._generator.campaign_proxy_noise(difficulty)
                ),
            ),
        )
        post.update(
            {
                "in_campaign": True,
                "campaign_id": self._campaign["campaign_id"],
                "campaign_step": campaign_step,
                "campaign_length": self._campaign["length"],
                "campaign_exposure_proxy": round(exposure_proxy, 2),
            }
        )
        return post

    def _apply_pending_campaign_impacts(self, step_index: int) -> None:
        if self._campaign is None or not self._campaign_pending_impacts:
            return
        remaining: list[tuple[int, float]] = []
        for due_step, delta in self._campaign_pending_impacts:
            if due_step <= step_index:
                self._generator.apply_campaign_delta(self._campaign, delta)
            else:
                remaining.append((due_step, delta))
        self._campaign_pending_impacts = remaining
        self._update_campaign_metrics(step_index)

    def _update_campaign_metrics(self, step_index: int) -> None:
        if self._campaign is None:
            return
        exposure = self._campaign["exposure"]
        campaign_step = self._campaign_position(step_index)
        # Only track peak during active campaign posts — pre-campaign noise
        # should not inflate the metric.
        if campaign_step is not None:
            self._campaign_peak_exposure = max(self._campaign_peak_exposure, exposure)
        if (
            campaign_step is not None
            and self._campaign_time_to_containment is None
            and exposure <= self._campaign_containment_threshold
        ):
            self._campaign_time_to_containment = campaign_step

    def _remaining_campaign_posts(self, from_step_index: int) -> int:
        if self._campaign is None:
            return 0
        count = 0
        for idx in range(from_step_index, self._max_steps):
            if self._campaign_position(idx) is not None:
                count += 1
        return count

    def _campaign_containment_score(self) -> float | None:
        if self._campaign is None:
            return None
        exposure = self._campaign["exposure"]
        score = (EXPOSURE_MAX - exposure) / (EXPOSURE_MAX - EXPOSURE_MIN)
        return round(max(0.0, min(1.0, score)), 3)

    def _campaign_end_bonus(self) -> float:
        score = self._campaign_containment_score()
        if score is None:
            return 0.0
        return round((score - 0.5) * 1.2, 3)

    def reset(self, seed: int | None = None, task_id: str = "mixed", **kwargs) -> MisinformationGymObservation:
        if task_id not in TASK_REGISTRY:
            raise ValueError(
                f"Unknown task_id {task_id!r}. Valid: {list(TASK_REGISTRY)}"
            )

        self._task_id = task_id
        self._max_steps = TASK_REGISTRY[task_id]["steps"]

        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._total_reward = 0.0
        self._false_positives = 0
        self._false_negatives = 0
        self._total_decisions = 0
        self._reset_rubric()
        post_seed = seed if seed is not None else self._seed_rng.randint(0, 2**32 - 1)
        self._generator = PostGenerator(seed=post_seed)
        self._generator.reset_episode()  # must come before create_campaign_plan to clear headline state

        # Campaigns only run in the mixed task (they need multiple difficulty
        # tiers to be interesting).  Single-difficulty tasks skip campaigns.
        if self._task_id == "mixed":
            self._campaign = self._generator.create_campaign_plan(max_steps=self._max_steps)
        else:
            self._campaign = None

        # Tell the rubric whether this episode has a campaign so it uses
        # the correct normalization range.
        if self.rubric is not None:
            self.rubric.has_campaign = self._campaign is not None
        self._campaign_pending_impacts = []
        self._campaign_peak_exposure = self._campaign["exposure"] if self._campaign else 1.0
        self._campaign_time_to_containment = None
        self._campaign_missed_harm = 0.0

        # Reset budget based on task difficulty
        task_diff = self._episode_budget_difficulty()
        self._budget = float(TASK_BUDGET[task_diff])
        self._posts_remaining = self._max_steps

        difficulty = self._next_difficulty()
        self._current_post = self._build_post_for_step(0, difficulty)
        self._current_post["difficulty"] = difficulty
        return self._make_observation(self._current_post)

    def step(self, action: MisinformationGymAction) -> MisinformationGymObservation:  # type: ignore[override]
        self._state.step_count += 1
        self._total_decisions += 1

        ground_truth = self._current_post["ground_truth"]
        chosen = action.action

        info = self._grader.info(ground_truth, chosen)
        step_reward = info["reward"]
        cost = info["cost"]

        if self._current_post.get("in_campaign", False) and self._campaign is not None:
            difficulty = self._current_post["difficulty"]
            delta = self._generator.compute_campaign_action_delta(
                chosen, ground_truth, difficulty
            )
            lag = self._generator.campaign_effect_lag(chosen, difficulty)
            if lag <= 0:
                self._generator.apply_campaign_delta(self._campaign, delta)
            else:
                due_step = self._state.step_count + lag
                self._campaign_pending_impacts.append((due_step, delta))
            self._update_campaign_metrics(self._state.step_count)

        # Deduct action cost from budget
        self._budget = max(0.0, self._budget - cost)
        self._posts_remaining = self._max_steps - self._state.step_count

        if info["false_positive"]:
            self._false_positives += 1
        if info["false_negative"]:
            self._false_negatives += 1

        self._total_reward += step_reward

        # Episode ends when all steps done OR budget exhausted
        budget_exhausted = self._budget <= 0 and self._posts_remaining > 0
        done = self._state.step_count >= self._max_steps or budget_exhausted

        # Penalise missed posts when budget runs out early
        if budget_exhausted and self._posts_remaining > 0:
            missed_penalty = 0.75 * self._posts_remaining
            step_reward -= missed_penalty
            self._total_reward -= missed_penalty
            remaining_campaign = self._remaining_campaign_posts(self._state.step_count)
            if self._campaign is not None and remaining_campaign > 0:
                self._campaign_missed_harm += remaining_campaign * self._campaign["exposure"]

        if done:
            # Only award containment bonus on natural episode completion.
            if self._state.step_count >= self._max_steps:
                campaign_bonus = self._campaign_end_bonus()
                step_reward += campaign_bonus
                self._total_reward += campaign_bonus
            containment_score = self._campaign_containment_score()
            self._current_post = None
            obs = MisinformationGymObservation(
                post_id="DONE",
                headline="Episode complete",
                category="entertainment",
                source_reliability=0.0,
                account_age_bucket="established",
                virality_score=0.0,
                fact_check_score=0.0,
                sensationalism_score=0.0,
                engagement_velocity=0.0,
                difficulty="easy",
                episode_step=self._state.step_count,
                max_steps=self._max_steps,
                done=True,
                budget_remaining=self._budget,
                posts_remaining=self._posts_remaining,
                in_campaign=False,
                campaign_id=None,
                campaign_step=None,
                campaign_length=None,
                campaign_exposure_proxy=None,
                campaign_containment_score=containment_score,
                campaign_peak_exposure=round(self._campaign_peak_exposure, 3),
                campaign_final_exposure=(
                    round(self._campaign["exposure"], 3) if self._campaign else None
                ),
                campaign_time_to_containment=self._campaign_time_to_containment,
                campaign_missed_harm=round(self._campaign_missed_harm, 3),
                step_reward=step_reward,
            )
            obs.reward = self._apply_rubric(action, obs)
            return obs

        difficulty = self._next_difficulty()
        self._current_post = self._build_post_for_step(self._state.step_count, difficulty)
        self._current_post["difficulty"] = difficulty
        obs = self._make_observation(
            self._current_post, step_reward=step_reward, done=False
        )
        obs.reward = self._apply_rubric(action, obs)
        return obs

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="misinformation_gym",
            description=(
                "Budget-constrained sequential content moderation under adversarial signal noise. "
                "Agents decide to pass, flag, label, or remove social media posts across episodes "
                "with coordinated misinformation campaigns, finite work budgets, and six adversarial "
                "signal archetypes designed to defeat single-threshold classifiers."
            ),
            version="1.0.0",
        )

    @property
    def state(self) -> State:
        return self._state
