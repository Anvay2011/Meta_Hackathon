"""
Misinformation Gym Environment Implementation.

A social media moderator training environment where the agent must decide
how to handle posts that may contain misinformation.
"""

import random
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import MisinformationGymAction, MisinformationGymObservation
except ImportError:
    from models import MisinformationGymAction, MisinformationGymObservation

CATEGORIES = ["health", "politics", "finance", "disaster", "entertainment"]
DIFFICULTIES = ["easy", "medium", "hard"]

# Ground-truth label for each post: the "correct" action
CORRECT_ACTIONS = {"misinformation": "remove", "misleading": "label", "suspicious": "flag", "genuine": "pass"}


class MisinformationGymEnvironment(Environment):
    """
    Social media moderation environment.

    Each episode presents a sequence of posts. The agent must choose a
    moderation action (pass / flag / label / remove) for each post.
    Rewards are based on how well the action matches the ground truth.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._max_steps = 20
        self._total_reward = 0.0
        self._false_positives = 0
        self._false_negatives = 0
        self._total_decisions = 0
        self._current_post: dict | None = None

    def _generate_post(self) -> dict:
        """Generate a random post with ground-truth label."""
        difficulty = random.choice(DIFFICULTIES)
        category = random.choice(CATEGORIES)

        # Generate scores — harder posts have scores closer to the decision boundary
        if difficulty == "easy":
            is_misinfo = random.choice([True, False])
            fact_check = random.uniform(0.0, 0.3) if is_misinfo else random.uniform(0.7, 1.0)
            sensationalism = random.uniform(0.7, 1.0) if is_misinfo else random.uniform(0.0, 0.3)
            source_reliability = random.uniform(0.0, 0.3) if is_misinfo else random.uniform(0.7, 1.0)
        elif difficulty == "medium":
            is_misinfo = random.choice([True, False])
            fact_check = random.uniform(0.2, 0.5) if is_misinfo else random.uniform(0.5, 0.8)
            sensationalism = random.uniform(0.5, 0.8) if is_misinfo else random.uniform(0.2, 0.5)
            source_reliability = random.uniform(0.2, 0.5) if is_misinfo else random.uniform(0.5, 0.8)
        else:  # hard
            is_misinfo = random.choice([True, False])
            fact_check = random.uniform(0.3, 0.6) if is_misinfo else random.uniform(0.4, 0.7)
            sensationalism = random.uniform(0.4, 0.7) if is_misinfo else random.uniform(0.3, 0.6)
            source_reliability = random.uniform(0.3, 0.6) if is_misinfo else random.uniform(0.4, 0.7)

        if is_misinfo:
            if fact_check < 0.2:
                ground_truth = "misinformation"
            else:
                ground_truth = "misleading"
        else:
            if sensationalism > 0.5:
                ground_truth = "suspicious"
            else:
                ground_truth = "genuine"

        return {
            "post_id": str(uuid4())[:8],
            "category": category,
            "source_reliability": round(source_reliability, 3),
            "virality_score": round(random.uniform(0.0, 1.0), 3),
            "fact_check_score": round(fact_check, 3),
            "sensationalism_score": round(sensationalism, 3),
            "engagement_velocity": round(random.uniform(0.0, 1.0), 3),
            "difficulty": difficulty,
            "ground_truth": ground_truth,
        }

    def _make_observation(self, post: dict) -> MisinformationGymObservation:
        return MisinformationGymObservation(
            post_id=post["post_id"],
            category=post["category"],
            source_reliability=post["source_reliability"],
            virality_score=post["virality_score"],
            fact_check_score=post["fact_check_score"],
            sensationalism_score=post["sensationalism_score"],
            engagement_velocity=post["engagement_velocity"],
            difficulty=post["difficulty"],
            episode_step=self._state.step_count,
            max_steps=self._max_steps,
        )

    def reset(self) -> MisinformationGymObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._total_reward = 0.0
        self._false_positives = 0
        self._false_negatives = 0
        self._total_decisions = 0
        self._current_post = self._generate_post()
        return self._make_observation(self._current_post)

    def step(self, action: MisinformationGymAction) -> MisinformationGymObservation:  # type: ignore[override]
        self._state.step_count += 1
        self._total_decisions += 1

        correct_action = CORRECT_ACTIONS[self._current_post["ground_truth"]]
        chosen = action.action

        # Reward calculation
        if chosen == correct_action:
            reward = 1.0
        elif correct_action == "remove" and chosen == "pass":
            reward = -1.0  # worst mistake: letting misinfo through
            self._false_negatives += 1
        elif correct_action == "pass" and chosen == "remove":
            reward = -0.8  # censoring genuine content
            self._false_positives += 1
        elif correct_action in ("remove", "label") and chosen == "flag":
            reward = 0.3  # partial credit
        elif correct_action == "pass" and chosen in ("flag", "label"):
            reward = -0.3
            self._false_positives += 1
        else:
            reward = 0.0

        self._total_reward += reward

        done = self._state.step_count >= self._max_steps
        self._current_post = self._generate_post() if not done else None

        if done:
            # Return final observation with last post's data repeated
            return MisinformationGymObservation(
                post_id="DONE",
                category="entertainment",
                source_reliability=0.0,
                virality_score=0.0,
                fact_check_score=0.0,
                sensationalism_score=0.0,
                engagement_velocity=0.0,
                difficulty="easy",
                episode_step=self._state.step_count,
                max_steps=self._max_steps,
            )

        return self._make_observation(self._current_post)

    @property
    def state(self) -> State:
        return self._state
