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

from .generator import PostGenerator
from .grader import Grader

DIFFICULTIES = ["easy", "medium", "hard"]


class MisinformationGymEnvironment(Environment):
    """
    Social media moderation environment.

    Each episode presents a sequence of posts. The agent must choose a
    moderation action (pass / flag / label / remove) for each post.
    Rewards are based on how well the action matches the ground truth.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, seed: int | None = None):
        super().__init__()
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        self._seed_rng = random.Random(seed)
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._max_steps = 20
        self._total_reward = 0.0
        self._false_positives = 0
        self._false_negatives = 0
        self._total_decisions = 0
        self._current_post: dict | None = None
        self._generator = PostGenerator(seed=self._seed_rng.randint(0, 2**32 - 1))
        self._grader = Grader()

    def _next_difficulty(self) -> str:
        step = self._state.step_count
        if step < 7:
            return "easy"
        elif step < 14:
            return "medium"
        else:
            return "hard"

    def _make_observation(
        self, post: dict, reward: float = 0.0, done: bool = False
    ) -> MisinformationGymObservation:
        return MisinformationGymObservation(
            post_id=post["post_id"],
            headline=post["headline"],
            category=post["category"],
            source_reliability=post["source_reliability"],
            virality_score=post["virality_score"],
            fact_check_score=post["fact_check_score"],
            sensationalism_score=post["sensationalism_score"],
            engagement_velocity=post["engagement_velocity"],
            difficulty=post["difficulty"],
            episode_step=self._state.step_count,
            max_steps=self._max_steps,
            reward=reward,
            done=done,
        )

    def reset(self, seed: int | None = None) -> MisinformationGymObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._total_reward = 0.0
        self._false_positives = 0
        self._false_negatives = 0
        self._total_decisions = 0
        post_seed = seed if seed is not None else self._seed_rng.randint(0, 2**32 - 1)
        self._generator = PostGenerator(seed=post_seed)
        difficulty = self._next_difficulty()
        self._current_post = self._generator.generate(difficulty)
        self._current_post["difficulty"] = difficulty
        return self._make_observation(self._current_post)

    def step(self, action: MisinformationGymAction) -> MisinformationGymObservation:  # type: ignore[override]
        self._state.step_count += 1
        self._total_decisions += 1

        ground_truth = self._current_post["ground_truth"]
        chosen = action.action

        info = self._grader.info(ground_truth, chosen)
        reward = info["reward"]

        if info["false_positive"]:
            self._false_positives += 1
        if info["false_negative"]:
            self._false_negatives += 1

        self._total_reward += reward

        done = self._state.step_count >= self._max_steps

        if done:
            self._current_post = None
            return MisinformationGymObservation(
                post_id="DONE",
                headline="Episode complete",
                category="entertainment",
                source_reliability=0.0,
                virality_score=0.0,
                fact_check_score=0.0,
                sensationalism_score=0.0,
                engagement_velocity=0.0,
                difficulty="easy",
                episode_step=self._state.step_count,
                max_steps=self._max_steps,
                reward=reward,
                done=True,
            )

        difficulty = self._next_difficulty()
        self._current_post = self._generator.generate(difficulty)
        self._current_post["difficulty"] = difficulty
        return self._make_observation(self._current_post, reward=reward, done=False)

    @property
    def state(self) -> State:
        return self._state
