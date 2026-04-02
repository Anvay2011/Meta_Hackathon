from typing import Literal, Optional

from pydantic import BaseModel


class PostObservation(BaseModel):
    post_id: str
    category: Literal["health", "politics", "finance", "disaster", "entertainment"]
    source_reliability: float
    virality_score: float
    fact_check_score: float
    sensationalism_score: float
    engagement_velocity: float
    difficulty: Literal["easy", "medium", "hard"]
    episode_step: int
    max_steps: int


class ModerationAction(BaseModel):
    action: Literal["pass", "flag", "label", "remove"]


class EnvState(BaseModel):
    current_step: int
    max_steps: int
    total_reward: float
    done: bool
    false_positive_rate: float
    false_negative_rate: float


class StepResult(BaseModel):
    observation: Optional[PostObservation]
    reward: float
    done: bool
    info: dict
