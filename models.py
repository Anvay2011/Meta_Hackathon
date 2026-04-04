from typing import Literal

from openenv.core.env_server.types import Action, Observation


class MisinformationGymObservation(Observation):
    post_id: str
    headline: str
    category: Literal["health", "politics", "finance", "disaster", "entertainment"]
    source_reliability: float
    account_age_bucket: Literal["new", "established", "veteran"]
    virality_score: float
    fact_check_score: float
    sensationalism_score: float
    engagement_velocity: float
    difficulty: Literal["easy", "medium", "hard"]
    episode_step: int
    max_steps: int
    budget_remaining: float
    posts_remaining: int
    in_campaign: bool = False
    campaign_id: str | None = None
    campaign_step: int | None = None
    campaign_length: int | None = None
    campaign_exposure_proxy: float | None = None
    campaign_containment_score: float | None = None
    campaign_peak_exposure: float | None = None
    campaign_final_exposure: float | None = None
    campaign_time_to_containment: int | None = None
    campaign_missed_harm: float | None = None
    step_reward: float | None = None


class MisinformationGymAction(Action):
    action: Literal["pass", "flag", "label", "remove"]
