"""Misinformation Gym Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import MisinformationGymAction, MisinformationGymObservation
except ImportError:
    from models import MisinformationGymAction, MisinformationGymObservation


class MisinformationGymEnv(
    EnvClient[MisinformationGymAction, MisinformationGymObservation, State]
):
    """
    Client for the Misinformation Gym Environment.

    Example:
        >>> with MisinformationGymEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.post_id)
        ...
        ...     result = client.step(MisinformationGymAction(action="flag"))
        ...     print(result.reward)
    """

    def _step_payload(self, action: MisinformationGymAction) -> Dict:
        return action.model_dump()

    def _parse_result(self, payload: Dict) -> StepResult[MisinformationGymObservation]:
        obs_data = payload.get("observation")
        observation = MisinformationGymObservation(**obs_data) if obs_data else None

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
