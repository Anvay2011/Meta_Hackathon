"""
FastAPI application for the Misinformation Gym Environment.

Usage:
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import MisinformationGymAction, MisinformationGymObservation
    from .misinformation_gym_environment import MisinformationGymEnvironment, TASK_REGISTRY
except ImportError:
    from models import MisinformationGymAction, MisinformationGymObservation
    from server.misinformation_gym_environment import MisinformationGymEnvironment, TASK_REGISTRY


TASK_GRADERS = {
    "easy": "misinformation_gym.server.grader:EasyGrader",
    "medium": "misinformation_gym.server.grader:MediumGrader",
    "hard": "misinformation_gym.server.grader:HardGrader",
    "mixed": "misinformation_gym.server.grader:MixedGrader",
}


# Create the app with web interface and README integration
app = create_app(
    MisinformationGymEnvironment,
    MisinformationGymAction,
    MisinformationGymObservation,
    env_name="misinformation_gym",
    max_concurrent_envs=1,  # increase this number to allow more concurrent WebSocket sessions
)


def get_tasks():
    """Return task specs with explicit grader bindings for validators."""
    return [
        {
            "id": tid,
            "task_id": tid,
            "grader": TASK_GRADERS[tid],
            "description": info["description"],
            "difficulty": info["difficulty"],
            "steps": info["steps"],
            "has_grader": True,
        }
        for tid, info in TASK_REGISTRY.items()
    ]


@app.get("/tasks", tags=["Tasks"], summary="List available tasks")
def list_tasks():
    """Return all task IDs with metadata.

    Each task can be selected via ``POST /reset {"task_id": "<id>"}``.
    """
    return {
        "tasks": get_tasks(),
        "total": len(TASK_REGISTRY),
    }


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        uv run --project . server --port 8001
        python -m misinformation_gym.server.app

    Args:
        host: Host address to bind to (default: "0.0.0.0")
        port: Port number to listen on (default: 8000)

    For production deployments, consider using uvicorn directly with
    multiple workers:
        uvicorn misinformation_gym.server.app:app --workers 4
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
