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
    from .misinformation_gym_environment import MisinformationGymEnvironment
except ModuleNotFoundError:
    from models import MisinformationGymAction, MisinformationGymObservation
    from server.misinformation_gym_environment import MisinformationGymEnvironment


# Create the app with web interface and README integration
app = create_app(
    MisinformationGymEnvironment,
    MisinformationGymAction,
    MisinformationGymObservation,
    env_name="misinformation_gym",
    max_concurrent_envs=1,  # increase this number to allow more concurrent WebSocket sessions
)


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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
