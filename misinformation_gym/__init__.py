"""Compatibility package for local imports.

This repo keeps its implementation modules at the repository root. When running
scripts directly from the root, Python resolves `misinformation_gym` to this
directory first, so re-export the public API from the root modules here.
"""

from client import MisinformationGymEnv
from models import MisinformationGymAction, MisinformationGymObservation

__all__ = [
    "MisinformationGymAction",
    "MisinformationGymObservation",
    "MisinformationGymEnv",
]
