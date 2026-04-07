"""Compatibility wrapper for local package imports."""

from server.app import app, list_tasks, main

__all__ = ["app", "list_tasks", "main"]
