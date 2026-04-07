"""Compatibility wrapper for local package imports."""

from server.app import app, get_tasks, list_tasks, main

__all__ = ["app", "get_tasks", "list_tasks", "main"]
