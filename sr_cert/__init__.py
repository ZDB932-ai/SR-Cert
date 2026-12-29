"""SR-Cert: equation search and verification over fitted candidates."""

from .data import Task, split
from .loop import solve

__all__ = ["Task", "solve", "split"]
