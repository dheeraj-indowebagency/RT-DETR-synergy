"""Shared test helpers for importing modules directly without triggering
the full src package chain (which requires older torchvision APIs)."""

import importlib.util
import sys
import os

_BASE = os.path.join(os.path.dirname(__file__), '..')


def load_module(name, filepath):
    """Import a single .py file as a module, skipping package __init__ files."""
    abs_path = os.path.normpath(os.path.join(_BASE, filepath))
    spec = importlib.util.spec_from_file_location(name, abs_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
