"""Pytest configuration for hermes-tool-image-relay tests.

Puts the repo root (which is the plugin directory) on sys.path so tests can
``import relay`` and ``import store`` directly.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
