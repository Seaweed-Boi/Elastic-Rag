import importlib
import sys
from pathlib import Path

import pytest
from prometheus_client import REGISTRY

ROOT = Path(__file__).parent.parent


@pytest.fixture
def load(monkeypatch):
    """Import a module from one service. Services reuse names such as `app` and `health`."""

    def _load(folder: str, module: str):
        modules = (
            "app", "health", "access", "worker", "llm_client", "documents", "ingest",
            "retrieval_benchmark",
        )
        for name in modules:
            monkeypatch.delitem(sys.modules, name, raising=False)
        # Every service defines its metrics at import time
        for collector in list(REGISTRY._collector_to_names):
            REGISTRY.unregister(collector)
        monkeypatch.syspath_prepend(str(ROOT / folder))
        return importlib.import_module(module)

    return _load
