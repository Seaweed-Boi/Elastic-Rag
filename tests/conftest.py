import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


@pytest.fixture
def load(monkeypatch):
    """Import a module from one service. Services reuse names such as `app` and `health`."""

    def _load(folder: str, module: str):
        for name in ("app", "health", "worker", "llm_client", "ingestion"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.syspath_prepend(str(ROOT / folder))
        return importlib.import_module(module)

    return _load
