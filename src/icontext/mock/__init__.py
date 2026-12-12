"""An in-memory server that speaks the whole contract, with no models and no database.

    uv run uvicorn icontext.mock.app:app --port 8000
"""

from .app import app

__all__ = ["app"]
