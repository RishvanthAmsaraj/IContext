"""The server: a FastAPI app that speaks the contract over /live."""

from .app import create_app

__all__ = ["create_app"]
