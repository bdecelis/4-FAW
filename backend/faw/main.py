"""ASGI entry point: `uvicorn faw.main:app`."""

from .api import create_app

app = create_app()
