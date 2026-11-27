"""ASGI application entry point. Business endpoints will be added later."""

from fastapi import FastAPI

app = FastAPI(
    title="Read Your Type API",
    description="Keyboard sound recognition demo backend scaffold.",
    version="0.1.0",
)
