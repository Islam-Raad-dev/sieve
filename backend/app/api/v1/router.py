from fastapi import APIRouter

from app.api.v1 import chat, health, sessions, workflow

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(sessions.router)
api_router.include_router(workflow.router)
api_router.include_router(chat.router)
