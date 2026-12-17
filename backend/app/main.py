"""FastAPI entry point: `uvicorn app.main:app` from the backend/ folder."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1.router import api_router
from app.config.settings import Settings, get_settings
from app.config.thresholds import Thresholds, get_thresholds
from app.core.error_handlers import install_error_handlers
from app.core.logging import configure_logging, get_logger
from app.core.state import build_state
from app.data.cohort_manifest import recover_interrupted_cohorts


def create_app(settings: Settings | None = None, thresholds: Thresholds | None = None) -> FastAPI:
    settings = settings or get_settings()
    thresholds = thresholds or get_thresholds()
    configure_logging(settings.log_level)
    log = get_logger("main")
    state = build_state(settings, thresholds)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        interrupted = state.jobs.mark_interrupted()
        if interrupted:
            log.warning("Marked %d unfinished job(s) as INTERRUPTED", interrupted)
        recovered_cohorts = recover_interrupted_cohorts(state.store)
        if recovered_cohorts:
            log.warning("Marked %d unfinished cohort lock(s) as FAILED", recovered_cohorts)
        expired = state.store.cleanup_expired()
        if expired:
            log.info("Deleted %d expired session(s)", expired)
        yield

    app = FastAPI(
        title="Sieve API",
        version=__version__,
        description="Lead-conversion intelligence. All errors use "
        '{"error": {"code": "...", "message": "..."}}.',
        lifespan=lifespan,
    )
    app.state.sieve = state
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type"],
    )
    install_error_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
