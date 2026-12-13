"""Application errors.

Every error that reaches the client has the shape
`{"error": {"code": "<CODE>", "message": "<user-safe message>"}}`.
Raise an `AppError` subclass anywhere; `app.core.error_handlers` turns it into a response.
Messages must be safe to show to a user: no stack traces, paths, or dataset content.
This module must not import FastAPI, so services and tools stay framework-free.
"""

from __future__ import annotations


class AppError(Exception):
    status_code: int = 400
    code: str = "BAD_REQUEST"
    message: str = "The request could not be processed."

    def __init__(self, message: str | None = None, *, code: str | None = None) -> None:
        self.message = message or self.message
        if code:
            self.code = code
        super().__init__(self.message)


class ValidationFailed(AppError):
    status_code = 422
    code = "VALIDATION_ERROR"
    message = "The request is invalid."


class QualityBlocked(AppError):
    status_code = 422
    code = "QUALITY_BLOCKED"
    message = (
        "This dataset has blockers, so training cannot start. Open Data quality to see what to fix."
    )


class WarningsNotAcknowledged(AppError):
    status_code = 422
    code = "WARNINGS_NOT_ACKNOWLEDGED"
    message = "Open Data quality and accept the warnings before training."


class InvalidSessionId(AppError):
    status_code = 400
    code = "INVALID_SESSION_ID"
    message = "The session ID is not valid."


class SessionNotFound(AppError):
    status_code = 404
    code = "SESSION_NOT_FOUND"
    message = "This session does not exist or was deleted. Please upload your file again."


class SessionExpired(AppError):
    status_code = 410
    code = "SESSION_EXPIRED"
    message = "This session has expired. Please upload your file again."


class SessionCorrupted(AppError):
    status_code = 409
    code = "SESSION_CORRUPTED"
    message = (
        "This session's saved data is damaged and cannot be used. Please upload your file again."
    )


class InvalidJobId(AppError):
    status_code = 400
    code = "INVALID_JOB_ID"
    message = "The job ID is not valid."


class JobNotFound(AppError):
    status_code = 404
    code = "JOB_NOT_FOUND"
    message = "This job does not exist."


class HeavyJobInProgress(AppError):
    status_code = 409
    code = "HEAVY_JOB_IN_PROGRESS"
    message = "A heavy job is already running. Wait for it to finish before starting another."


class UploadError(AppError):
    status_code = 400
    code = "INVALID_UPLOAD"
    message = "The uploaded file could not be used."


class FileTooLarge(UploadError):
    status_code = 413
    code = "FILE_TOO_LARGE"


class UnsupportedFileType(UploadError):
    status_code = 415
    code = "UNSUPPORTED_FILE_TYPE"
    message = "Only CSV files (.csv) are supported."


class ToolNotFound(AppError):
    status_code = 400
    code = "TOOL_NOT_ALLOWED"
    message = "This tool is not available."


class ToolInputInvalid(AppError):
    status_code = 422
    code = "TOOL_INPUT_INVALID"
    message = "The tool call was rejected because its input is invalid."


class NotImplementedFeature(AppError):
    status_code = 501
    code = "NOT_IMPLEMENTED"
    message = "This feature is not implemented yet."

    def __init__(self, task_id: str | None = None) -> None:
        suffix = f" ({task_id})" if task_id else ""
        super().__init__(f"This feature is not implemented yet{suffix}.")


def error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}
