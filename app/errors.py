"""OpenAI-style error envelope: {"error": {message, type, param, code}}."""

from __future__ import annotations

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


def error_response(
    status_code: int,
    message: str,
    error_type: str,
    param: str | None = None,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    location = [str(part) for part in first.get("loc", []) if part != "body"]
    param = ".".join(location) or None
    message = first.get("msg", "Invalid request.")
    return error_response(
        400,
        message=f"Invalid request: {message}",
        error_type="invalid_request_error",
        param=param,
        code="invalid_request",
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    error_type = "invalid_request_error" if exc.status_code < 500 else "api_error"
    return error_response(
        exc.status_code,
        message=str(exc.detail),
        error_type=error_type,
        code=None,
        headers=getattr(exc, "headers", None),
    )
