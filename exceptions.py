import logging
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from schemas import ErrorResponse  # или откуда вы импортируете модели

STATUS_CODE_MAP = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    500: "INTERNAL_SERVER_ERROR",
    503: "SERVICE_UNAVAILABLE",
}

logger = logging.getLogger("churn")

def _log_request_error(status_code: int, code: str) -> None:
    if status_code >= 500:
        logger.error("request failed status=%s code=%s", status_code, code)
    else:
        logger.warning("request failed status=%s code=%s", status_code, code)

async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        error_body = ErrorResponse(
            code=exc.detail.get("code", STATUS_CODE_MAP.get(exc.status_code, "HTTP_ERROR")),
            message=exc.detail.get("message", "Request failed"),
            details=exc.detail.get("details"),
        )
        _log_request_error(exc.status_code, error_body.code)
    else:
        error_body = ErrorResponse(
            code=STATUS_CODE_MAP.get(exc.status_code, "HTTP_ERROR"),
            message=str(exc.detail),
            details=None,
        )
        _log_request_error(exc.status_code, error_body.code)

    return JSONResponse(status_code=exc.status_code, content=error_body.model_dump())


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    formatted_errors = [
        {
            "field": ".".join(str(loc) for loc in err["loc"] if loc != "body"),
            "issue": err["msg"],
            "type": err["type"],
        }
        for err in exc.errors()
    ]
    logger.warning(
    "validation failed fields=%s",
    [item["field"] for item in formatted_errors],
)
    error_body = ErrorResponse(
        code="VALIDATION_ERROR",
        message="Invalid input data",
        details=formatted_errors,
    )
    return JSONResponse(status_code=422, content=error_body.model_dump())

class PredictionFailed(Exception):
    def __init__(self, message: str, details=None):
        self.message = message
        self.details = details

async def prediction_failed_handler(request: Request, exc: PredictionFailed) -> JSONResponse:
    body = ErrorResponse(
        code="PREDICTION_FAILED",
        message=exc.message,
        details=exc.details,
    )
    logger.warning("prediction failed")
    return JSONResponse(status_code=400, content=body.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(PredictionFailed, prediction_failed_handler)