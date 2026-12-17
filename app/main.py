"""FastAPI REST service for constrained Mean-Variance portfolio optimization."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from app.optimizer import (
    ObjectiveName,
    OptimizationError,
    build_efficient_frontier,
    optimize_portfolio,
)
from app.parser import CSVValidationError, MAX_CSV_BYTES, parse_returns_csv

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
SAMPLE_CSV_PATH = APP_DIR.parent / "sample_returns.csv"

INDEX_HTML_CACHE = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
SAMPLE_CSV_CACHE = SAMPLE_CSV_PATH.read_text(encoding="utf-8") if SAMPLE_CSV_PATH.is_file() else ""

SOLVER_SEMAPHORE = asyncio.Semaphore(4)
SOLVER_TIMEOUT_SECONDS = 15.0

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#1D4ED8"/>'
    '<path d="M7 22 L13 15 L18 18 L25 9" fill="none" stroke="#FFFFFF" '
    'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

app = FastAPI(
    title="Portfolio Optimization API",
    description=(
        "Constrained Markowitz Mean-Variance portfolio optimization service "
        "with Ledoit-Wolf analytical covariance shrinkage."
    ),
    version="1.0.0",
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next) -> Response:
    response: Response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path == "/":
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:;",
        )
    return response


async def _read_bounded_upload(upload: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_CSV_BYTES:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": "file_too_large",
                    "message": f"CSV file exceeds maximum allowed size of {MAX_CSV_BYTES // (1024 * 1024)} MB.",
                },
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _run_solver_bounded(fn) -> Any:
    async with SOLVER_SEMAPHORE:
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn), timeout=SOLVER_TIMEOUT_SECONDS)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail={
                    "error": "solver_timeout",
                    "message": f"Optimization exceeded {SOLVER_TIMEOUT_SECONDS:.0f}s time limit.",
                },
            ) from exc


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> PlainTextResponse:
    return PlainTextResponse(content=FAVICON_SVG, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML_CACHE)


@app.get("/api/sample-csv")
async def get_sample_csv() -> PlainTextResponse:
    if not SAMPLE_CSV_CACHE:
        raise HTTPException(
            status_code=404,
            detail={"error": "not_found", "message": "Sample returns CSV not available."},
        )
    return PlainTextResponse(content=SAMPLE_CSV_CACHE, media_type="text/csv; charset=utf-8")


@app.post("/optimize-portfolio")
async def optimize_portfolio_endpoint(
    file: UploadFile = File(..., description="CSV with daily asset returns (ticker columns, optional date column)."),
    risk_level: float = Form(..., description="Maximum allowed annualized volatility (e.g. 0.15 or 1.0)."),
    max_weight: float = Form(..., description="Maximum weight per asset in (0, 1] (e.g. 0.15)."),
    objective: ObjectiveName = Form(
        default="max_return",
        description="Optimization objective: max_return (default), max_sharpe, or min_variance.",
    ),
    include_metrics: bool = Query(
        default=False,
        description="When true, includes risk/return summary metrics alongside optimal_portfolio.",
    ),
) -> JSONResponse:
    raw_bytes = await _read_bounded_upload(file)

    def _run() -> dict[str, Any]:
        dataset = parse_returns_csv(raw_bytes)
        result = optimize_portfolio(
            dataset.tickers,
            dataset.returns,
            risk_level=risk_level,
            max_weight=max_weight,
            objective=objective,
        )
        payload: dict[str, Any] = {"optimal_portfolio": result.optimal_portfolio}
        if include_metrics:
            payload["metrics"] = asdict(result.metrics)
            payload["dataset"] = {
                "assets": len(dataset.tickers),
                "observations_used": int(dataset.returns.shape[0]),
                "dropped_empty_rows": dataset.dropped_empty_rows,
                "dropped_partial_rows": dataset.dropped_partial_rows,
                "date_column_detected": dataset.date_column_detected,
            }
        return payload

    try:
        payload = await _run_solver_bounded(_run)
    except CSVValidationError as exc:
        raise HTTPException(
            status_code=422, detail={"error": "invalid_csv", "message": str(exc)}
        ) from exc
    except OptimizationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "infeasible_optimization", "message": str(exc), **exc.details},
        ) from exc

    return JSONResponse(content=payload)


@app.post("/api/frontier")
async def efficient_frontier_endpoint(
    file: UploadFile = File(...),
    max_weight: float = Form(...),
    points: int = Form(default=14, ge=3, le=25),
) -> JSONResponse:
    raw_bytes = await _read_bounded_upload(file)

    def _run() -> dict[str, Any]:
        dataset = parse_returns_csv(raw_bytes)
        curve = build_efficient_frontier(
            dataset.tickers, dataset.returns, max_weight=max_weight, points=points
        )
        return {"frontier": curve, "assets": len(dataset.tickers)}

    try:
        payload = await _run_solver_bounded(_run)
    except CSVValidationError as exc:
        raise HTTPException(
            status_code=422, detail={"error": "invalid_csv", "message": str(exc)}
        ) from exc
    except OptimizationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "infeasible_optimization", "message": str(exc), **exc.details},
        ) from exc

    return JSONResponse(content=payload)
