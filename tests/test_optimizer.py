"""Unit, invariant, security, edge-case, and concurrency tests for Portfolio Optimization API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.optimizer import (
    OptimizationError,
    build_efficient_frontier,
    ledoit_wolf_covariance,
    optimize_portfolio,
)
from app.parser import CSVValidationError, parse_returns_csv

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "sample_returns.csv"


def test_parse_real_fintual_sample_csv() -> None:
    ds = parse_returns_csv(SAMPLE_CSV.read_bytes())
    assert len(ds.tickers) == 12
    assert ds.tickers[0] == "SPY US Equity"
    assert ds.tickers[-1] == "CEMB US Equity"
    assert ds.date_column_detected is True
    assert ds.dropped_empty_rows == 1
    assert ds.dropped_partial_rows == 0
    assert ds.returns.shape == (501, 12)
    assert np.all(np.isfinite(ds.returns))


def test_parse_csv_bom_semicolon_and_no_date_column() -> None:
    raw = "\ufeffAAA;BBB;CCC\r\n0.01;-0.02;0.005\r\n0.005;0.01;-0.002\r\n-0.003;0.004;0.001\r\n".encode("utf-8")
    ds = parse_returns_csv(raw)
    assert ds.date_column_detected is False
    assert ds.tickers == ["AAA", "BBB", "CCC"]
    assert ds.returns.shape == (3, 3)


def test_parse_csv_preserves_time_ticker_and_rejects_corrupted_first_asset_column() -> None:
    # Legitimate ticker named "TIME" with numeric returns must NOT be dropped as a date column
    ds_time = parse_returns_csv(b"TIME,MSFT\n0.01,0.02\n0.02,0.01\n-0.01,0.03\n")
    assert ds_time.date_column_detected is False
    assert ds_time.tickers == ["TIME", "MSFT"]

    # Non-date junk in first asset column must raise 422 rather than silently dropping AAPL
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b"AAPL,MSFT\nnot_a_num,0.01\nbad_val,0.02\nfoo,0.03\n")


def test_parse_csv_rejects_malformed_nul_huge_and_overflow_inputs() -> None:
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b"")
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b"A,B\n0.01\x00,0.02\n0.01,0.02\n")
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b"A,B\n" + b"x" * 200_000 + b",0.01\n0.01,0.02\n")
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b",A,A\n2024-01-01,0.01,0.02\n2024-01-02,0.01,0.02\n")
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b",A,B\n2024-01-01,0.01,bad\n2024-01-02,0.01,0.02\n")
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b"A,B\n1e80,0.01\n0.01,0.02\n0.02,0.03\n")
    with pytest.raises(CSVValidationError):
        parse_returns_csv(b",A,B\n2024-01-01,0.01,0.02\n")


def test_ledoit_wolf_matches_exact_formula_and_is_scale_invariant() -> None:
    rng = np.random.default_rng(7)
    factor = rng.normal(0.0, 1e-4, size=(250, 1))
    low_vol = factor @ np.ones((1, 8)) + rng.normal(0.0, 2e-5, size=(250, 8))

    cov_low, delta_low = ledoit_wolf_covariance(low_vol)
    cov_scaled, delta_scaled = ledoit_wolf_covariance(low_vol * 1000.0)

    # Scale-invariance: low-vol money-market returns must NOT collapse to delta=1.0
    assert delta_low < 0.1
    assert abs(delta_low - delta_scaled) < 1e-5
    assert np.allclose(cov_low, cov_low.T, atol=1e-16)
    assert float(np.min(np.linalg.eigvalsh(cov_low))) > 0.0

    # Verify algebraic identity against explicit sum_t ||x_t x_t^T - S||_F^2 on sample_returns.csv
    ds = parse_returns_csv(SAMPLE_CSV.read_bytes())
    x = ds.returns - ds.returns.mean(axis=0, keepdims=True)
    t_len, n_assets = x.shape
    s_mle = (x.T @ x) / t_len
    m = np.trace(s_mle) / n_assets
    d2 = np.sum((s_mle - m * np.eye(n_assets)) ** 2) / n_assets
    b2_brute = sum(np.sum((np.outer(x[i], x[i]) - s_mle) ** 2) for i in range(t_len)) / (
        n_assets * t_len * t_len
    )
    expected_delta = min(b2_brute, d2) / d2
    _, computed_delta = ledoit_wolf_covariance(ds.returns)
    assert abs(computed_delta - expected_delta) < 1e-5


def test_optimize_real_sample_exact_headline_and_monotonicity() -> None:
    ds = parse_returns_csv(SAMPLE_CSV.read_bytes())
    max_w = 0.15
    prev_ret = -1e9
    for risk in (0.10, 0.12, 0.15, 1.0):
        res = optimize_portfolio(ds.tickers, ds.returns, risk_level=risk, max_weight=max_w)
        weights = list(res.optimal_portfolio.values())
        assert abs(sum(weights) - 1.0) <= 1e-6
        assert all(0.0 <= w <= max_w for w in weights)
        assert res.metrics.annualized_volatility <= risk + 1e-6
        assert res.metrics.expected_annual_return >= prev_ret - 1e-5
        prev_ret = res.metrics.expected_annual_return

    # Hamilton rounding must preserve exact corner solution on risk_level=1.0, max_weight=0.15
    res_loose = optimize_portfolio(ds.tickers, ds.returns, risk_level=1.0, max_weight=0.15)
    assert res_loose.optimal_portfolio["SPY US Equity"] == 0.1
    assert res_loose.optimal_portfolio["FTEC US Equity"] == 0.15

    # With max_weight=0.40, BIL + CEMB can reach 80%, making 0.06 volatility feasible
    res_low = optimize_portfolio(ds.tickers, ds.returns, risk_level=0.06, max_weight=0.40)
    assert res_low.metrics.annualized_volatility <= 0.06


def test_optimize_edge_cases_single_asset_constant_negative_returns_and_huge_risk() -> None:
    # 1-asset CSV
    r1 = np.array([[0.01], [-0.005], [0.002], [0.004]], dtype=np.float64)
    res1 = optimize_portfolio(["ONLY"], r1, risk_level=1.0, max_weight=1.0)
    assert res1.optimal_portfolio == {"ONLY": 1.0}

    # Constant returns (zero variance) — must not emit -0.0 or NaN
    rc = np.zeros((10, 2), dtype=np.float64)
    resc = optimize_portfolio(["A", "B"], rc, risk_level=0.1, max_weight=1.0)
    assert abs(sum(resc.optimal_portfolio.values()) - 1.0) <= 1e-6
    assert str(resc.metrics.expected_annual_return) != "-0.0"

    # All-negative returns under max_sharpe must NOT select dominated high-vol loser
    rng = np.random.default_rng(123)
    safe_neg = rng.normal(-0.0002, 0.003, size=300)
    risky_neg = rng.normal(-0.0015, 0.025, size=300)
    mat_neg = np.column_stack([safe_neg, risky_neg])
    res_neg = optimize_portfolio(
        ["SafeLessNeg", "RiskyMoreNeg"], mat_neg, risk_level=1.0, max_weight=1.0, objective="max_sharpe"
    )
    assert res_neg.optimal_portfolio["SafeLessNeg"] > 0.99

    # Huge finite risk_level (1e200) must NOT overflow max_var and fall back to MVP
    ds = parse_returns_csv(SAMPLE_CSV.read_bytes())
    res_huge = optimize_portfolio(
        ds.tickers, ds.returns, risk_level=1e200, max_weight=0.25, objective="max_sharpe"
    )
    res_norm = optimize_portfolio(
        ds.tickers, ds.returns, risk_level=10.0, max_weight=0.25, objective="max_sharpe"
    )
    assert res_huge.optimal_portfolio == res_norm.optimal_portfolio


def test_optimize_large_universe_strict_rounding_and_risk_invariants() -> None:
    rng = np.random.default_rng(99)
    n_assets = 80
    vols = np.linspace(0.001, 0.025, n_assets)
    returns = rng.normal(0.0003, 1.0, size=(180, n_assets)) * vols
    tickers = [f"ETF_{i:03d}" for i in range(n_assets)]
    mw = 0.05

    res_mv = optimize_portfolio(tickers, returns, risk_level=1.0, max_weight=mw, objective="min_variance")
    target_risk = res_mv.metrics.annualized_volatility + 0.005
    res = optimize_portfolio(tickers, returns, risk_level=target_risk, max_weight=mw)
    weights = list(res.optimal_portfolio.values())
    assert abs(sum(weights) - 1.0) <= 1e-6
    assert all(0.0 <= w <= mw for w in weights)
    assert res.metrics.annualized_volatility <= target_risk + 1e-6

    # Sub-micro precision infeasible max_weight (7 * floor(1/7 * 1e6) < 1e6) rejected cleanly
    with pytest.raises(OptimizationError):
        optimize_portfolio(tickers[:7], returns[:, :7], risk_level=1.0, max_weight=1.0 / 7.0)


def test_optimize_objectives_and_infeasible_errors() -> None:
    ds = parse_returns_csv(SAMPLE_CSV.read_bytes())
    res_mv = optimize_portfolio(ds.tickers, ds.returns, risk_level=1.0, max_weight=0.25, objective="min_variance")
    res_sh = optimize_portfolio(ds.tickers, ds.returns, risk_level=1.0, max_weight=0.25, objective="max_sharpe")
    assert res_mv.metrics.annualized_volatility <= res_sh.metrics.annualized_volatility + 1e-5
    assert res_sh.metrics.sharpe_ratio >= res_mv.metrics.sharpe_ratio - 1e-4

    with pytest.raises(OptimizationError) as exc_w:
        optimize_portfolio(ds.tickers, ds.returns, risk_level=1.0, max_weight=0.05)
    assert "min_feasible_max_weight" in exc_w.value.details

    with pytest.raises(OptimizationError) as exc_r:
        optimize_portfolio(ds.tickers, ds.returns, risk_level=0.001, max_weight=0.15)
    assert "min_achievable_volatility" in exc_r.value.details


def test_frontier_validation_and_reuse() -> None:
    ds = parse_returns_csv(SAMPLE_CSV.read_bytes())
    curve = build_efficient_frontier(ds.tickers, ds.returns, max_weight=0.15, points=8)
    assert len(curve) == 8
    assert curve[-1]["expected_return"] >= curve[0]["expected_return"] - 1e-5
    with pytest.raises(OptimizationError):
        build_efficient_frontier(ds.tickers, ds.returns, max_weight=-0.5)


def test_http_contract_security_headers_and_error_schemas() -> None:
    client = TestClient(app)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/favicon.ico").status_code == 200

    home = client.get("/")
    assert home.status_code == 200
    assert home.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" in home.headers
    # Ensure UI uses safe DOM node creation rather than unescaped ticker innerHTML
    assert "label.textContent = ticker" in home.text

    with SAMPLE_CSV.open("rb") as fh:
        resp = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", fh, "text/csv")},
            data={"risk_level": "1.0", "max_weight": "0.15"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"optimal_portfolio"}
    port = body["optimal_portfolio"]
    assert len(port) == 12
    assert port["SPY US Equity"] == 0.1
    assert port["FTEC US Equity"] == 0.15
    assert abs(sum(port.values()) - 1.0) <= 1e-6

    raw = SAMPLE_CSV.read_bytes()
    r_bad_front = client.post(
        "/api/frontier",
        files={"file": ("returns.csv", raw, "text/csv")},
        data={"max_weight": "0.05", "points": "8"},
    )
    assert r_bad_front.status_code == 422
    assert r_bad_front.json()["detail"]["error"] == "infeasible_optimization"

    r_nul = client.post(
        "/optimize-portfolio",
        files={"file": ("bad.csv", b"A,B\n0.01\x00,0.02\n0.01,0.02\n", "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.5"},
    )
    assert r_nul.status_code == 422
    assert r_nul.json()["detail"]["error"] == "invalid_csv"


def test_concurrent_http_requests_are_deterministic() -> None:
    raw = SAMPLE_CSV.read_bytes()

    async def _run() -> list[dict]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            tasks = [
                client.post(
                    "/optimize-portfolio",
                    files={"file": ("returns.csv", raw, "text/csv")},
                    data={"risk_level": "0.12", "max_weight": "0.15"},
                )
                for _ in range(8)
            ]
            responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)
            return [r.json()["optimal_portfolio"] for r in responses]

    results = asyncio.run(_run())
    for item in results[1:]:
        assert item == results[0]
