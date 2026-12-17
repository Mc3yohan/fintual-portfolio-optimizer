[English](README.md) | [Español](README.es.md)

# Portfolio Optimization API

[![CI](https://github.com/Mc3yohan/fintual-portfolio-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Mc3yohan/fintual-portfolio-optimizer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

REST API built with **Python (FastAPI, NumPy, SciPy)** that estimates constrained optimal portfolios from historical daily asset returns.

- **Live public deployment:** `https://fintual-portfolio-optimizer-hp48.onrender.com` (Render free tier — allow ~15s cold start if idle)
- **Primary endpoint:** `POST /optimize-portfolio` (`multipart/form-data`)
- **Interactive UI:** `GET /` (upload any returns CSV or load the bundled 12-ETF dataset, sweep `risk_level` and `max_weight`, and inspect the constrained efficient frontier)
- **OpenAPI Docs:** `GET /docs`
- **Health check:** `GET /healthz`

---

## Optimization Method & Rationale

### Model: Constrained Markowitz Mean-Variance with Ledoit-Wolf Shrinkage

Given a daily return matrix $R \in \mathbb{R}^{T \times N}$:

1. **Covariance estimation — Ledoit-Wolf (2004) analytical linear shrinkage:**
   Raw sample covariance matrices over finite windows ($T \approx 250\text{–}500$ trading days) amplify estimation noise and produce unstable weights. We compute the closed-form optimal shrinkage intensity $\delta \in [0, 1]$ toward the scaled identity target $m I_N$:
   $$\Sigma_{\text{LW}} = (1 - \delta)\hat{\Sigma} + \delta m I_N$$
   Vectorized via the exact identity $\sum_t \|x_t x_t^\top - S\|_F^2 = \sum_t \|x_t\|_2^4 - T\|S\|_F^2$ with scale-invariant normalization, $\delta$ is computed on the MLE sample covariance $S = \frac{1}{T}X^\top X$ and applied to the Bessel-corrected ($\frac{T}{T-1}$) unbiased covariance so variance matches standard `ddof=1` volatility as $\delta \to 0$. This guarantees a symmetric, strictly positive-definite covariance matrix with zero hand-tuned hyperparameters.

2. **Risk metric — Annualized volatility ($\sigma_{\text{ann}}$):**
   $$\sigma_{\text{ann}}(w) = \sqrt{252 \cdot w^\top \Sigma_{\text{LW}} w}$$
   Annualized volatility maps directly to investor risk profiles (e.g., `risk_level=0.10` caps portfolio volatility at 10%/year) and enters the solver as a smooth convex quadratic constraint $w^\top (252\Sigma_{\text{LW}}) w \le \text{risk\_level}^2$ with an exact analytical Jacobian.

3. **Optimality criterion & multi-start feasibility check:**
   By default (`objective=max_return`), the solver maximizes annualized expected return subject to the volatility budget and concentration cap, with a tiny variance tie-breaker ($\varepsilon = 10^{-5}$) to stay strictly Pareto-efficient on the efficient frontier:
   $$\max_{w \in \mathbb{R}^N} \; \mu_{\text{ann}}^\top w - \varepsilon (w^\top \Sigma_{\text{ann}} w)$$
   subject to $\sum_{i=1}^N w_i = 1$, $0 \le w_i \le \text{max\_weight}$, and $w^\top \Sigma_{\text{ann}} w \le \text{risk\_level}^2$.

   Before solving, the service computes the exact **Minimum-Variance Portfolio (MVP)** under the same weight caps. If `risk_level` lies below the mathematically achievable minimum volatility (or $N \cdot \text{max\_weight} < 1$), the API fails closed with `HTTP 422` and returns the exact lower bound (`min_achievable_volatility` or `min_feasible_max_weight`). Optional `objective=max_sharpe` and `objective=min_variance` modes are also supported.

4. **Invariant-preserving rounding:**
   Final weights are rounded to 6 decimal places via Hamilton largest-remainder scaling with post-rounding marginal-risk repair, guaranteeing $\sum_i w_i = 1.0$, $0 \le w_i \le \text{max\_weight}$, and $\sigma_{\text{ann}}(w) \le \text{risk\_level}$ simultaneously.

> **Scope note:** This implementation solves single-period static allocation using historical sample means and Ledoit-Wolf shrunk covariances. It does not model forward-looking alpha views (Black-Litterman), transaction costs, tax lots, or turnover penalties—those belong in a multi-period rebalancing layer in production.

---

## Quick Start

### Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Run with Docker

```bash
docker build -t portfolio-optimizer .
docker run --rm -p 8000:8000 portfolio-optimizer
```

### Run tests

```bash
pip install pytest httpx
pytest -v
```

---

## API Usage & Verified Output

### Request (exact contract)

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

### Verified Response (`sample_returns.csv`, 12 ETFs, 501 clean trading days)

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.1,
    "FTEC US Equity": 0.15,
    "KOMP US Equity": 0.0,
    "QQQM US Equity": 0.15,
    "SOXX US Equity": 0.15,
    "FLCH US Equity": 0.0,
    "VUG US Equity": 0.15,
    "IAUM US Equity": 0.15,
    "FLIN US Equity": 0.0,
    "XLY US Equity": 0.15,
    "BIL US Equity": 0.0,
    "CEMB US Equity": 0.0
  }
}
```

With a tighter risk cap (`risk_level=0.10`, `max_weight=0.15`), the optimizer shifts 30% into fixed income (`BIL` 15% + `CEMB` 15%), holds 15% in gold (`IAUM`), and allocates the remaining 55% across `VUG`, `FLIN`, `QQQM`, and `SPY` to hit `10.00%` annualized volatility with `+15.69%` annualized return (Sharpe `1.57`, Ledoit-Wolf $\delta = 0.0369$).

Pass `?include_metrics=true` to receive `metrics` (expected annual return, annualized volatility, Sharpe ratio, empirical daily 95% CVaR, effective positions, shrinkage intensity $\delta$, and minimum achievable volatility) alongside `optimal_portfolio`.

---

## Production Architecture Overview

For serving this optimizer reliably to external clients and internal rebalancing jobs:

- **Edge & Security:** Cloud Load Balancer + WAF (Cloudflare or Cloud Armor) enforcing TLS, request size caps (`<= 10 MB`), per-API-key rate limits, and OAuth2/JWT auth.
- **Stateless Compute Tier:** Containerized FastAPI workers (Python 3.12, non-root) behind Kubernetes (GKE/EKS) or Cloud Run with HPA driven by CPU and p95 latency. Optimization runs off the event loop (`asyncio.to_thread` for small universes <100 assets; Celery/Arq + Redis worker queue for large universes or batch Monte Carlo runs).
- **Caching & Auditability:** Content-addressed Redis cache keyed by `SHA-256(csv_bytes) + risk_level + max_weight + objective + model_version`, plus immutable PostgreSQL audit logs of inputs, solver parameters, and resulting weights for financial compliance.
- **CI/CD & Observability:** GitHub Actions running `pytest`, mathematical invariant checks, and Docker vulnerability scanning on every PR, deploying via canary rollouts with OpenTelemetry traces, Prometheus metrics (solver duration, 422 infeasibility rates, p95 latency), and structured JSON logs.
