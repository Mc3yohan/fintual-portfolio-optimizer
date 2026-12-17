[English](README.md) | [Español](README.es.md)

# API de Optimización de Portafolios

[![CI](https://github.com/Mc3yohan/fintual-portfolio-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Mc3yohan/fintual-portfolio-optimizer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Servicio REST desarrollado en **Python (FastAPI, NumPy, SciPy)** para estimar portafolios óptimos con restricciones de riesgo y concentración a partir de retornos diarios históricos.

- **Despliegue público en vivo:** `https://fintual-portfolio-optimizer-hp48.onrender.com` (Render plan gratuito — puede tardar ~15s en despertar tras inactividad)
- **Endpoint principal:** `POST /optimize-portfolio` (`multipart/form-data`)
- **Interfaz interactiva:** `GET /` (permite subir cualquier CSV o usar el universo de 12 ETFs incluido, ajustar `risk_level` y `max_weight`, y explorar la frontera eficiente)
- **Documentación OpenAPI:** `GET /docs`
- **Health check:** `GET /healthz`

---

## Método de Optimización y Justificación

### Modelo: Media-Varianza de Markowitz con Shrinkage Analítico de Ledoit-Wolf

Dada una matriz de retornos diarios $R \in \mathbb{R}^{T \times N}$:

1. **Estimación de covarianza — Shrinkage lineal de Ledoit-Wolf (2004):**
   La covarianza muestral cruda sobre ventanas finitas ($T \approx 250\text{–}500$ días hábiles) amplifica el error de estimación y genera pesos inestables. Calculamos la intensidad óptima cerrada $\delta \in [0, 1]$ hacia el objetivo identidad escalada $m I_N$:
   $$\Sigma_{\text{LW}} = (1 - \delta)\hat{\Sigma} + \delta m I_N$$
   Vectorizado mediante la identidad exacta $\sum_t \|x_t x_t^\top - S\|_F^2 = \sum_t \|x_t\|_2^4 - T\|S\|_F^2$ con normalización invariante a escala, $\delta$ se calcula sobre la covarianza MLE $S = \frac{1}{T}X^\top X$ y se aplica sobre la covarianza insesgada ($\frac{T}{T-1}$) para preservar la escala estándar `ddof=1` cuando $\delta \to 0$. Esto garantiza una matriz simétrica y estrictamente definida positiva sin hiperparámetros arbitrarios.

2. **Métrica de riesgo — Volatilidad anualizada ($\sigma_{\text{ann}}$):**
   $$\sigma_{\text{ann}}(w) = \sqrt{252 \cdot w^\top \Sigma_{\text{LW}} w}$$
   Es interpretable de forma directa frente a perfiles de riesgo (por ejemplo, `risk_level=0.10` limita la volatilidad del portafolio al 10% anual) y entra al optimizador como una restricción cuadrática convexa suave $w^\top (252\Sigma_{\text{LW}}) w \le \text{risk\_level}^2$ con jacobiano analítico exacto.

3. **Criterio de optimalidad y validación de factibilidad:**
   Por defecto (`objective=max_return`), se maximiza el retorno esperado anualizado sujeto al límite de volatilidad y peso máximo por activo, con un desempate mínimo por varianza ($\varepsilon = 10^{-5}$) para asegurar eficiencia estricta de Pareto sobre la frontera eficiente:
   $$\max_{w \in \mathbb{R}^N} \; \mu_{\text{ann}}^\top w - \varepsilon (w^\top \Sigma_{\text{ann}} w)$$
   sujeto a $\sum_{i=1}^N w_i = 1$, $0 \le w_i \le \text{max\_weight}$ y $w^\top \Sigma_{\text{ann}} w \le \text{risk\_level}^2$.

   Antes de optimizar, el servicio calcula el **Portafolio de Mínima Varianza (MVP)** exacto bajo el mismo `max_weight`. Si el `risk_level` solicitado es inferior a la volatilidad mínima matemáticamente alcanzable (o si $N \cdot \text{max\_weight} < 1$), responde con `HTTP 422` informando el límite exacto (`min_achievable_volatility` o `min_feasible_max_weight`). También admite opcionalmente `objective=max_sharpe` y `objective=min_variance`.

4. **Redondeo invariante:**
   Los pesos finales se redondean a 6 decimales mediante el método de restos mayores (Hamilton) con ajuste post-redondeo de riesgo marginal, garantizando simultáneamente $\sum_i w_i = 1.0$, $0 \le w_i \le \text{max\_weight}$ y $\sigma_{\text{ann}}(w) \le \text{risk\_level}$.

> **Nota de alcance:** El servicio resuelve asignación estática de un período sobre retornos históricos y covarianza con shrinkage de Ledoit-Wolf. No incluye vistas subjetivas de retorno (Black-Litterman), costos de transacción ni penalización por rotación (*turnover*), que corresponderían a una capa de rebalanceo multi-período en producción.

---

## Ejecución Rápida

### Local

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t portfolio-optimizer .
docker run --rm -p 8000:8000 portfolio-optimizer
```

### Pruebas automatizadas

```bash
pip install pytest httpx
pytest -v
```

---

## Ejemplo Real de Uso

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

### Respuesta verificada (`sample_returns.csv`, 12 ETFs, 501 días hábiles limpios)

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

Con un presupuesto de riesgo más conservador (`risk_level=0.10`, `max_weight=0.15`), el optimizador asigna 30% a renta fija (`BIL` 15% + `CEMB` 15%), 15% a oro (`IAUM`) y reparte el resto entre `VUG`, `FLIN`, `QQQM` y `SPY`, logrando exactamente `10.00%` de volatilidad anualizada y `+15.69%` de retorno esperado anual (Sharpe `1.57`, shrinkage $\delta = 0.0369$).

Agregando `?include_metrics=true` se devuelven métricas adicionales (retorno anual esperado, volatilidad anualizada, ratio de Sharpe, CVaR diario al 95%, número efectivo de posiciones, intensidad $\delta$ y volatilidad mínima alcanzable).

---

## Resumen de Arquitectura para Producción

- **Borde y Seguridad:** Balanceador + WAF (Cloudflare / Cloud Armor) con TLS, límite de carga (`<= 10 MB`), rate limiting por API key y autenticación JWT/OAuth2.
- **Cómputo sin Estado:** Contenedores FastAPI (Python 3.12, usuario no-root) en Kubernetes (GKE/EKS) o Cloud Run con autoescalado por CPU y latencia p95. Para universos pequeños (<100 activos) se resuelve síncronamente fuera del event loop (`asyncio.to_thread`); para lotes grandes o simulaciones se desacopla a colas asíncronas (Redis + Celery/Arq) con endpoint de estado/webhook.
- **Caché y Auditoría Financiera:** Caché determinista en Redis por `SHA-256(csv) + parámetros + versión_del_modelo` y bitácora inmutable en PostgreSQL con entradas, parámetros y pesos generados para trazabilidad regulatoria.
- **CI/CD y Observabilidad:** GitHub Actions con pruebas unitarias, invariantes matemáticas y escaneo de imagen Docker; despliegue progresivo (*canary*) con trazas OpenTelemetry, métricas Prometheus (latencia del solver, tasa de `422` por infactibilidad) y logs JSON estructurados.
