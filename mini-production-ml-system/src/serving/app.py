"""FastAPI service: GET /health, POST /predict, POST /predict/batch.

Run:  uvicorn src.serving.app:app --port 8000
"""
import json
import logging
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.inference import Predictor
from src.serving.schemas import BatchRequest, BatchResponse, CustomerFeatures, Health, Prediction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor()  # artifacts loaded once at start-up, not per request
        log.info("model loaded: %s", app.state.predictor.version)
    except Exception as e:  # noqa: BLE001
        app.state.predictor = None
        log.error("artifact load failed: %s", e)
    yield


app = FastAPI(title="Churn Scoring Service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    resp.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    log.info(json.dumps({"path": request.url.path, "status": resp.status_code, "latency_ms": round(ms, 2)}))
    return resp


def _predictor(request: Request) -> Predictor:
    p = request.app.state.predictor
    if p is None:
        raise HTTPException(status_code=503, detail="model artifacts unavailable")
    return p


@app.get("/health", response_model=Health)
def health(request: Request):
    p = request.app.state.predictor
    return Health(status="ok" if p else "degraded", model_loaded=p is not None, model_version=p.version if p else None)


@app.post("/predict", response_model=Prediction)
def predict(payload: CustomerFeatures, request: Request):
    p = _predictor(request)
    r = p.score(pd.DataFrame([payload.model_dump()])).iloc[0]
    return Prediction(customerID=r["customerID"], churn_probability=r["churn_probability"], churn_flag=int(r["churn_flag"]),
                      threshold=r["threshold"], scoring_mode=r["scoring_mode"], model_version=p.version, warnings=r["warnings"])


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest, request: Request):
    p = _predictor(request)
    res = p.score(pd.DataFrame([c.model_dump() for c in payload.customers]))
    return BatchResponse(predictions=[Prediction(customerID=r.customerID, churn_probability=r.churn_probability,
                                                 churn_flag=int(r.churn_flag), threshold=r.threshold,
                                                 scoring_mode=r.scoring_mode, model_version=p.version,
                                                 warnings=r.warnings) for r in res.itertuples()])
