# Mini Production ML System: Telco Customer Churn (Option A)

End-to-end churn system: leak-free preprocessing, cost-aware LightGBM, FastAPI service, batch CLI,
latency/throughput profiling and PSI/KS drift monitoring. Built for BITS WILP *ML Model Engineering* Graded Assignment 1.

## Setup (Python 3.12)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Dataset: `data/telco_churn.csv` (IBM Telco Customer Churn, 7,043 rows) is included.

## Reproduce everything
```bash
python -m src.train                         # fit on train, tune on validation, export artifacts/
python -m src.evaluate                      # one-time test evaluation, plots, metrics_test.json
python -m src.serving.robustness_check      # edge-case study -> artifacts/robustness.json
python -m src.drift_demo                    # control vs simulated drift -> artifacts/drift_demo.json
python -m src.serving.benchmark --spawn     # latency percentiles + batch throughput -> artifacts/benchmark.json
python -m pytest -q                         # 24 unit/integration tests
python report/build_report.py --repo-url https://github.com/darsini-k22/mini-production-ml-system   # rebuild the PDF report
```

## Online path (REST)
```bash
uvicorn src.serving.app:app --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
 "customerID":"C-1","tenure":5,"MonthlyCharges":80.5,"TotalCharges":400,"SeniorCitizen":0,"Partner":"No",
 "Dependents":"No","PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No",
 "OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes",
 "Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check"}'
```
Malformed payloads return HTTP 422. Interactive docs at `/docs`. Note: `gender` is intentionally not an accepted field.

## Batch path (CLI)
```bash
python -m src.serving.predict_batch --input new_customers.csv --output scores.csv --log-file logs/batch.log
```
Input needs a `customerID` column. Exit codes: 0 ok, 2 bad input, 3 scoring failure.

## Drift check on a new batch
```bash
python -m src.monitoring --input new_customers.csv
```

## Docker (optional)
```bash
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

## Layout
`src/` pipeline, training, evaluation, monitoring, inference core; `src/serving/` API, schemas, batch CLI, benchmark;
`artifacts/` serialized preprocessor/models/metadata/metrics; `tests/`; `report/` report builder.

## Design notes
- One cleaning function (`prepare_features`) is shared by training and serving to avoid train/serve skew.
- Preprocessing is fitted on train only; the test split is touched only by `src.evaluate`.
- Fallback ladder: model, then rule-based heuristic, then training prior. Set `CHURN_FORCE_FALLBACK=1` to simulate a failure.
