"""Empirical profiling: API latency percentiles (sequential + concurrent), fallback latency, batch throughput.

Usage: python -m src.serving.benchmark --spawn --n 500
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import matplotlib
import numpy as np
import pandas as pd

from src.config import ART, FIG, ROOT
from src.data_pipeline import load_raw, split_data
from src.inference import Predictor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PORT = 8765


def payloads(n):
    _, _, test = split_data(load_raw())
    rows = test.drop(columns=["Churn", "gender"]).sample(n, replace=True, random_state=0)
    out = []
    for r in rows.to_dict("records"):
        r["SeniorCitizen"] = int(r["SeniorCitizen"])
        r["TotalCharges"] = None if pd.isna(pd.to_numeric(r["TotalCharges"], errors="coerce")) else float(r["TotalCharges"])
        out.append(r)
    return out


def pct(lat):
    a = np.array(lat)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "max_ms": float(a.max())}


def spawn(fallback=False):
    env = {**os.environ, "CHURN_FORCE_FALLBACK": "1" if fallback else "0"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(PORT), "--log-level", "warning"],
                         cwd=ROOT, env=env)
    for _ in range(60):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code == 200:
                return p
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    p.terminate()
    raise RuntimeError("server did not start")


def run_api(url, n, workers=1, warmup=30):
    data = payloads(n + warmup)
    with httpx.Client(base_url=url, timeout=10) as c:
        for d in data[:warmup]:
            c.post("/predict", json=d)
    lat, err = [], 0

    def one(d, client):
        t = time.perf_counter()
        r = client.post("/predict", json=d)
        return (time.perf_counter() - t) * 1000, r.status_code

    t0 = time.perf_counter()
    if workers == 1:
        with httpx.Client(base_url=url, timeout=10) as c:
            res = [one(d, c) for d in data[warmup:]]
    else:
        def worker(chunk):
            with httpx.Client(base_url=url, timeout=10) as c:
                return [one(d, c) for d in chunk]
        chunks = np.array_split(np.arange(n), workers)
        with ThreadPoolExecutor(workers) as ex:
            res = [x for part in ex.map(lambda idx: worker([data[warmup + i] for i in idx]), chunks) for x in part]
    wall = time.perf_counter() - t0
    lat = [r[0] for r in res]
    err = sum(1 for r in res if r[1] != 200)
    return {**pct(lat), "requests": n, "workers": workers, "errors": err, "throughput_rps": n / wall}, lat


def run_batch(n_rows=100000):
    pred = Predictor()
    base = load_raw().drop(columns=["Churn"])
    big = pd.concat([base] * (n_rows // len(base) + 1), ignore_index=True).iloc[:n_rows]
    pred.score(base.head(500))  # warm-up
    t0 = time.perf_counter()
    pred.score(big)
    dt = time.perf_counter() - t0
    return {"rows": n_rows, "seconds": dt, "records_per_sec": n_rows / dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--spawn", action="store_true", help="start/stop a local uvicorn server automatically")
    ap.add_argument("--url", default=f"http://127.0.0.1:{PORT}")
    a = ap.parse_args()
    out = {}
    srv = spawn() if a.spawn else None
    try:
        out["api_sequential"], lat_seq = run_api(a.url, a.n, 1)
        out["api_concurrent_8"], _ = run_api(a.url, a.n, 8)
    finally:
        if srv:
            srv.terminate(); srv.wait()
    if a.spawn:
        srv = spawn(fallback=True)
        try:
            out["api_fallback_sequential"], _ = run_api(a.url, a.n, 1)
        finally:
            srv.terminate(); srv.wait()
    out["batch"] = run_batch()
    json.dump(out, open(ART / "benchmark.json", "w"), indent=2)
    plt.figure(figsize=(5.2, 3.2))
    plt.hist(lat_seq, bins=40, color="#2b6cb0")
    for k, c in [("p50_ms", "green"), ("p95_ms", "orange"), ("p99_ms", "red")]:
        plt.axvline(out["api_sequential"][k], color=c, ls="--", label=f"{k[:3]}={out['api_sequential'][k]:.1f} ms")
    plt.xlabel("Latency (ms)"); plt.ylabel("Requests"); plt.title("POST /predict latency (sequential)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / "latency_hist.png", dpi=170); plt.close()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
