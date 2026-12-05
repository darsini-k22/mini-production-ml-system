"""Batch scoring CLI.

Usage: python -m src.serving.predict_batch --input new_customers.csv --output scores.csv
Exit codes: 0 ok, 2 bad input (missing file/ID column), 3 scoring failure.
"""
import argparse
import logging
import sys
import time

import pandas as pd

from src.config import ID_COL
from src.inference import Predictor

log = logging.getLogger("churn.batch")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score unseen customers for churn risk")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunksize", type=int, default=50000)
    ap.add_argument("--log-file", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler()] + ([logging.FileHandler(a.log_file)] if a.log_file else []))
    try:
        pred = Predictor()
        total, modes, first, t0 = 0, {}, True, time.perf_counter()
        for chunk in pd.read_csv(a.input, chunksize=a.chunksize):
            if ID_COL not in chunk.columns:
                log.error("input is missing required column %s", ID_COL)
                return 2
            out = pred.score(chunk)
            out["warnings"] = out["warnings"].map("; ".join)
            out.to_csv(a.output, mode="w" if first else "a", header=first, index=False)
            first = False
            total += len(out)
            for m, c in out["scoring_mode"].value_counts().items():
                modes[m] = modes.get(m, 0) + int(c)
        dt = time.perf_counter() - t0
        log.info("scored %d records in %.2fs (%.0f rec/s) modes=%s -> %s", total, dt, total / max(dt, 1e-9), modes, a.output)
        return 0
    except FileNotFoundError as e:
        log.error("input not found: %s", e)
        return 2
    except Exception as e:  # noqa: BLE001
        log.exception("batch scoring failed: %s", e)
        return 3


if __name__ == "__main__":
    sys.exit(main())
