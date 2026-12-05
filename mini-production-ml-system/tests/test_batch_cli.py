import pandas as pd

from src.data_pipeline import load_raw
from src.serving.predict_batch import main


def test_batch_roundtrip(tmp_path):
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    load_raw().drop(columns=["Churn"]).head(200).to_csv(inp, index=False)
    assert main(["--input", str(inp), "--output", str(out), "--chunksize", "80"]) == 0
    res = pd.read_csv(out)
    assert len(res) == 200 and {"customerID", "churn_probability", "churn_flag", "scoring_mode"} <= set(res.columns)


def test_batch_missing_id_column(tmp_path):
    inp = tmp_path / "bad.csv"
    pd.DataFrame({"tenure": [1, 2]}).to_csv(inp, index=False)
    assert main(["--input", str(inp), "--output", str(tmp_path / "o.csv")]) == 2


def test_batch_missing_file(tmp_path):
    assert main(["--input", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o.csv")]) == 2
