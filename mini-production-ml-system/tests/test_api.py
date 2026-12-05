def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_ok(client, good):
    r = client.post("/predict", json=good)
    assert r.status_code == 200
    b = r.json()
    assert b["customerID"] == "T-1" and 0 <= b["churn_probability"] <= 1 and b["scoring_mode"] == "model"
    assert "X-Process-Time-ms" in r.headers


def test_predict_rejects_malformed(client, good):
    assert client.post("/predict", json={**good, "tenure": "many"}).status_code == 422
    assert client.post("/predict", json={**good, "MonthlyCharges": -1}).status_code == 422
    assert client.post("/predict", json={"tenure": 3}).status_code == 422
    assert client.post("/predict", content="not json", headers={"content-type": "application/json"}).status_code == 422


def test_predict_batch(client, good):
    r = client.post("/predict/batch", json={"customers": [good, {**good, "customerID": "T-2"}]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
