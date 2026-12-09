import os

os.environ["LEDGERLM_BACKEND"] = "fake"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_extract_returns_validated_json():
    r = client.post("/extract", json={"text": "BAZAR CENTRAL\nRECEIPT\n2 x Bread loaf 50.00\nTOTAL Rs 50.00"})
    assert r.status_code == 200
    body = r.json()
    assert body["data"]["total"] == 50.0 and body["attempts"] == 1


def test_extract_rejects_short_text():
    assert client.post("/extract", json={"text": "hi"}).status_code == 422


def test_metrics_endpoint():
    r = client.get("/metrics/")
    assert r.status_code == 200 and "ledgerlm_requests_total" in r.text


def test_ui_served_at_root():
    assert client.get("/").status_code == 200


def test_missing_model_returns_503(monkeypatch):
    import app.main as main
    from app.backend import ModelUnavailable

    class Broken:
        name, loaded, load_error = "broken", False, "not found"

        def generate(self, *a, **k):
            raise ModelUnavailable("model repo not found")

    monkeypatch.setattr(main, "backend", Broken())
    r = client.post("/extract", json={"text": "x" * 40})
    assert r.status_code == 503 and "not found" in r.json()["detail"]
