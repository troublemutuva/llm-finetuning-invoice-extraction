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


def test_mobile_app_served():
    r = client.get("/app/")
    assert r.status_code == 200 and "LedgerLM" in r.text
    assert client.get("/app/app.js").status_code == 200
    assert client.get("/app/manifest.webmanifest").status_code == 200


def test_cors_allows_cross_origin_calls():
    r = client.options("/extract", headers={
        "Origin": "https://troublemutuva.github.io",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") in ("*", "https://troublemutuva.github.io")


def test_backend_selection(monkeypatch):
    from app import backend as b

    monkeypatch.setenv("LEDGERLM_BACKEND", "transformers")
    assert b.get_backend().name == "transformers"
    monkeypatch.setenv("LEDGERLM_BACKEND", "llamacpp")
    assert b.get_backend().name == "llamacpp"
    monkeypatch.setenv("LEDGERLM_BACKEND", "fake")
    assert b.get_backend().name == "fake"
