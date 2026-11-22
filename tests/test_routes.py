from __future__ import annotations


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_landing_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "SNAKE" in response.text
    assert "/inference" in response.text
    assert "/comparison" in response.text
    assert "training" not in response.text.lower()


def test_inference_page_empty(client):
    response = client.get("/inference")
    assert response.status_code == 200
    assert "No neural networks have been trained yet." in response.text


def test_comparison_page_empty(client):
    response = client.get("/comparison")
    assert response.status_code == 200
    assert "No networks yet." in response.text


def test_networks_api_empty(client):
    response = client.get("/api/networks")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"networks": [], "count": 0}


def test_networks_api_lists_and_serves_model(client, write_network):
    write_network("alpha")
    listing = client.get("/api/networks")
    assert listing.status_code == 200
    body = listing.json()
    assert body["count"] == 1
    assert body["networks"][0]["id"] == "alpha"
    assert body["networks"][0]["model_url"] == "/api/networks/alpha/model"

    detail = client.get("/api/networks/alpha")
    assert detail.status_code == 200
    assert detail.json()["name"] == "Alpha"
    assert detail.json()["max_score"] == 100

    model = client.get("/api/networks/alpha/model")
    assert model.status_code == 200
    assert model.content == b"onnx-bytes"
    assert model.headers["content-type"] == "application/octet-stream"
    tag = model.headers["etag"]
    assert tag

    again = client.get("/api/networks/alpha/model", headers={"If-None-Match": tag})
    assert again.status_code == 304


def test_networks_api_rescans_each_call(client, write_network):
    write_network("alpha")
    assert client.get("/api/networks").json()["count"] == 1
    write_network("beta")
    assert client.get("/api/networks").json()["count"] == 2


def test_comparison_and_info_pages(client, write_network):
    write_network("alpha")
    comparison = client.get("/comparison")
    assert comparison.status_code == 200
    assert "Alpha" in comparison.text
    assert "96%" in comparison.text

    info = client.get("/info/alpha")
    assert info.status_code == 200
    assert "Architecture" in info.text
    assert "Training" in info.text
    assert "class ScoringMLP" in info.text


def test_invalid_network_id_is_not_served(client, write_network):
    write_network("alpha")
    assert client.get("/api/networks/Alpha").status_code == 404
    assert client.get("/api/networks/..%2Falpha/model").status_code == 404
    assert client.get("/info/does-not-exist").status_code == 404


def test_missing_page_uses_site_404(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert "MISS" in response.text
