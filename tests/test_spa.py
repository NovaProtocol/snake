from __future__ import annotations


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_serves_the_landing_page(client):
    """The front page plays the best model, so `/` renders its own shell rather than
    redirecting into the app."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 200
    assert "<title>Snake" in response.text
    # It must not be the app's entry, or the page would download the whole editor.
    assert "landing-" in response.text


def test_app_shell_is_served(client):
    response = client.get("/app")
    assert response.status_code == 200
    assert 'id="root"' in response.text
    assert "/static/app/assets/" in response.text


def test_client_routes_share_one_shell(client):
    for path in ("/app/models", "/app/models/1/graph", "/app/admin", "/app/play"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert 'id="root"' in response.text


def test_bundle_assets_are_reachable(client):
    shell = client.get("/app").text
    marker = 'type="module" src="'
    start = shell.index(marker) + len(marker)
    path = shell[start : shell.index('"', start)]

    script = client.get(path)
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]

    css_start = shell.index('rel="stylesheet" href="/static/app/') + len(
        'rel="stylesheet" href="'
    )
    css_path = shell[css_start : shell.index('"', css_start)]
    css = client.get(css_path)
    assert css.status_code == 200
    assert "css" in css.headers["content-type"]


def test_unknown_api_path_is_json(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert "error" in response.json()
