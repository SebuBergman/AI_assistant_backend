EXPECTED_ROUTES = {
    "/",
    "/health",
    "/api/chats/generate",
    "/api/chats/models",
    "/api/chats/tools/{model_name}",
    "/chat/title",
    "/email/email_assistant",
    "/rag/fetch_documents",
    "/rag/query",
    "/rag/delete_document",
    "/rag/clear_all",
    "/files/upload",
    "/cache/stats",
    "/cache/clear_old",
    "/cache/clear_all",
    "/cache/entries",
    "/milvus/stats",
    "/milvus/schema",
    "/milvus/recreate",
}


def test_all_routes_mounted(app):
    paths = {route.path for route in app.routes}
    missing = EXPECTED_ROUTES - paths
    assert not missing, f"routes not mounted: {sorted(missing)}"


def test_root_lists_endpoints(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "health" in resp.json()["endpoints"]


def test_health_reports_milvus(client, milvus_client):
    milvus_client.get_collection_stats.return_value = {"row_count": 42}
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["milvus"] == "connected"
    assert body["stats"]["stats"] == {"row_count": 42}


def test_health_reports_failure(client, milvus_client):
    milvus_client.get_collection_stats.side_effect = RuntimeError("boom")
    try:
        body = client.get("/health").json()
    finally:
        milvus_client.get_collection_stats.side_effect = None
    assert body["stats"] == {"error": "boom"}
