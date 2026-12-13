"""Test setup: replace every cloud client with a mock *before* `app` is imported.

Importing `app.config` / `app.db.database` connects to Zilliz at import time, so
the patches must be active when the first test module imports the app. Dummy
env values are forced so tests never reach real services or real data.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

_TEST_ENV = {
    "ZILLIZ_CLOUD_URI": "https://milvus.test.invalid",
    "ZILLIZ_CLOUD_TOKEN": "test-token",
    "OPENAI_API_KEY": "sk-test",
    "ANTHROPIC_API_KEY": "sk-ant-test",
    "DEEPSEEK_API_KEY": "sk-test",
    "TAVILY_API_KEY": "tvly-test",
    "OPENWEATHER_API_KEY": "test",
    "AWS_ACCESS_KEY_ID": "test",
    "AWS_SECRET_ACCESS_KEY": "test",
    "AWS_REGION": "eu-central-1",
    "S3_BUCKET_NAME": "test-bucket",
}
os.environ.update(_TEST_ENV)

_milvus_client = MagicMock(name="MilvusClient()")
_milvus_client.list_collections.return_value = []

patch("pymilvus.MilvusClient", return_value=_milvus_client).start()
patch("langchain_milvus.Milvus", return_value=MagicMock(name="Milvus vectorstore")).start()


@pytest.fixture
def milvus_client():
    _milvus_client.reset_mock()
    return _milvus_client


@pytest.fixture(scope="session")
def app():
    from app import create_app

    return create_app()


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient

    return TestClient(app)
