"""The retired standard model selector has no public endpoint."""
from fastapi.testclient import TestClient

from agent.web.app import create_app
from helpers import harness


def test_retired_checkpoint_selector_is_rejected(tmp_path):
    with TestClient(create_app(harness(tmp_path).service)) as client:
        assert client.get('/api/v1/epizoo-resources').status_code == 404
