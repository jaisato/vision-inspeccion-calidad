import pytest
from fastapi.testclient import TestClient

from vision.api.main import create_app
from vision.config import Settings


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(environment="test", detector_backend="classic")


@pytest.fixture()
def client(test_settings):
    app = create_app(test_settings)
    with TestClient(app) as c:
        yield c
