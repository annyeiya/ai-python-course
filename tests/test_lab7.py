"""HTTP-проверки только пакетного метода ЛР7."""
import json
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from batch_service import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Запускаем приложение на временной копии реестра."""
    if not Path("reports/LAB6/registry.json").exists():
        pytest.skip(
            "Для HTTP-теста нужен локальный реестр и модели ЛР6"
        )

    registry = json.loads(
        Path(
            "reports/LAB6/registry.json"
        ).read_text(encoding="utf-8")
    )

    path = tmp_path / "registry.json"

    path.write_text(
        json.dumps(
            registry,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "LAB6_REGISTRY",
        str(path),
    )

    with TestClient(app) as test_client:
        yield test_client


def test_batch_success(client):
    """Две строки возвращаются с прогнозами в исходном порядке."""
    items = [
        {
            "request_id": "one",
            "features": [0.0] * 20,
        },
        {
            "request_id": "two",
            "features": [0.1] * 20,
        },
    ]

    response = client.post(
        "/predict/batch",
        json={
            "workers": 1,
            "items": items,
        },
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["workers"] == 1

    assert [
        row["request_id"]
        for row in data["results"]
    ] == ["one", "two"]

    for row in data["results"]:
        assert row["version"] == data["version"]
        assert row["prediction"] in (0, 1)
        assert 0 <= row["probability"] <= 1

        assert isinstance(
            row["validation"]["suspicious"],
            bool,
        )


def test_batch_invalid(client):
    """Проверяем отклонение некорректных пакетов."""
    item = {
        "request_id": "one",
        "features": [0.0] * 20,
    }

    requests = [
        {
            "workers": 0,
            "items": [item],
        },
        {
            "workers": joblib.cpu_count() + 1,
            "items": [item],
        },
        {
            "workers": 1,
            "items": [],
        },
        {
            "workers": 1,
            "items": [item, item],
        },
        {
            "workers": 1,
            "items": [
                {
                    "request_id": "x",
                    "features": [0.0] * 19,
                }
            ],
        },
    ]

    for body in requests:
        response = client.post(
            "/predict/batch",
            json=body,
        )

        assert response.status_code == 422, response.text
