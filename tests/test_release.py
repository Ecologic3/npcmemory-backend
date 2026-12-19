"""Release-readiness checks: headers, admin CLI lifecycle and revocation."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import admin, llm
from app.config import Settings
from app.main import create_app
from app.store import generate_license_key, hash_key

DEV_KEY = "npc_devtestkey000000000000000"
DEV = {"X-License-Key": DEV_KEY}


class FakeModel:
    async def __call__(self, settings, api_key, model, messages, max_tokens,
                       temperature=0.8, top_p=0.95, timeout_seconds=None):
        return "Hello there.", {"in": 100, "out": 20}


@pytest.fixture
def fake(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(llm, "chat_completion", model)
    return model


@pytest.fixture
def make_client(tmp_path):
    def _make(**overrides):
        kw = dict(
            llm_api_key="backend-key",
            db_path=str(tmp_path / "brain.db"),
            dev_license_key=DEV_KEY,
            lines_limit_default=100,
            license_burst_per_min=1000,
            player_per_min=5,
        )
        kw.update(overrides)
        return TestClient(create_app(Settings(**kw)))
    return _make


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


def payload(**kw):
    base = {
        "server_id": "srv-1",
        "npc_id": "innkeeper",
        "npc_name": "Bram",
        "persona": "Grumpy innkeeper.",
        "player_name": "Adam",
        "player_id_hash": "playerhash0001",
        "message": "hello there",
    }
    base.update(kw)
    return base


def test_security_headers_on_success_and_error(client):
    for response in (
        client.get("/health"),
        client.get("/v1/license", headers=DEV),
        client.get("/v1/license", headers={"X-License-Key": "npc_bad"}),
        client.post("/v1/chat", json=payload(message=1), headers=DEV),
    ):
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"


def test_revoked_license_is_rejected_immediately(make_client, fake):
    key = generate_license_key()
    with make_client() as c:
        c.app.state.store.add_license(key, "pro_hosted", "revoke test")
        h = {"X-License-Key": key}
        assert c.post("/v1/chat", json=payload(), headers=h).status_code == 200
        assert c.get("/v1/license", headers=h).status_code == 200
        assert c.app.state.store.delete_license(hash_key(key)) is True
        assert c.post("/v1/chat", json=payload(), headers=h).status_code == 401
        assert c.get("/v1/license", headers=h).status_code == 401


def test_admin_cli_create_list_revoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BRAIN_DB", str(tmp_path / "admin.db"))
    assert admin.main(["create-license", "--note", "trial: test server"]) == 0
    key = capsys.readouterr().out.strip()
    assert key.startswith("npc_") and len(key) == 28

    assert admin.main(["list-licenses"]) == 0
    listing = capsys.readouterr().out
    assert "trial: test server" in listing
    assert key not in listing
    assert hash_key(key)[:12] in listing

    assert admin.main(["revoke", key]) == 0
    assert capsys.readouterr().out.strip() == "deleted"
    assert admin.main(["list-licenses"]) == 0
    assert "trial: test server" not in capsys.readouterr().out
    assert admin.main(["revoke", key]) == 0
    assert capsys.readouterr().out.strip() == "not found"


def test_admin_cli_rejects_unsupported_tier(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DB", str(tmp_path / "admin.db"))
    with pytest.raises(SystemExit) as exc:
        admin.main(["create-license", "--tier", "lite"])
    assert exc.value.code == 2
