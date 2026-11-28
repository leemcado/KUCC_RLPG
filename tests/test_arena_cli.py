# Copyright (c) 2026 sounmu
"""Verify terminal uploads and local credential boundaries."""

import json
import os
import stat
from http import HTTPStatus
from pathlib import Path
from secrets import token_urlsafe
from uuid import uuid4

import httpx2
import pytest
from typer.testing import CliRunner

import arena as cli


def test_upload_sends_raw_files_with_bearer_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI uploads the exact two files and queues validation after both succeed."""
    token = token_urlsafe(32)
    monkeypatch.setenv("ARENA_TOKEN", token)
    source, weights = tmp_path / "agent.py", tmp_path / "weights.pt"
    source.write_bytes(b"python source\n")
    weights.write_bytes(b"\x00\xffcheckpoint")
    identifier = str(uuid4())
    calls: list[tuple[str, str, bytes]] = []
    original_client = httpx2.Client
    submission = {
        "id": identifier,
        "name": "CLI agent",
        "author": "Test account",
        "status": "uploading",
        "error": None,
        "created_at": "2026-01-01T00:00:00Z",
    }

    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["authorization"] == f"Bearer {token}"
        calls.append((request.method, request.url.path, request.content))
        if request.url.path == "/api/auth/me":
            return httpx2.Response(
                HTTPStatus.OK,
                json={
                    "enabled": True,
                    "user": {
                        "id": str(uuid4()),
                        "name": "Test account",
                        "email": "test@example.com",
                    },
                },
            )
        if request.method == "PUT":
            return httpx2.Response(HTTPStatus.NO_CONTENT)
        return httpx2.Response(
            HTTPStatus.CREATED,
            json={
                **submission,
                "status": "queued" if request.url.path.endswith("/validate") else "uploading",
            },
        )

    def client(*, base_url: str, headers: dict[str, str], timeout: int) -> httpx2.Client:
        return original_client(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=httpx2.MockTransport(handle),
        )

    monkeypatch.setattr(cli.httpx2, "Client", client)
    result = CliRunner().invoke(cli.app, ["upload", str(source), str(weights), "--name", "CLI agent"])
    assert result.exit_code == 0, result.output
    assert [item[:2] for item in calls] == [
        ("GET", "/api/auth/me"),
        ("POST", "/api/submissions"),
        ("PUT", f"/api/submissions/{identifier}/source"),
        ("PUT", f"/api/submissions/{identifier}/weights"),
        ("POST", f"/api/submissions/{identifier}/validate"),
    ]
    assert calls[2][2] == source.read_bytes()
    assert calls[3][2] == weights.read_bytes()
    assert token not in result.output


def test_saved_login_does_not_cross_server_origins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A server override cannot send a saved production credential elsewhere."""
    monkeypatch.delenv("ARENA_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = cli.config_path()
    path.parent.mkdir()
    path.write_text(
        cli.LoginConfig(
            server="https://arena.sounmu.com",
            token=token_urlsafe(32),
        ).model_dump_json()
    )
    with pytest.raises(cli.CliInputError):
        cli.credentials("https://another.example")


def test_login_saves_private_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A validated token is saved with owner-only permissions and not echoed."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    token = token_urlsafe(32)
    monkeypatch.setenv("ARENA_TOKEN", token)
    original_client = httpx2.Client

    def client(*, base_url: str, headers: dict[str, str], timeout: int) -> httpx2.Client:
        return original_client(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=httpx2.MockTransport(
                lambda _request: httpx2.Response(
                    HTTPStatus.OK,
                    json={
                        "enabled": True,
                        "user": {
                            "id": str(uuid4()),
                            "name": "Test account",
                            "email": "test@example.com",
                        },
                    },
                )
            ),
        )

    monkeypatch.setattr(cli.httpx2, "Client", client)
    result = CliRunner().invoke(cli.app, ["login"])
    assert result.exit_code == 0, result.output
    owner_only = stat.S_IRUSR | stat.S_IWUSR
    if os.name == "posix":
        assert stat.S_IMODE(cli.config_path().stat().st_mode) == owner_only
    assert json.loads(cli.config_path().read_text())["token"] == token
    assert token not in result.output
