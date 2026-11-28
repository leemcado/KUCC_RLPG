# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx2==2.16.2", "pydantic==2.14.4", "typer==0.29.3"]
# ///
# Copyright (c) 2026 sounmu
"""Upload agents from a terminal using a revocable account token."""

import os
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, ClassVar, Final, Literal
from urllib.parse import urlparse
from uuid import UUID

import httpx2
import typer
from pydantic import BaseModel, ConfigDict, ValidationError


class UserView(BaseModel):
    """Account fields consumed by the upload client."""

    name: str
    email: str


class SessionView(BaseModel):
    """Authenticated profile returned by the server."""

    user: UserView | None


class SubmissionView(BaseModel):
    """Submission identity and validation progress."""

    id: UUID
    status: Literal["uploading", "queued", "validating", "ready", "failed"]


app: Final = typer.Typer(no_args_is_help=True, help="Cell Arena authenticated agent uploads.")
DEFAULT_SERVER: Final = "https://arena.sounmu.com"
SOURCE_LIMIT: Final = 1_048_576
WEIGHTS_LIMIT: Final = 104_857_600


class CliProblem(StrEnum):
    """Supported terminal input failures and their actionable messages."""

    SERVER = "Use an HTTPS server origin, or HTTP on localhost."
    MISSING = "Run uv run arena.py login or set ARENA_TOKEN first."
    SAVED = "Saved login is invalid. Run uv run arena.py login again."
    ORIGIN = "Saved token belongs to another server. Log in to this server first."
    AUTHENTICATION = "This token is invalid or expired."
    SUFFIX = "Supply a .py source and a .pt checkpoint."
    SIZE = "Source must be 1 byte-1 MiB and checkpoint 1 byte-100 MiB."


class CliInputError(typer.BadParameter):
    """An actionable credential or upload input failure."""

    def __init__(self, reason: CliProblem) -> None:
        """Translate a typed failure into the terminal's input-error presentation."""
        super().__init__(reason.value)


class LoginConfig(BaseModel):
    """A local credential bound to one server."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    server: str
    token: str


def config_path() -> Path:
    """Locate the user's private CLI credential file."""
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "cell-arena" / "login.json"


def server_url(value: str) -> str:
    """Require TLS except for explicit loopback development servers."""
    parsed = urlparse(value)
    if (
        parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or not parsed.hostname
        or (
            parsed.scheme != "https"
            and not (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise CliInputError(CliProblem.SERVER)
    return value.rstrip("/")


def credentials(server: str | None) -> LoginConfig:
    """Read an environment token or the saved token without crossing origins."""
    environment_token = os.environ.get("ARENA_TOKEN")
    if environment_token:
        return LoginConfig(server=server_url(server or DEFAULT_SERVER), token=environment_token)
    path = config_path()
    if not path.is_file():
        raise CliInputError(CliProblem.MISSING)
    try:
        saved = LoginConfig.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise CliInputError(CliProblem.SAVED) from error
    origin = server_url(server or saved.server)
    if origin != saved.server:
        raise CliInputError(CliProblem.ORIGIN)
    return LoginConfig(server=origin, token=saved.token)


def checked(response: httpx2.Response) -> httpx2.Response:
    """Report safe HTTP failures without displaying credentials."""
    if not response.is_success:
        typer.echo(f"Server rejected the request (HTTP {response.status_code}).", err=True)
        raise typer.Exit(1)
    return response


def file_chunks(path: Path) -> Iterator[bytes]:
    """Stream checkpoint bytes without reading the whole file into memory."""
    with path.open("rb") as stream:
        while chunk := stream.read(65_536):
            yield chunk


@app.command()
def login(
    server: Annotated[str, typer.Option(help="Cell Arena server origin.")] = DEFAULT_SERVER,
) -> None:
    """Save a token created under Account in the signed-in web application."""
    origin = server_url(server)
    token = os.environ.get("ARENA_TOKEN") or typer.prompt("API token", hide_input=True)
    with httpx2.Client(base_url=origin, headers={"Authorization": f"Bearer {token}"}, timeout=30) as client:
        profile = SessionView.model_validate(checked(client.get("/api/auth/me")).json())
    if profile.user is None:
        raise CliInputError(CliProblem.AUTHENTICATION)
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".login-", delete=False) as stream:
        temporary = Path(stream.name)
        _ = stream.write(LoginConfig(server=origin, token=token).model_dump_json())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    typer.echo(f"Signed in as {profile.user.name} at {origin}.")


@app.command()
def whoami(server: Annotated[str | None, typer.Option()] = None) -> None:
    """Show the current authenticated account."""
    config = credentials(server)
    with httpx2.Client(
        base_url=config.server,
        headers={"Authorization": f"Bearer {config.token}"},
        timeout=30,
    ) as client:
        profile = SessionView.model_validate(checked(client.get("/api/auth/me")).json())
    if profile.user is None:
        raise CliInputError(CliProblem.AUTHENTICATION)
    typer.echo(f"{profile.user.name} <{profile.user.email}>")


@app.command()
def logout() -> None:
    """Remove this machine's saved login; revoke the token on the web to disable it."""
    config_path().unlink(missing_ok=True)
    typer.echo("Local login removed. Revoke the token under Account to disable other copies.")


@app.command()
def upload(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    weights: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    name: Annotated[str, typer.Option(prompt=True, help="Agent version name.")],
    server: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Upload a Python source and checkpoint, then queue isolated validation."""
    if source.suffix != ".py" or weights.suffix != ".pt":
        raise CliInputError(CliProblem.SUFFIX)
    if not 0 < source.stat().st_size <= SOURCE_LIMIT or not 0 < weights.stat().st_size <= WEIGHTS_LIMIT:
        raise CliInputError(CliProblem.SIZE)
    config = credentials(server)
    with httpx2.Client(
        base_url=config.server,
        headers={"Authorization": f"Bearer {config.token}"},
        timeout=120,
    ) as client:
        profile = SessionView.model_validate(checked(client.get("/api/auth/me")).json())
        if profile.user is None:
            raise CliInputError(CliProblem.AUTHENTICATION)
        submission = SubmissionView.model_validate(
            checked(
                client.post(
                    "/api/submissions",
                    json={"name": name, "author": profile.user.name[:80]},
                )
            ).json()
        )
        typer.echo(f"Uploading {submission.id}...")
        for kind, path in (("source", source), ("weights", weights)):
            _ = checked(
                client.put(
                    f"/api/submissions/{submission.id}/{kind}",
                    content=file_chunks(path),
                )
            )
        result = SubmissionView.model_validate(
            checked(
                client.post(
                    f"/api/submissions/{submission.id}/validate",
                )
            ).json()
        )
    typer.echo(f"{result.id}: {result.status}")
    typer.echo(f"Check validation at {config.server}/")


def main() -> None:
    """Run the CLI with concise transport and local file error messages."""
    try:
        app()
    except httpx2.TransportError as error:
        typer.echo(f"Connection failed: {type(error).__name__}.", err=True)
        raise SystemExit(1) from error
    except OSError as error:
        typer.echo(f"Local file operation failed: {error.strerror}.", err=True)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
