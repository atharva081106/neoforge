"""CLI smoke tests for NeuroForge Step 1 foundation."""

from typer.testing import CliRunner

from neuroforge import __version__
from neuroforge.cli import app

runner = CliRunner()


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "neuroforge" in result.stdout.lower()
    assert "run" in result.stdout
    assert "version" in result.stdout


def test_cli_run_stub_exits_nonzero_until_engine_implemented() -> None:
    result = runner.invoke(app, ["run", "--data", "dummy.csv", "--config", "dummy.yaml"])
    assert result.exit_code == 2
