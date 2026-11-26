"""Command-line interface for NeuroForge."""

from pathlib import Path

import typer

from neuroforge import __version__

app = typer.Typer(
    name="neuroforge",
    help="NeuroForge: deterministic ML experimentation and optimization platform.",
    no_args_is_help=True,
)


@app.command("version")
def version_cmd() -> None:
    """Print the installed NeuroForge version."""
    typer.echo(f"neuroforge {__version__}")


@app.command("run")
def run_cmd(
    data: Path = typer.Option(..., "--data", help="Path to the input CSV dataset."),
    config: Path = typer.Option(..., "--config", help="Path to the YAML RunConfig file."),
) -> None:
    """Execute a NeuroForge Phase 1 baseline experiment suite."""
    typer.echo(
        f"NeuroForge run requested (data={data}, config={config}). "
        "Execution engine is not implemented yet (Phase 1 Step 1 foundation).",
        err=True,
    )
    raise typer.Exit(code=2)
