"""Command-line entry point: ``sqcr audit``, later ``sqcr review`` and ``sqcr benchmark``."""

from __future__ import annotations

from pathlib import Path

import typer

from .audit import inventory, plot_flight
from .ingest import load_flights

app = typer.Typer(add_completion=False, help="Quality review for radiosonde soundings.")


@app.callback()
def _main() -> None:
    """Keep subcommands explicit (``sqcr audit ...``) even while there is only one."""


@app.command()
def audit(
    target: Path = typer.Argument(..., help="A sounding file or a folder of them."),
    out: Path = typer.Option(Path("out/audit"), help="Output folder."),
    plot: str = typer.Option("first", help="'first', 'all', 'none' or a flight_id to plot."),
) -> None:
    """Inventory cadence, gaps, duplicates and coverage, and plot aligned traces."""
    flights = load_flights(target)
    if not flights:
        typer.echo(f"No soundings found in {target}")
        raise typer.Exit(1)
    out.mkdir(parents=True, exist_ok=True)
    inv = inventory(flights)
    inv_path = out / "inventory.csv"
    inv.to_csv(inv_path, index=False)

    if plot == "all":
        chosen = flights
    elif plot == "first":
        chosen = flights[:1]
    elif plot == "none":
        chosen = []
    else:
        chosen = [f for f in flights if f.flight_id == plot]
    for f in chosen:
        p = plot_flight(f, out / f"{f.flight_id}.png")
        typer.echo(f"plot: {p}")

    cols = ["flight_id", "source_file", "n_samples", "cadence_s", "n_gaps",
            "n_duplicate_times", "max_height_m", "temp_coverage_pct", "rh_coverage_pct"]
    typer.echo(inv[cols].to_string(index=False))
    typer.echo(f"\n{len(flights)} flights from {inv['source_file'].nunique()} files -> {inv_path}")


if __name__ == "__main__":
    app()
