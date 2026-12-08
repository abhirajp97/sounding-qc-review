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


@app.command()
def review(
    target: Path = typer.Argument(..., help="A sounding file or a folder of them."),
    out: Path = typer.Option(Path("out/review"), help="Output folder for CSVs and HTML reports."),
    model: Path = typer.Option(Path("configs/model_B_robust.json"), help="Frozen model from `sqcr benchmark`."),
) -> None:
    """Rank suspicious intervals per flight: <flight>_events.csv + <flight>.html (+ index.html for a folder)."""
    from .review import run_review

    if not model.exists():
        typer.echo(f"{model} not found. Run `sqcr benchmark` first (it freezes the model).")
        raise typer.Exit(1)
    idx = run_review(target, out, model, log=typer.echo)
    typer.echo(f"\n{len(idx)} flights reviewed -> {out}")


@app.command()
def benchmark(
    data: Path = typer.Argument(Path("data/snowie"), help="Folder of original soundings."),
    out: Path = typer.Option(Path("results/benchmark"), help="Where results go."),
    configs: Path = typer.Option(Path("configs"), help="Where split.yaml and frozen.yaml go."),
    seed: int = typer.Option(20170108, help="Seed for the split, injections and models."),
    copies: int = typer.Option(4, help="Injected copies per validation/test flight."),
    budget: float = typer.Option(2.0, help="Alerts per unmodified validation flight."),
    extra_seeds: str = typer.Option("", help="Comma-separated seeds to repeat the protocol with, e.g. 1,2,3,4,5"),
) -> None:
    """Split by launch day, inject faults, fit, calibrate, freeze, score test."""
    from .benchmark import run, run_seeds

    res = run(data, out, configs, seed=seed, n_copies=copies, budget=budget, log=typer.echo)
    typer.echo(f"labels digest {res['labels_digest']}  frozen digest {res['frozen_digest']}")
    if extra_seeds:
        seeds = [int(s) for s in extra_seeds.split(",") if s.strip()]
        typer.echo(f"\nrepeating with seeds {seeds}")
        run_seeds(data, seeds, out / "seeds", n_copies=copies, budget=budget, log=typer.echo)


@app.command("compare-flags")
def compare_flags(
    data: Path = typer.Argument(Path("data/snowie"), help="Soundings with archive QC flags."),
    model: Path = typer.Option(Path("configs/model_B_robust.json"), help="Frozen model."),
    out: Path = typer.Option(Path("results/archive_flags"), help="Output folder."),
) -> None:
    """Count agreement between frozen-model alerts and the archive's own QC flags (no retuning)."""
    from .archive_check import write

    write(data, model, out, log=typer.echo)


@app.command()
def transfer(
    windborne: Path = typer.Argument(Path("data/windborne/raw"), help="Folder of downloaded WindBorne observations."),
    snowie: Path = typer.Option(Path("data/snowie"), help="SNOWIE soundings, for the reference rates."),
    out: Path = typer.Option(Path("results/windborne"), help="Aggregate results (safe to commit)."),
) -> None:
    """Run SNOWIE-frozen detectors on WindBorne flights; alerts per hour by phase."""
    from .transfer import run

    run(windborne, snowie, out, log=typer.echo)


@app.command("windborne-download")
def windborne_download(
    hours: int = typer.Option(72, help="How many hours to fetch, ending at the last whole hour."),
    end: int = typer.Option(0, help="End time (Unix seconds); 0 = last whole hour."),
    out: Path = typer.Option(Path("data/windborne/raw"), help="Gitignored download folder."),
) -> None:
    """Download WindBorne observations (needs WINDBORNE_API_KEY in the environment or .env)."""
    import time as _t

    from .windborne import download

    stop = end or int(_t.time()) // 3600 * 3600
    for start in range(stop - hours * 3600, stop, 86400):
        download(start, min(start + 86400, stop), out, log=typer.echo)


if __name__ == "__main__":
    app()
