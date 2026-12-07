"""Build the GitHub Pages site in docs/: example flight reports + a landing page.

    uv run python scripts/make_docs.py
"""

from __future__ import annotations

import html
from pathlib import Path

from sqcr.ingest import load_flights
from sqcr.report import CSS, render_flight
from sqcr.review import flight_summary, load_model, review_flight

DOCS = Path("docs")
EXAMPLES = [
    ("201701312230", "Hardest to classify",
     "An 8.5 °C jump in about 110 m at 1.3 km. The archive flags it bad; the tool calls the cloud-top RH peak below it "
     "<i>review</i>. A valley cold-pool inversion is plausible."),
    ("201701080600", "Plausible fault",
     "RH reads 38 % at release and 76 % ten seconds later, 19 m higher. A launch transient, ranked #1."),
    ("201703071730", "Atmospheric feature",
     "A cloud-top inversion flagged as a temperature <i>excursion</i>. The RH trace and the resumed lapse rate show it is real air."),
    ("201703091330", "Known fault the tool misses",
     "Wet-bulbing near 540 hPa, documented by the archive. Nothing is flagged; see the worked failure case."),
]


def main() -> None:
    det, model, digest = load_model(Path("configs/model_B_robust.json"))
    flights = {f.flight_id: f for f in load_flights("data/snowie")}
    out = DOCS / "reports"
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    for prefix, tag, blurb in EXAMPLES:
        f = next(v for k, v in flights.items() if k.startswith(prefix))
        ev = review_flight(f, det, model)
        (out / f"{f.flight_id}.html").write_text(render_flight(f, flight_summary(f), ev, model, digest))
        ev.to_csv(out / f"{f.flight_id}_events.csv", index=False)
        cards.append(f"<a class=excard href='reports/{f.flight_id}.html'><div class=eyebrow>{tag}</div>"
                     f"<h2>{html.escape(f.meta.get('release_utc', '') or '')} UTC</h2><p>{blurb}</p>"
                     f"<span class=go>Open flight report →</span></a>")
        print(out / f"{f.flight_id}.html")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>sounding-qc-review · example reports</title>
<style>{CSS}
.excards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}}
.excard{{display:block;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;color:var(--ink);text-decoration:none}}
.excard:hover{{border-color:var(--acc)}}.excard h2{{margin:4px 0 6px}}.excard p{{color:var(--mute);margin:0 0 10px}}.go{{color:var(--acc);font-weight:600}}
</style></head><body>
<header class=top><div><div class=eyebrow>sounding-qc-review</div><h1>Which parts of a weather balloon flight deserve a second look?</h1>
<p class=sub>Example reports from the SNOWIE 2017 radiosonde campaign (Idaho). Each page is standalone and offline:
select an event to see its time and altitude range, the original traces, the samples that triggered it and the raw rows.</p></div></header>
<main><div class=excards>{''.join(cards)}</div>
<p class=note>Data: UIUC (2017), <i>SNOWIE: UIUC Mobile Radiosonde Data</i>, v1.0, UCAR/NCAR Earth Observing Laboratory,
<a href='https://doi.org/10.5065/D6MS3RHD'>doi:10.5065/D6MS3RHD</a>. Reports show original values; nothing is repaired.
Method B (robust, rarity-calibrated), frozen config {digest}.</p></main></body></html>"""
    (DOCS / "index.html").write_text(page)
    print(DOCS / "index.html")


if __name__ == "__main__":
    main()
