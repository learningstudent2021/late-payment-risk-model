"""Inject the exported model and risk notes into the app page.

Run from the repo root after train.py:  python src/build_app.py
Writes app/late-payment-app.html (a copy is published on the portfolio site).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
model = json.loads((ROOT / "app" / "model.json").read_text())
notes = json.loads((ROOT / "app" / "risk_notes.json").read_text())
html = (ROOT / "app" / "template.html").read_text()
html = html.replace("__MODEL__", json.dumps(model, separators=(",", ":"))).replace("__NOTES__", json.dumps(notes, separators=(",", ":")))
(ROOT / "app" / "late-payment-app.html").write_text(html)
print("wrote app/late-payment-app.html", len(html), "chars")
