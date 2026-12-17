"""Build the static public demo into demo-dist/ (git-ignored).

The demo is the real web UI (web/) with web_demo/demo.js in place of the API client hook; every API call is
answered from the JSON in demo-data/ (see scripts/export_demo_snapshot.py). All URLs are relative, so it works
under any sub-path such as /live-demos/hybrid-desk/.

Run: uv run python scripts/build_demo.py [--out demo-dist] [--data demo-data]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(out: Path, data: Path) -> None:
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out)
    shutil.copy(ROOT / "web_demo" / "demo.js", out / "js" / "demo-hook.js")
    shutil.copytree(data, out / "data", ignore=shutil.ignore_patterns("meta.json"))
    html = (out / "index.html").read_text(encoding="utf-8")
    html = html.replace("<title>Twin Desk:", "<title>Recorded demo · Twin Desk:", 1)
    html = html.replace(
        "Not for real customer decisions.",
        f"Not for real customer decisions. Recorded demo, data snapshot from {meta['snapshot_utc']}.",
        1,
    )
    assert "https://" not in html.replace("http://www.w3.org", "")
    (out / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "demo-dist"))
    ap.add_argument("--data", default=str(ROOT / "demo-data"))
    a = ap.parse_args()
    build(Path(a.out), Path(a.data))
    print("built", a.out)
