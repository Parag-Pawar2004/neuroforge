"""Build the zero-install browser demo: one self-contained ``site/index.html``.

    python site/build.py            # bundle web/* + site/data.json -> site/index.html (stdlib only)
    python site/build.py --refresh  # also regenerate site/data.json from the Python op registry (needs neuroforge)

The same ``web/`` sources power the FastAPI app; in the bundle ``window.NF_STATIC`` switches the UI to the
in-browser engine (web/engine.js + web/browser_backend.js). GitHub Pages serves ``site/`` (.github/workflows/pages.yml).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SITE = ROOT / "site"
DATA = SITE / "data.json"
SCRIPTS = ["samples.js", "engine.js", "train.js", "browser_backend.js", "app.js"]


def refresh_data() -> dict:
    from torch import nn

    from neuroforge.ops import REGISTRY
    from neuroforge.ops.preludes import PRELUDES

    ops = [
        {
            "name": s.name,
            "category": s.category,
            "description": s.description,
            "min_inputs": s.min_inputs,
            "max_inputs": s.max_inputs,
            "schema": s.json_schema(),
            "explain": s.explain,
            "prelude": s.prelude,
        }
        for s in sorted(REGISTRY.values(), key=lambda s: (s.category, s.name))
    ]
    attrs = sorted({a for a in dir(nn.Module) + dir(nn.ModuleDict) if not a.startswith("_")})
    data = {"ops": ops, "module_attrs": attrs, "preludes": PRELUDES}
    DATA.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return data


def load_data() -> dict:
    data = json.loads(DATA.read_text())
    data["examples"] = {
        p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "examples").glob("*.nfproj"))
    }
    return data


def build() -> str:
    data = load_data()
    html = (WEB / "index.html").read_text()
    css = (WEB / "style.css").read_text()
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>\n{css}</style>")
    boot = (
        "<script>window.NF_STATIC = true;\nwindow.NF_DATA = "
        + json.dumps(data, separators=(",", ":"))
        + ";</script>\n"
    )
    scripts = "".join(f"<script>\n{(WEB / s).read_text()}</script>\n" for s in SCRIPTS)
    tags = "".join(f'<script src="/static/{s}"></script>\n' for s in SCRIPTS)
    if tags not in html:
        raise SystemExit("web/index.html script tags changed; update site/build.py SCRIPTS")
    return html.replace(tags, boot + scripts.replace("</script>\n<script>", "</script>\n<script>"))


def main() -> None:
    if "--refresh" in sys.argv:
        refresh_data()
    out = build()
    (SITE / "index.html").write_text(out)
    print(f"wrote {SITE / 'index.html'} ({len(out) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
