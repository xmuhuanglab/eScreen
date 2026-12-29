#!/usr/bin/env python3
"""CLI entry to rebuild all 41 Extended Data panels from ../data/extended_data_source/."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
DATA_DIR = ANALYSIS_DIR / ".." / "data" / "extended_data_source"
RENDERERS_DIR = ANALYSIS_DIR / "extended_data_renderers"
OUT_DIR = ANALYSIS_DIR / "extended_data_figures"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"extdata_renderer_{name}", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RENDERERS_DIR / "manifest.json").read_text(encoding="utf-8"))
    targets = [p for f in manifest["figures"] for p in f["panels"] if p["status"] != "unavailable"]
    modules, t_all = {}, time.time()
    for p in targets:
        rname = p["renderer"]
        if rname not in modules:
            modules[rname] = load_module(rname, RENDERERS_DIR / f"{rname}.py")
        wb = DATA_DIR / Path(p["workbooks"][0]).name
        out = OUT_DIR / f"{p['panel']}.png"
        t0 = time.time()
        modules[rname].render_panel(p["panel"], wb, out)
        print(f"[OK] {p['panel']:<6} {time.time() - t0:5.2f}s  {out}", flush=True)
    print(f"Done: {len(targets)} figures in {time.time() - t_all:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
