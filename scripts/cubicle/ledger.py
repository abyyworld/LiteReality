"""Round-2 Modal spend ledger (~/LiteReality-scans/quality/work/round2_spend.json), shared by all agents.

    python scripts/cubicle/ledger.py check --est 0.45 --stage-cap 0.80 --stage colmap_ours
    python scripts/cubicle/ledger.py add --stage colmap_ours --what "..." --gpu A10G --est 0.45   # prints index
    python scripts/cubicle/ledger.py done --index 3 --seconds 812 --usd 0.39 [--note ...]

Each entry: {stage, what, gpu, est_usd, started_utc} written BEFORE a launch; seconds/usd added after.
Totals use usd when known, else est_usd. check also sums today's `modal billing report` (lags ~1 h).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path.home() / "LiteReality-scans/quality/work/round2_spend.json"
LOCK = LEDGER.with_suffix(".json.lock")
OVERALL_CAP = 4.80


def _locked(fn):
    for _ in range(120):
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            time.sleep(0.5)
    try:
        if not LEDGER.exists():
            LEDGER.write_text("[]")
        rows = json.loads(LEDGER.read_text() or "[]")
        out = fn(rows)
        tmp = LEDGER.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(rows, indent=1))
        tmp.replace(LEDGER)
        return out
    finally:
        try:
            LOCK.rmdir()
        except OSError:
            pass


def cost(r):
    return float(r["usd"]) if r.get("usd") is not None else float(r.get("est_usd", 0) or 0)


def billing_today() -> float | None:
    env = {**os.environ, "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}
    for _ in range(3):
        try:
            p = subprocess.run(["uv", "run", "--env-file", str(Path.home() / "LiteReality/.env"), "modal",
                                "billing", "report", "--for", "today", "--json"], capture_output=True,
                               text=True, timeout=120, env=env, cwd=str(Path.home() / "LiteReality"))
            if p.returncode == 0:
                return sum(float(r.get("cost", 0)) for r in json.loads(p.stdout))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "add", "done", "show"])
    ap.add_argument("--stage", default="")
    ap.add_argument("--what", default="")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--est", type=float, default=0.0)
    ap.add_argument("--stage-cap", type=float, default=OVERALL_CAP)
    ap.add_argument("--index", type=int, default=-1)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--usd", type=float, default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    rows = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    if a.cmd in ("check", "show"):
        total = sum(cost(r) for r in rows)
        stage = sum(cost(r) for r in rows if r.get("stage") == a.stage)
        bill = billing_today() if a.cmd == "check" else None
        ok = (stage + a.est <= a.stage_cap) and (total + a.est <= OVERALL_CAP) and \
             (bill is None or bill + a.est <= OVERALL_CAP)
        print(json.dumps({"ledger_total": round(total, 4), "stage_total": round(stage, 4),
                          "billing_today": bill, "est": a.est, "ok": ok, "n": len(rows)}))
        sys.exit(0 if ok else 3)
    if a.cmd == "add":
        def f(rows):
            rows.append({"stage": a.stage, "what": a.what, "gpu": a.gpu, "est_usd": a.est,
                         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            return len(rows) - 1
        print(_locked(f))
    if a.cmd == "done":
        def f(rows):
            r = rows[a.index]
            if a.seconds is not None:
                r["seconds"] = a.seconds
            if a.usd is not None:
                r["usd"] = a.usd
            if a.note:
                r["note"] = a.note
            return r
        print(json.dumps(_locked(f)))


if __name__ == "__main__":
    main()
