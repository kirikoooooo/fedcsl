#!/usr/bin/env python3
"""Wait for FedSSL extra batch to finish, then run MS-SCL loss combos.

Windows-safe: do NOT use os.kill(pid,0) (PID reuse + false negatives).
Prefer DONE marker + status.jsonl ok-count + cmdline process scan.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CSL = Path(r"E:\code_tools\miniconda3\envs\CSL\python.exe")
PY = str(_CSL if _CSL.is_file() else Path(sys.executable))
FEDSSL_STATUS = ROOT / "result" / "fedssl_extra" / "status.jsonl"
FEDSSL_DONE = ROOT / "result" / "fedssl_extra" / "DONE"
COMBO_SCRIPT = ROOT / "scripts" / "run_demo_fed_ms_scl_combos.py"
EXPECTED_FEDSSL = 40  # 4 datasets × 10 methods



def count_ok(path: Path) -> int:
    if not path.is_file():
        return 0
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if '"status": "ok"' in line or '"status":"ok"' in line:
            n += 1
    return n


def fedssl_runner_alive() -> bool:
    """True if a python process whose cmdline contains the FedSSL runner script."""
    try:
        ps = (
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
            "Where-Object { $_.CommandLine -match 'run_fedssl_extra_baselines' } | "
            "Select-Object -ExpandProperty ProcessId"
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=30,
        )
        ids = [x.strip() for x in (r.stdout or "").splitlines() if x.strip().isdigit()]
        return len(ids) > 0
    except Exception as e:
        print(f"[queue] WARN process scan failed: {e}", flush=True)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll-sec", type=float, default=45.0)
    ap.add_argument("--min-ok", type=int, default=EXPECTED_FEDSSL)
    ap.add_argument("--skip-wait", action="store_true")
    args = ap.parse_args()

    if not args.skip_wait:
        print(
            f"[queue] wait FedSSL DONE/marker or ok>={args.min_ok}; "
            f"poll={args.poll_sec}s",
            flush=True,
        )
        while True:
            ok = count_ok(FEDSSL_STATUS)
            done_file = FEDSSL_DONE.is_file()
            alive = fedssl_runner_alive()
            print(
                f"[queue] fedssl ok={ok}/{args.min_ok} done_file={done_file} "
                f"runner_alive={alive}",
                flush=True,
            )
            if done_file and ok >= args.min_ok and not alive:
                break
            if (not alive) and ok >= args.min_ok:
                # Runner exited cleanly without DONE (older run) — accept
                FEDSSL_DONE.write_text(
                    f"inferred_ok={ok}\n", encoding="utf-8"
                )
                break
            time.sleep(args.poll_sec)
        print("[queue] FedSSL wait done; starting MS-SCL combos", flush=True)
    else:
        print("[queue] skip-wait; starting MS-SCL combos", flush=True)

    cmd = [PY, "-u", str(COMBO_SCRIPT)]
    print("[queue]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
