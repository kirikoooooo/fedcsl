#!/usr/bin/env python3
"""Run one FedAvg(+demo-loss) job with the monkey-patch installed."""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from demo.fed_ms_scl.patch import install  # noqa: E402


def main() -> int:
    # Ensure demo package importable when FedCSL_All loads train
    os.environ.setdefault("PYTHONPATH", str(ROOT))
    name = install()
    print(f"[demo_ms_scl] run_one loss={name or 'baseline(fedavg)'}", flush=True)
    # Forward remaining argv to FedCSL_All
    sys.argv = [str(ROOT / "FedCSL_All.py")] + sys.argv[1:]
    runpy.run_path(str(ROOT / "FedCSL_All.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
