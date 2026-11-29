# -*- coding: utf-8 -*-
"""inference.py 冒烟测试（一次性）。"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference  # noqa: E402

print("datasets:", inference.list_datasets())

for ds, pattern in [
    ("Epilepsy", "checkpoint/Epilepsy-TSTCC/*spilter_m2*_model.pt"),
    ("LSST", "checkpoint/LSST/*spilter_m2*_model.pt"),
]:
    hits = glob.glob(str(inference.PROJECT_ROOT / pattern))
    if not hits:
        print(f"{ds}: no checkpoint, skip")
        continue
    rel = Path(hits[0]).resolve().relative_to(inference.PROJECT_ROOT.resolve()).as_posix()
    r = inference.predict(ds, rel, 0)
    print(f"{ds}: pred={r['pred_class']} label={r['label']} correct={r['correct']} elapsed_ms={r['elapsed_ms']}")
