import json
from pathlib import Path
rows=[json.loads(x) for x in Path("result/setting_table_fill/status.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
t=[r for r in rows if r.get("kind")=="timing" and r.get("dataset") in {"SelfRegulationSCP1","LSST","FaceDetection"}]
for ds in ["SelfRegulationSCP1","LSST"]:
  rs=[r for r in t if r["dataset"]==ds]
  print(ds, "sum_wall_min", round(sum(r.get("wall_sec") or 0 for r in rs)/60,1), "n", len(rs))
  for r in sorted(rs, key=lambda x: x["method_id"]):
    print(f"  {r['method_id']:20s} wall={r.get('wall_sec')} train={r.get('train_mean')}")
