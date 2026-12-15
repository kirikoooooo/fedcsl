from pathlib import Path

p = Path(__file__).resolve().parents[2] / "blocks.py"
t = p.read_text(encoding="utf-8")
old = 'and _CAPACITY_SLOT_COMPUTE in {"active", "1", "true", "yes", "on"}'
new = (
    'and os.environ.get("FEDCSL_CAPACITY_SLOT_COMPUTE", "active").strip().lower() '
    'in {"active", "1", "true", "yes", "on"}'
)
if old not in t:
    raise SystemExit("pattern missing")
p.write_text(t.replace(old, new, 1), encoding="utf-8")
print("ok")
