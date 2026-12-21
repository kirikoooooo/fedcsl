import yaml
from pathlib import Path
for p in ["config/configAVG.yml","config/configFedProx.yml","config/configBYOL.yml","config/configFedU2.yml","config/configOrchestra.yml","config/configUEA30Hetero.yml"]:
  y=yaml.safe_load(Path(p).read_text(encoding="utf-8"))
  print(f"{p}: numEpoch={y['federated'].get('numEpoch')} algo={y.get('algo')}")
