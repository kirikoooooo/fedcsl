$ErrorActionPreference = "Continue"
Set-Location "c:\Users\lxf\Nutstore\1\我的坚果云\Golang ReStudy\论文\draw\fedcsl"
$py = "E:\code_tools\miniconda3\envs\CSL\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = "0"
"START Acc100 $(Get-Date -Format o)" | Tee-Object -FilePath result/scala_acc100_then_wsearch.log
& $py -u scripts/tools/backfill_fedavg_scala_acc100_lp.py 2>&1 | Tee-Object -FilePath result/scala_acc100_then_wsearch.log -Append
"START weight search $(Get-Date -Format o)" | Tee-Object -FilePath result/scala_acc100_then_wsearch.log -Append
& $py -u scripts/run_scala_weight_search.py --datasets RacketSports NATOPS LSST 2>&1 | Tee-Object -FilePath result/scala_acc100_then_wsearch.log -Append
"ALL DONE $(Get-Date -Format o)" | Tee-Object -FilePath result/scala_acc100_then_wsearch.log -Append
