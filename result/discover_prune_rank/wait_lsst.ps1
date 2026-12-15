$ErrorActionPreference = "Continue"
$py = "E:\code_tools\miniconda3\envs\CSL\python.exe"
$root = "c:\Users\lxf\Nutstore\1\我的坚果云\Golang ReStudy\论文\draw\fedcsl"
Set-Location $root
Write-Host "waiting for discover rest queue to finish before LSST..."
while ($true) {
  $cmds = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object { $_.CommandLine })
  $busy = $cmds | Where-Object { $_ -and ($_ -match "run_discover_prune_rank_20r1p.py --datasets rest" -or $_ -match "FedCSL_All.py" -or $_ -match "export_discovery_plans.py") }
  if (-not $busy) { break }
  Write-Host ("still busy: " + (($busy | Select-Object -First 1).ToString().Substring(0, [Math]::Min(120, ($busy | Select-Object -First 1).ToString().Length))))
  Start-Sleep -Seconds 60
}
Write-Host "starting LSST 9-method 20r+1% screen"
& $py -u scripts\run_discover_prune_rank_20r1p.py --datasets extra --phase A --alpha 0.1
& $py -u scripts\tools\_fmt_discover_prune_table.py
Write-Host "LSST queue done"
