$ErrorActionPreference = "Continue"
$py = "E:\code_tools\miniconda3\envs\CSL\python.exe"
$root = "c:\Users\lxf\Nutstore\1\我的坚果云\Golang ReStudy\论文\draw\fedcsl"
Set-Location $root

function Wait-Busy([string]$label) {
  Write-Host "waiting: $label"
  while ($true) {
    $cmds = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object { $_.CommandLine })
    $busy = $cmds | Where-Object {
      $_ -and (
        $_ -match "run_discover_prune_rank_20r1p.py" -or
        $_ -match "FedCSL_All.py" -or
        $_ -match "export_discovery_plans.py"
      ) -and ($_ -notmatch "wait_acfstft")
    }
    if (-not $busy) { break }
    Write-Host "still busy ($label)"
    Start-Sleep -Seconds 60
  }
}

Wait-Busy "paper prune queue"
Write-Host "backfill acfstft for paper core (skips done cells)"
& $py -u scripts\run_discover_prune_rank_20r1p.py --datasets paper --phase A --alpha 0.1
& $py -u scripts\tools\_fmt_discover_prune_table.py

Write-Host "fill incomplete table datasets (fast-first: UWave -> SCP1 sax -> Heartbeat)"
& $py -u scripts\run_discover_prune_rank_20r1p.py --datasets fill --phase A --alpha 0.1
& $py -u scripts\tools\_fmt_discover_prune_table.py
Write-Host "paper + fill queue done"
