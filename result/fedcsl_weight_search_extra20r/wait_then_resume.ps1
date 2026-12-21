$ErrorActionPreference = "Continue"
$root = "c:\Users\lxf\Nutstore\1\我的坚果云\Golang ReStudy\论文\draw\fedcsl"
$waitLog = Join-Path $root "result\fedcsl_weight_search_extra20r\queue_resume7.log"
$runLog = Join-Path $root "result\fedcsl_weight_search_extra20r\run_resume7.log"
$py = "E:\code_tools\miniconda3\envs\CSL\python.exe"
$busyRe = "FedCSL_All\.py|run_scap_alloc_compare\.py|run_fedcsl_weight_search_extra20r\.py|run_sax_decode_compare_best\.py|run_prune_acc_best_setting\.py|run_fedcsl_vs_fedu2"

function Write-Wait([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -LiteralPath $waitLog -Value $line -Encoding utf8
}

function Get-BusyTrainers {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -and ($_.CommandLine -match $busyRe)
    })
}

Write-Wait "detached waiter restarted; yield to any GPU trainer, then resume SpokenArabicDigits"
while ($true) {
    $idleRounds = 0
    while ($idleRounds -lt 5) {
        $busy = Get-BusyTrainers
        if ($busy.Count -gt 0) {
            $idleRounds = 0
            $desc = ($busy | ForEach-Object { "$($_.ProcessId)" }) -join ","
            Write-Wait "still busy pids=$desc"
            Start-Sleep -Seconds 20
            continue
        }
        $idleRounds += 1
        Write-Wait "idle check $idleRounds/5"
        Start-Sleep -Seconds 20
    }

    Write-Wait "GPU idle for ~100s; resuming SpokenArabicDigits weight search"
    Write-Wait "estimate: 4 scale-only ~30 min, 5 joint ~50 min, total ~370 min (~6.2 h)"
    Set-Location -LiteralPath $root
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUTF8 = "1"
    & $py -u scripts\run_fedcsl_weight_search_extra20r.py --datasets SpokenArabicDigits *>&1 | Tee-Object -FilePath $runLog
    $code = $LASTEXITCODE
    Write-Wait "search exit=$code"
    if ($code -eq 0) { break }

    $busy = Get-BusyTrainers
    if ($busy.Count -gt 0) {
        Write-Wait "search interrupted while another trainer is running; waiting again"
        continue
    }
    Write-Wait "search exited non-zero and GPU looks idle; retry after idle confirmation"
}
Write-Wait "waiter done"
