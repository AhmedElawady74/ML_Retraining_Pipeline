param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('no_drift', 'drift')]
    [string]$Scenario,

    [Parameter(Position = 1)]
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$RunId = "demo_$($Scenario)_$(Get-Date -Format yyyyMMdd_HHmmss)"
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    @'
import json
import subprocess
import sys

scenario, run_id = sys.argv[1:]
subprocess.run(
    ["airflow", "dags", "trigger", "ml_retraining_pipeline",
     "--run-id", run_id, "--conf", json.dumps({"scenario": scenario})],
    check=True,
)
'@ | docker compose exec -T airflow-scheduler python - $Scenario $RunId
    if ($LASTEXITCODE -ne 0) { throw "Airflow could not trigger $RunId" }
}
finally {
    Pop-Location
}
