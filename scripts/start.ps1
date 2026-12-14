$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not (Test-Path -LiteralPath '.env')) {
        $settings = Get-Content -Raw -LiteralPath '.env.example'
        $settings = $settings -replace '(?m)^AIRFLOW_ADMIN_PASSWORD=[^\r\n]*', "AIRFLOW_ADMIN_PASSWORD=$([Guid]::NewGuid().ToString('N'))"
        $settings = $settings -replace '(?m)^AIRFLOW_SECRET_KEY=[^\r\n]*', "AIRFLOW_SECRET_KEY=$([Guid]::NewGuid().ToString('N'))$([Guid]::NewGuid().ToString('N'))"
        [IO.File]::WriteAllText((Join-Path $PWD.Path '.env'), $settings)
    }

    docker compose up -d --build --wait
    if ($LASTEXITCODE -ne 0) { throw 'Compose services did not become ready' }

    docker compose exec -T flask python -m src.baseline
    if ($LASTEXITCODE -ne 0) { throw 'Baseline bootstrap failed' }
}
finally {
    Pop-Location
}
