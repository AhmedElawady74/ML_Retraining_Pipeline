param(
    [string]$NoDriftRun = 'demo_no_drift',
    [string]$DriftRun = 'demo_drift'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$draftDir = Join-Path $projectRoot ('.tools/presentation-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path $draftDir -Force)
$draft = Join-Path $draftDir 'draft.pptx'
$validated = Join-Path $draftDir 'validated.pptx'
$destination = Join-Path $projectRoot 'DZ5_Presentation_RU.pptx'

node (Join-Path $PSScriptRoot 'build.mjs') $NoDriftRun $DriftRun $draft
if ($LASTEXITCODE -ne 0) { throw 'Report and slide generation failed.' }

# Native re-save gives the interchange deck a package layout that PowerPoint 2010 also accepts.
$powerPoint = New-Object -ComObject PowerPoint.Application
try {
    $presentation = $powerPoint.Presentations.Open2007($draft, -1, 0, 0, -1)
    try { $presentation.SaveCopyAs($validated, 24) }
    finally { $presentation.Close() }

    $presentation = $powerPoint.Presentations.Open2007($validated, -1, 0, 0, 0)
    try {
        if ($presentation.Slides.Count -ne 8) { throw 'The verified presentation must have eight slides.' }
    }
    finally { $presentation.Close() }
}
finally { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint) }

Move-Item -LiteralPath $validated -Destination $destination -Force
Write-Output $destination
