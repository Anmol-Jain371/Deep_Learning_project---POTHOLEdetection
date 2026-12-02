param([string]$TexBin = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($TexBin) { $env:PATH = $TexBin + [IO.Path]::PathSeparator + $env:PATH }
$documents = @(
    @{ Source = 'main.tex'; Job = 'RoadVision_Research_Paper_Revised' },
    @{ Source = 'supplement.tex'; Job = 'RoadVision_Supplementary_Material' }
)
foreach ($document in $documents) {
    & pdflatex -interaction=nonstopmode -halt-on-error "-jobname=$($document.Job)" $document.Source
    if ($LASTEXITCODE -ne 0) { throw "Initial LaTeX pass failed: $($document.Source)" }
    & bibtex $document.Job
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed: $($document.Source)" }
    1..2 | ForEach-Object {
        & pdflatex -interaction=nonstopmode -halt-on-error "-jobname=$($document.Job)" $document.Source
        if ($LASTEXITCODE -ne 0) { throw "Final LaTeX pass failed: $($document.Source)" }
    }
}
