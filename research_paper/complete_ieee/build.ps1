param([string]$TexBin = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($TexBin) { $env:PATH = $TexBin + [IO.Path]::PathSeparator + $env:PATH }
$paper = 'RoadVision_Research_Paper'
& pdflatex -interaction=nonstopmode -halt-on-error "$paper.tex"
if ($LASTEXITCODE -ne 0) { throw 'Initial LaTeX pass failed.' }
& bibtex $paper
if ($LASTEXITCODE -ne 0) { throw 'BibTeX failed.' }
1..2 | ForEach-Object {
    & pdflatex -interaction=nonstopmode -halt-on-error "$paper.tex"
    if ($LASTEXITCODE -ne 0) { throw 'Final LaTeX pass failed.' }
}
