# Usage:
#   .\run.ps1 setup                      create the virtual env and install packages
#   .\run.ps1 test                       run the unit tests
#   .\run.ps1 embed "some text"          show an embedding
#   .\run.ps1 ask "how do I reset my password?"
#   .\run.ps1 eval                       run the retrieval evaluation
#   .\run.ps1 corpus-search              pick the arXiv papers and list their titles
#   .\run.ps1 corpus                     download, extract and chunk the papers
#   .\run.ps1 search "question"          hybrid search + reranking over the papers
#   .\run.ps1 compare "question"         top 3 from each of the 4 retrieval modes
#   .\run.ps1 answer "question"          answer from the papers (needs Ollama running)
#   .\run.ps1 golden                     build the golden question set (resumes if stopped)
#   .\run.ps1 golden quick               small set: 30 answerable + 10 near-miss questions
#   .\run.ps1 golden-review              apply your keep/drop review from review.csv
#   .\run.ps1 evaluate                   run and grade all 4 pipelines (resumes if stopped)
#   .\run.ps1 evaluate 10                trial run on the first 10 questions
#   .\run.ps1 judge-review               write a blind sheet to hand-check the judge
#   .\run.ps1 judge-agreement            compare your hand labels with the judge
param(
    [Parameter(Position = 0)][ValidateSet("setup", "test", "embed", "ask", "eval", "corpus-search", "corpus", "search", "compare", "answer", "golden", "golden-review", "evaluate", "judge-review", "judge-agreement")]
    [string]$Command = "eval",
    [Parameter(Position = 1)][string]$Text = ""
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if ($Command -eq "setup" -or -not (Test-Path $python)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    py -3 -m venv .venv
    if ($LASTEXITCODE -ne 0) { python -m venv .venv }
    & $python -m pip install --upgrade pip
    & $python -m pip install -r requirements.txt
    if ($Command -eq "setup") { Write-Host "Setup done." -ForegroundColor Green; exit 0 }
}

switch ($Command) {
    "test"  { & $python -m pytest -q tests }
    "embed" { & $python main.py embed $Text }
    "ask"   { & $python main.py ask $Text }
    "eval"  { & $python main.py eval }
    "corpus-search" { & $python main.py corpus-search }
    "corpus" { & $python main.py corpus }
    "search" { & $python main.py search $Text }
    "compare" { & $python main.py search $Text --compare }
    "answer" { & $python main.py answer $Text }
    "golden" { if ($Text -eq "quick") { & $python main.py golden --quick } else { & $python main.py golden } }
    "golden-review" { & $python main.py golden-review }
    "evaluate" { if ($Text) { & $python main.py evaluate --limit $Text } else { & $python main.py evaluate } }
    "judge-review" { & $python main.py judge-review }
    "judge-agreement" { & $python main.py judge-agreement }
}
