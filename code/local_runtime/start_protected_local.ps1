param(
    [int]$Port = 8501,
    [string]$BindAddress = "127.0.0.1",
    [string]$LlmProvider = "",
    [string]$LlmModel = "",
    [string]$LlmEndpoint = "",
    [string]$LlmTimeoutSeconds = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$UsersFile = Join-Path $PSScriptRoot ".auth_users.json"
$SecretFile = Join-Path $PSScriptRoot ".session_secret"
$FeedbackFile = Join-Path $RepoRoot "code\streamlit-app\feedback_log.jsonl"
$ApprovedExamplesFile = Join-Path $RepoRoot "code\streamlit-app\approved_examples.jsonl"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$AppPath = Join-Path $RepoRoot "code\streamlit-app\app.py"

if (-not (Test-Path $UsersFile) -or -not (Test-Path $SecretFile)) {
    Write-Error "Protected local auth is not provisioned. Run: .\.venv\Scripts\python.exe code\local_runtime\provision_local_auth.py"
    exit 1
}

if (-not (Test-Path $ApprovedExamplesFile)) {
    New-Item -ItemType File -Path $ApprovedExamplesFile -Force | Out-Null
}

$env:NEXAQUERY_MODE = "LOCAL"
$env:NEXAQUERY_EXECUTION_MODE = "LOCAL"
$env:NEXAQUERY_AUTH_REQUIRED = "true"
$env:NEXAQUERY_AUTH_USERS_FILE = $UsersFile
$env:NEXAQUERY_FEEDBACK_PATH = $FeedbackFile
$env:NEXAQUERY_APPROVED_EXAMPLES_PATH = $ApprovedExamplesFile
$env:NEXAQUERY_SESSION_SECRET = (Get-Content -Raw -Encoding UTF8 $SecretFile).Trim()

if ($LlmProvider) { $env:NEXAQUERY_LOCAL_LLM_PROVIDER = $LlmProvider }
elseif (-not $env:NEXAQUERY_LOCAL_LLM_PROVIDER) { $env:NEXAQUERY_LOCAL_LLM_PROVIDER = "extractive" }

if ($LlmModel) { $env:NEXAQUERY_LOCAL_LLM_MODEL = $LlmModel }
elseif (-not $env:NEXAQUERY_LOCAL_LLM_MODEL) { $env:NEXAQUERY_LOCAL_LLM_MODEL = "qwen3.5:0.8b" }

if ($LlmEndpoint) { $env:NEXAQUERY_LOCAL_LLM_ENDPOINT = $LlmEndpoint }
elseif (-not $env:NEXAQUERY_LOCAL_LLM_ENDPOINT) { $env:NEXAQUERY_LOCAL_LLM_ENDPOINT = "http://127.0.0.1:11434" }

if ($LlmTimeoutSeconds) { $env:NEXAQUERY_LOCAL_LLM_TIMEOUT_SECONDS = $LlmTimeoutSeconds }
elseif (-not $env:NEXAQUERY_LOCAL_LLM_TIMEOUT_SECONDS) { $env:NEXAQUERY_LOCAL_LLM_TIMEOUT_SECONDS = "45" }

if (-not $env:NEXAQUERY_SESSION_SECRET -or $env:NEXAQUERY_SESSION_SECRET.Length -lt 32) {
    Write-Error "Invalid session secret file. Re-run provision_local_auth.py."
    exit 1
}

if ($BindAddress -notin @("127.0.0.1", "localhost", "::1")) {
    Write-Warning "Binding protected local UI to non-loopback address '$BindAddress'. Do not expose directly without HTTPS reverse proxy."
}

Push-Location $RepoRoot
try {
    & $VenvPython -m streamlit run $AppPath --server.headless true --server.address $BindAddress --server.port $Port
} finally {
    Pop-Location
}
