param(
    [string]$ApiBase = "http://localhost:8000",
    [string]$StudentId = "aluno_01",
    [string]$CourseId = "python-poo",
    [string]$Question = "O que eh um objeto em python?"
)

$ErrorActionPreference = "Stop"

function Invoke-JsonRequest {
    param(
        [Parameter(Mandatory = $true)]
        [ValidateSet("GET", "POST")]
        [string]$Method,

        [Parameter(Mandatory = $true)]
        [string]$Url,

        [string]$Body
    )

    if ($Method -eq "GET") {
        $response = Invoke-WebRequest -UseBasicParsing -Method Get -Uri $Url
    }
    else {
        if ($Body) {
            $response = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $Url -ContentType "application/json" -Body $Body
        }
        else {
            $response = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $Url
        }
    }

    return $response.Content | ConvertFrom-Json
}

try {
    Write-Host "[1/3] Testando /health..." -ForegroundColor Cyan
    $health = Invoke-JsonRequest -Method GET -Url "$ApiBase/health"
    if ($health.status -ne "ok") {
        throw "Resposta inesperada em /health: $($health | ConvertTo-Json -Depth 5)"
    }
    Write-Host "  OK -> status=$($health.status), environment=$($health.environment)" -ForegroundColor Green

    Write-Host "[2/3] Testando /rag/index..." -ForegroundColor Cyan
    $indexResult = Invoke-JsonRequest -Method POST -Url "$ApiBase/rag/index"
    if ($null -eq $indexResult.indexed_files -or $null -eq $indexResult.skipped_files -or $null -eq $indexResult.total_chunks) {
        throw "Resposta inesperada em /rag/index: $($indexResult | ConvertTo-Json -Depth 5)"
    }
    Write-Host "  OK -> indexed_files=$($indexResult.indexed_files), skipped_files=$($indexResult.skipped_files), total_chunks=$($indexResult.total_chunks)" -ForegroundColor Green

    Write-Host "[3/3] Testando /chat..." -ForegroundColor Cyan
    $chatBody = @{
        student_id = $StudentId
        question = $Question
        course_id = $CourseId
    } | ConvertTo-Json

    $chatResult = Invoke-JsonRequest -Method POST -Url "$ApiBase/chat" -Body $chatBody

    if ($null -eq $chatResult.response -or $null -eq $chatResult.context_used -or $null -eq $chatResult.timestamp) {
        throw "Resposta inesperada em /chat: $($chatResult | ConvertTo-Json -Depth 8)"
    }

    $contextCount = @($chatResult.context_used).Count
    Write-Host "  OK -> context_used=$contextCount chunks, timestamp=$($chatResult.timestamp)" -ForegroundColor Green

    Write-Host "" 
    Write-Host "Smoke test concluido com sucesso." -ForegroundColor Green
    Write-Host "Resumo final:" -ForegroundColor Cyan
    $summary = [ordered]@{
        health = $health
        index = $indexResult
        chat = [ordered]@{
            response_preview = ($chatResult.response.ToString().Substring(0, [Math]::Min(200, $chatResult.response.ToString().Length)))
            context_count = $contextCount
            timestamp = $chatResult.timestamp
        }
    }
    $summary | ConvertTo-Json -Depth 8
}
catch {
    Write-Host "" 
    Write-Host "Smoke test falhou." -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
