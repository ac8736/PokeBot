#Runs a PokeBot vs PokeChamp match (Windows PowerShell 5): starts PokeChamp's side
#(serve_pokechamp.py, in PokeChamp's own uv environment, hidden in the background)
#and waits until it is logged in, then runs our side (vs_pokechamp.py) here.
#PokeChamp's side is restarted if it crashes, and stopped when ours finishes.
#Needs: the Showdown server on -Port (default 8002) and Ollama running with -Model.
#It never starts or stops a Showdown server. Run from the repo root, in a standalone window:
#    .\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\bc\bc-best\best.pt -AgentName bc -N 100 -Until 21:30
#Rerun the same command to resume. Keep in sync with run_vs_pokechamp.sh.

param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,  #our model, e.g. models\bc\bc-best\best.pt
    [Parameter(Mandatory = $true)][string]$AgentName,   #results go to <OutDir>\<AgentName>.jsonl
    [int]$N = 100,                    #target battles in the results file, counting earlier runs (default: 100)
    [string]$Until = "",              #start no new battle after this local time HH:MM (default: none)
    [int]$Port = 8002,                #Showdown server port (default: 8002, PokeChamp's)
    [string]$Model = "llama3.1:8b",   #Ollama model for PokeChamp (default: llama3.1:8b)
    [string]$OutDir = "results\pokechamp"  #results folder (default: results\pokechamp)
)

$ErrorActionPreference = "Stop"  #stop at the first command that fails

#Paths
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$PokeChampDir = Join-Path (Split-Path -Parent $RepoRoot) "pokechamp"
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Serve = Join-Path $PSScriptRoot "serve_pokechamp.py"
if (-not [System.IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path $RepoRoot $OutDir }
$OutDir = [System.IO.Path]::GetFullPath($OutDir)
$ServeOut = Join-Path $OutDir "serve\$AgentName.jsonl"
$ServeLog = Join-Path $OutDir "logs\$AgentName-serve.log"  #PokeChamp's console output, appended (git-ignored)
$StateDir = Join-Path $RepoRoot "checkpoints\pokechamp\$AgentName"  #the ready file (git-ignored)

#Helpers
#True if something accepts connections on localhost:<port>
function Test-Port([int]$P) {
    $client = New-Object System.Net.Sockets.TcpClient
    try { $client.Connect("localhost", $P); return $true } catch { return $false } finally { $client.Close() }
}

#uv from PATH, or from winget's install folder if this window started before uv was installed
function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $found = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter uv.exe -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($found) { return $found.FullName }
    Write-Error "uv is not installed or not on PATH; see scripts\pokechamp\README.md (setup)."
}

#Starts PokeChamp's side hidden, its stdout and stderr appended to $ServeLog. cmd does the
#redirect because Start-Process can neither append nor send both streams to one file
function Start-Serve {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $serve = "`"$Uv`" run --project `"$PokeChampDir`" python `"$Serve`" --model $Model --username $PCUser " +
        "--opponent $BotUser --n $N --port $Port --out `"$ServeOut`" --ready-file `"$ReadyFile`""
    $line = "echo ===== $stamp serve_pokechamp.py started as $PCUser vs $BotUser ($Model) ====="
    Write-Host "Starting PokeChamp ($Model) as $PCUser; its output is appended to $ServeLog"
    #/s: cmd strips only the outer quotes and keeps the inner ones
    $cmdLine = "/s /c `"$line >> `"$ServeLog`" & $serve >> `"$ServeLog`" 2>&1`""
    return Start-Process -FilePath "cmd.exe" -ArgumentList $cmdLine -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
}

#Stops a process and everything it started (uv starts python)
function Stop-Tree($Proc) {
    if ($Proc -and -not $Proc.HasExited) { taskkill /PID $Proc.Id /T /F 2>$null | Out-Null }
}

#Checks before starting anything
if (-not (Test-Path $Python)) { Write-Error "No .venv at $RepoRoot; see 'Setup' in README.md." }
if (-not (Test-Path (Join-Path $PokeChampDir "pokechamp\llm_player.py"))) {
    Write-Error "No PokeChamp checkout at $PokeChampDir; see scripts\pokechamp\README.md (setup)."
}
if (-not (Test-Port $Port)) {
    Write-Error "No Showdown server on localhost:$Port. Start it in its own window: .\scripts\start_server.ps1 $Port"
}
try {
    $tags = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 10
} catch {
    Write-Error "Ollama isn't answering on localhost:11434. Start Ollama (Start menu) and try again."
}
if (-not ($tags.models | Where-Object { $_.name -eq $Model -or $_.name -eq "$Model`:latest" })) {
    Write-Error "Ollama has no model $Model. Run: ollama pull $Model"
}
$Uv = Find-Uv

#Fresh usernames each run, so a battle left over from a crashed run can't block this one
$Suffix = -join ((1..4) | ForEach-Object { "{0:x}" -f (Get-Random -Maximum 16) })
$PCUser = "PChamp-$Suffix"
$BotUser = "PokeBot-$Suffix"
$ReadyFile = Join-Path $StateDir "$PCUser.ready"
New-Item -ItemType Directory -Force $StateDir, (Split-Path -Parent $ServeOut), (Split-Path -Parent $ServeLog) | Out-Null

#Both sides print non-ASCII text (PokeChamp's banners), also into redirected files
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"  #so the log is current if PokeChamp hangs

$serveProc = $null
$ours = $null
try {
    #1. PokeChamp's side, then wait until it's logged in (loading takes up to a minute)
    $serveProc = Start-Serve
    $deadline = (Get-Date).AddMinutes(5)
    while (-not (Test-Path $ReadyFile)) {
        if ($serveProc.HasExited) { Write-Error "PokeChamp's side exited while starting; see $ServeLog." }
        if ((Get-Date) -gt $deadline) { Write-Error "PokeChamp's side didn't log in within 5 minutes; see $ServeLog." }
        Start-Sleep -Seconds 2
    }
    Write-Host "PokeChamp is logged in."

    #2. Our side, in this window; PokeChamp's side is restarted if it dies meanwhile
    $oursArgs = @("scripts/vs_pokechamp.py", "--checkpoint", "`"$Checkpoint`"", "--agent-name", $AgentName,
        "--pokechamp-user", $PCUser, "--username", $BotUser, "--n", $N, "--port", $Port, "--model", $Model,
        "--out-dir", "`"$OutDir`"", "--pokechamp-log", "`"$ServeOut`"")
    if ($Until -ne "") { $oursArgs += @("--until", $Until) }
    $ours = Start-Process -FilePath $Python -ArgumentList $oursArgs -WorkingDirectory $RepoRoot -NoNewWindow -PassThru
    $null = $ours.Handle  #keeps the exit code readable after it exits (Windows PowerShell 5)
    while (-not $ours.HasExited) {
        if ($serveProc.HasExited -and $serveProc.ExitCode -ne 0) {
            Write-Host "PokeChamp's side exited (code $($serveProc.ExitCode)); restarting it in 15 s."
            Start-Sleep -Seconds 15
            Remove-Item $ReadyFile -ErrorAction SilentlyContinue
            $serveProc = Start-Serve
        }
        Start-Sleep -Seconds 5
    }
    $ours.WaitForExit()
    Write-Host "Our side finished (exit code $($ours.ExitCode)). Results: $OutDir\$AgentName.jsonl"
} finally {
    Stop-Tree $ours
    Stop-Tree $serveProc
    Remove-Item $ReadyFile -ErrorAction SilentlyContinue
}
