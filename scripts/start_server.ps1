#Sets up and starts a local Pokémon Showdown server for PokeBot (Windows PowerShell).
#Needs Node.js (https://nodejs.org) and git. Works from any directory:
#    .\scripts\start_server.ps1               (port 8000)
#    .\scripts\start_server.ps1 8001          (a second server, in another window)
#    .\scripts\start_server.ps1 -SetupOnly    (clone, pin, install and configure, but don't start)
#    .\scripts\start_server.ps1 8003 -PrintLogsDir  (print the port's logs folder and exit; changes nothing)
#Every server shares pokemon-showdown\, so one on a port other than 8000 keeps
#its logs (lastbattle.txt, battle logs, chat logs) and REPL sockets in
#logs\port-<port>\ instead of logs\, or servers running at once would race on
#the same files. Port 8000 keeps logs\, which scripts\test_parity.py reads.
#The pinned Showdown can't move the rest, so every server still shares config\
#(read only, except chat-plugins\spotlights.json at midnight and seasons.json
#hourly: a harmless CRASH line at worst) and logs\errors.txt (append only).
#Start servers one at a time: wait for "now listening" before the next.
#Anything that starts servers (overnight.py too) runs this script with the port.
#Keep in sync with start_server.sh.

param(
    [int]$Port = 8000,   #port to listen on (default: 8000)
    [switch]$SetupOnly,     #set up without starting a server (default: off)
    [switch]$PrintLogsDir   #print the port's logs folder and exit, changing nothing (default: off)
)

$ErrorActionPreference = "Stop"  #stop at the first command that fails

#Pinned Showdown commit, so every machine plays by the same rules and data.
#Change it here and in start_server.sh together
$ShowdownCommit = "e5d26285a"

#Constants
$DefaultPort = 8000  #the session server; keeps the shared logs\ folder
$LogsDirVar = "POKEBOT_SHOWDOWN_LOGSDIR"  #per-port logs folder, read by the line below in config\config.js
#One line, so it's easy to find and never added twice. Change it here and in start_server.sh together
$LogsDirLine = "if (process.env.$LogsDirVar) { exports.logsdir = process.env.$LogsDirVar; " +
    "exports.replsocketprefix = process.env.$LogsDirVar + '/repl/'; } //PokeBot: per-port logs (scripts/start_server)"

#Paths
#The server lives in pokemon-showdown\ at the repo root (git-ignored).
#$PSScriptRoot is this script's folder, so this works from any directory
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ServerDir = Join-Path $RepoRoot "pokemon-showdown"
$InstallStamp = Join-Path $ServerDir "node_modules\.pokebot-lock-hash"  #package-lock.json hash of the last npm install

#Logs folder: logs\ for port 8000, logs\port-<port>\ for any other port.
#scripts\check_all.py (server_ports_isolated) reads it with -PrintLogsDir
if ($Port -eq $DefaultPort) {
    $LogsDir = Join-Path $ServerDir "logs"
} else {
    $LogsDir = Join-Path $ServerDir "logs\port-$Port"
}
if ($PrintLogsDir) {
    Write-Output $LogsDir
    exit 0
}

#Fail early with a clear message, since the server is a Node.js app
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js is not installed. Install from https://nodejs.org and try again."
}

#Runs git, returning its exit code. Windows PowerShell 5 turns a native
#command's stderr into errors under "Stop", so it's relaxed for the call
function Invoke-Git {
    $ErrorActionPreference = "Continue"
    git @args 2>$null | Out-Null
    return $LASTEXITCODE
}

#1. Clone the official Showdown server (first run only)
if (-not (Test-Path $ServerDir)) {
    git clone https://github.com/smogon/pokemon-showdown.git $ServerDir
    if ($LASTEXITCODE -ne 0) { Write-Error "git clone failed." }
}

Push-Location $ServerDir  #Pop-Location for -SetupOnly, so the caller keeps its folder

#2. Check out the pinned commit, fetching first if this clone doesn't have it
if ((Invoke-Git cat-file -e "$ShowdownCommit^{commit}") -ne 0) {
    git fetch origin
    if ($LASTEXITCODE -ne 0) { Write-Error "git fetch failed." }
}
$Head = (git rev-parse HEAD)
$Pinned = (git rev-parse "$ShowdownCommit^{commit}")
if ($Head -ne $Pinned) {
    Write-Host "Checking out Showdown commit $ShowdownCommit"
    if ((Invoke-Git -c advice.detachedHead=false checkout --quiet $ShowdownCommit) -ne 0) {
        Write-Error "git checkout $ShowdownCommit failed. Local changes in pokemon-showdown\? See 'git status' there."
    }
}

#3. Install the server's Node dependencies when they're missing or
#package-lock.json changed since the last install. The stamp is only written
#after an install finishes, so an interrupted or unstamped one reruns
$LockNow = (git hash-object package-lock.json)
$Installed = ""
if (Test-Path $InstallStamp) { $Installed = (Get-Content $InstallStamp -Raw).Trim() }
if (-not (Test-Path "node_modules") -or $Installed -ne $LockNow) {
    npm install
    if ($LASTEXITCODE -ne 0) { Write-Error "npm install failed." }
    Set-Content -Path $InstallStamp -Value $LockNow -Encoding ascii
}

#4. Create the server config from the example (first run only)
if (-not (Test-Path "config\config.js")) {
    Copy-Item "config\config-example.js" "config\config.js"
}

#5. Configure, every start, so older configs get it too: save every battle's
#log (logs\<month>\<format>\<day>\<battle>.log.json), which scripts\test_parity.py
#replays, and read the per-port logs folder from $LogsDirVar. Running servers
#reload config.js whenever it changes, so it's only written when it would change
$Config = @(Get-Content "config\config.js")
$Wanted = @($Config -replace '^exports\.logchallenges = false;', 'exports.logchallenges = true;')
if ($Wanted -notcontains $LogsDirLine) { $Wanted += $LogsDirLine }
if (($Wanted -join "`n") -ne ($Config -join "`n")) {
    Set-Content "config\config.js" $Wanted
}

if ($SetupOnly) {
    Write-Host "Showdown is set up (commit $ShowdownCommit); not starting a server (-SetupOnly)."
    Pop-Location
    exit 0
}

#6. Point Showdown at the logs folder ($LogsDir, above), creating the
#subfolders Showdown expects in a logs folder
if ($Port -eq $DefaultPort) {
    Remove-Item "Env:$LogsDirVar" -ErrorAction SilentlyContinue
} else {
    foreach ($Sub in "chat", "modlog", "repl", "tickets") {
        New-Item -ItemType Directory -Force (Join-Path $LogsDir $Sub) | Out-Null
    }
    Set-Item "Env:$LogsDirVar" $LogsDir
}
Write-Host "Logs: $LogsDir"

#7. Start the server locally on $Port. --no-security turns off login and
#rate limits so local bots can battle freely
node pokemon-showdown start --no-security $Port
