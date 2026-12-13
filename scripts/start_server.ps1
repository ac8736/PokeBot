#Sets up and starts a local Pokémon Showdown server for PokeBot (Windows PowerShell).
#Needs Node.js (https://nodejs.org) and git. Works from any directory:
#    .\scripts\start_server.ps1          (port 8000)
#    .\scripts\start_server.ps1 8001     (a second server, in another window)
#Keep in sync with start_server.sh.

param([int]$Port = 8000)  #port to listen on (default: 8000)

$ErrorActionPreference = "Stop"  #stop at the first command that fails

#Pinned Showdown commit, so every machine plays by the same rules and data.
#Change it here and in start_server.sh together
$ShowdownCommit = "e5d26285a"

#Paths
#The server lives in pokemon-showdown\ at the repo root (git-ignored).
#$PSScriptRoot is this script's folder, so this works from any directory
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ServerDir = Join-Path $RepoRoot "pokemon-showdown"
$InstallStamp = Join-Path $ServerDir "node_modules\.pokebot-lock-hash"  #package-lock.json hash of the last npm install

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

Set-Location $ServerDir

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

#5. Save every battle's log (logs\<month>\<format>\<day>\<battle>.log.json),
#which scripts\test_parity.py replays. Runs every start, so older configs get it too
(Get-Content "config\config.js") -replace '^exports\.logchallenges = false;', 'exports.logchallenges = true;' |
    Set-Content "config\config.js"

#6. Start the server locally on $Port. --no-security turns off login and
#rate limits so local bots can battle freely
node pokemon-showdown start --no-security $Port
