#!/usr/bin/env bash
#Sets up and starts a local Pokémon Showdown server for PokeBot (Mac/Linux).
#Needs Node.js (https://nodejs.org) and git. Works from any directory:
#    bash scripts/start_server.sh          (port 8000)
#    bash scripts/start_server.sh 8001     (a second server, in another terminal)
#Keep in sync with start_server.ps1.

set -e  #stop at the first command that fails

PORT="${1:-8000}"  #port to listen on (default: 8000)

#Pinned Showdown commit, so every machine plays by the same rules and data.
#Change it here and in start_server.ps1 together
SHOWDOWN_COMMIT="e5d26285a"

#Paths
#The server lives in pokemon-showdown/ at the repo root (git-ignored)
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_DIR="$REPO_ROOT/pokemon-showdown"
INSTALL_STAMP="$SERVER_DIR/node_modules/.pokebot-lock-hash"  #package-lock.json hash of the last npm install

#Fail early with a clear message, since the server is a Node.js app
if ! command -v node > /dev/null; then
    echo "Error: Node.js is not installed. Install from https://nodejs.org and try again."
    exit 1
fi

#1. Clone the official Showdown server (first run only)
if [ ! -d "$SERVER_DIR" ]; then
    git clone https://github.com/smogon/pokemon-showdown.git "$SERVER_DIR"
fi

cd "$SERVER_DIR"

#2. Check out the pinned commit, fetching first if this clone doesn't have it
if ! git cat-file -e "$SHOWDOWN_COMMIT^{commit}" 2> /dev/null; then
    git fetch origin
fi
if [ "$(git rev-parse HEAD)" != "$(git rev-parse "$SHOWDOWN_COMMIT^{commit}")" ]; then
    echo "Checking out Showdown commit $SHOWDOWN_COMMIT"
    if ! git -c advice.detachedHead=false checkout --quiet "$SHOWDOWN_COMMIT"; then
        echo "Error: git checkout $SHOWDOWN_COMMIT failed. Local changes in pokemon-showdown/? See 'git status' there."
        exit 1
    fi
fi

#3. Install the server's Node dependencies when they're missing or
#package-lock.json changed since the last install. The stamp is only written
#after an install finishes, so an interrupted or unstamped one reruns
LOCK_NOW="$(git hash-object package-lock.json)"
INSTALLED=""
if [ -f "$INSTALL_STAMP" ]; then
    INSTALLED="$(tr -d '[:space:]' < "$INSTALL_STAMP")"
fi
if [ ! -d node_modules ] || [ "$INSTALLED" != "$LOCK_NOW" ]; then
    npm install
    echo "$LOCK_NOW" > "$INSTALL_STAMP"
fi

#4. Create the server config from the example (first run only)
if [ ! -f config/config.js ]; then
    cp config/config-example.js config/config.js
fi

#5. Save every battle's log (logs/<month>/<format>/<day>/<battle>.log.json),
#which scripts/test_parity.py replays. Runs every start, so older configs get it too
perl -pi -e 's/^exports\.logchallenges = false;/exports.logchallenges = true;/' config/config.js

#6. Start the server locally on $PORT. --no-security turns off login and
#rate limits so local bots can battle freely
node pokemon-showdown start --no-security "$PORT"
