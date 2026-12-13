#!/usr/bin/env bash
#Sets up and starts a local Pokémon Showdown server for PokeBot (Mac/Linux).
#Needs Node.js (https://nodejs.org) and git. Works from any directory:
#    bash scripts/start_server.sh               (port 8000)
#    bash scripts/start_server.sh 8001          (a second server, in another terminal)
#    bash scripts/start_server.sh --setup-only  (clone, pin, install and configure, but don't start)
#Every server shares pokemon-showdown/, so one on a port other than 8000 keeps
#its logs (lastbattle.txt, battle logs, errors.txt) and REPL sockets in
#logs/port-<port>/ instead of logs/, or servers running at once would race on
#the same files. Port 8000 keeps logs/, which scripts/test_parity.py reads.
#Start servers one at a time: wait for "now listening" before the next.
#Keep in sync with start_server.ps1.

set -e  #stop at the first command that fails

PORT=8000         #port to listen on (default: 8000)
SETUP_ONLY=false  #set up without starting a server (default: off)
for ARG in "$@"; do
    if [ "$ARG" = "--setup-only" ]; then SETUP_ONLY=true; else PORT="$ARG"; fi
done

#Pinned Showdown commit, so every machine plays by the same rules and data.
#Change it here and in start_server.ps1 together
SHOWDOWN_COMMIT="e5d26285a"

#Constants
DEFAULT_PORT=8000  #the session server; keeps the shared logs/ folder
LOGS_DIR_VAR="POKEBOT_SHOWDOWN_LOGSDIR"  #per-port logs folder, read by the line below in config/config.js
#One line, so it's easy to find and never added twice. Change it here and in start_server.ps1 together
LOGS_DIR_LINE="if (process.env.$LOGS_DIR_VAR) { exports.logsdir = process.env.$LOGS_DIR_VAR; \
exports.replsocketprefix = process.env.$LOGS_DIR_VAR + '/repl/'; } //PokeBot: per-port logs (scripts/start_server)"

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

#5. Configure, every start, so older configs get it too: save every battle's
#log (logs/<month>/<format>/<day>/<battle>.log.json), which scripts/test_parity.py
#replays, and read the per-port logs folder from $LOGS_DIR_VAR. Running servers
#reload config.js whenever it changes, so it's only written when it would change
if grep -q '^exports\.logchallenges = false;' config/config.js; then
    perl -pi -e 's/^exports\.logchallenges = false;/exports.logchallenges = true;/' config/config.js
fi
if ! grep -qF "$LOGS_DIR_LINE" config/config.js; then  #-F substring: tolerates CRLF line ends
    printf '%s\n' "$LOGS_DIR_LINE" >> config/config.js
fi

if [ "$SETUP_ONLY" = true ]; then
    echo "Showdown is set up (commit $SHOWDOWN_COMMIT); not starting a server (--setup-only)."
    exit 0
fi

#6. Logs folder: logs/ for port 8000, logs/port-<port>/ for any other port, with
#the subfolders Showdown expects in a logs folder
if [ "$PORT" = "$DEFAULT_PORT" ]; then
    unset "$LOGS_DIR_VAR"
    LOGS_DIR="$SERVER_DIR/logs"
else
    LOGS_DIR="$SERVER_DIR/logs/port-$PORT"
    for SUB in chat modlog repl tickets; do
        mkdir -p "$LOGS_DIR/$SUB"
    done
    export "$LOGS_DIR_VAR=$LOGS_DIR"
fi
echo "Logs: $LOGS_DIR"

#7. Start the server locally on $PORT. --no-security turns off login and
#rate limits so local bots can battle freely
node pokemon-showdown start --no-security "$PORT"
