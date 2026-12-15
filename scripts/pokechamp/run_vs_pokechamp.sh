#!/usr/bin/env bash
#Runs a PokeBot vs PokeChamp match (bash): starts PokeChamp's side
#(serve_pokechamp.py, in PokeChamp's own uv environment, in the background)
#and waits until it is logged in, then runs our side (vs_pokechamp.py) here.
#PokeChamp's side is restarted if it crashes, and stopped when ours finishes.
#Needs: the Showdown server on --port (default 8002) and Ollama running with --model.
#It never starts or stops a Showdown server. Run from the repo root:
#    ./scripts/pokechamp/run_vs_pokechamp.sh --checkpoint models/bc/bc-best/best.pt --agent-name bc --n 100 --until 21:30
#Rerun the same command to resume. Keep in sync with run_vs_pokechamp.ps1.

set -euo pipefail  #stop at the first command that fails

#Arguments (same defaults as the .ps1)
CHECKPOINT=""                  #our model, e.g. models/bc/bc-best/best.pt (required)
AGENT_NAME=""                  #results go to <out-dir>/<agent-name>.jsonl (required)
N=100                          #target battles in the results file, counting earlier runs (default: 100)
UNTIL=""                       #start no new battle after this local time HH:MM (default: none)
PORT=8002                      #Showdown server port (default: 8002, PokeChamp's)
MODEL="llama3.1:8b"            #Ollama model for PokeChamp (default: llama3.1:8b)
OUT_DIR="results/pokechamp"    #results folder (default: results/pokechamp)
while [ $# -gt 0 ]; do
    case "$1" in
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --agent-name) AGENT_NAME="$2"; shift 2 ;;
        --n) N="$2"; shift 2 ;;
        --until) UNTIL="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done
if [ -z "$CHECKPOINT" ] || [ -z "$AGENT_NAME" ]; then
    echo "--checkpoint and --agent-name are required" >&2
    exit 1
fi

#Paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
POKECHAMP_DIR="$(cd "$REPO_ROOT/.." && pwd)/pokechamp"
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then PYTHON="$REPO_ROOT/.venv/bin/python"; else PYTHON="$REPO_ROOT/.venv/Scripts/python.exe"; fi
SERVE="$SCRIPT_DIR/serve_pokechamp.py"
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$REPO_ROOT/$OUT_DIR" ;; esac
SERVE_OUT="$OUT_DIR/serve/$AGENT_NAME.jsonl"
SERVE_LOG="$OUT_DIR/logs/$AGENT_NAME-serve.log"  #PokeChamp's console output, appended (git-ignored)
STATE_DIR="$REPO_ROOT/checkpoints/pokechamp/$AGENT_NAME"  #the ready file (git-ignored)

#Checks before starting anything
[ -x "$PYTHON" ] || { echo "No .venv at $REPO_ROOT; see 'Setup' in README.md." >&2; exit 1; }
[ -f "$POKECHAMP_DIR/pokechamp/llm_player.py" ] || {
    echo "No PokeChamp checkout at $POKECHAMP_DIR; see scripts/pokechamp/README.md (setup)." >&2; exit 1; }
"$PYTHON" -c "import socket,sys; socket.create_connection(('localhost', int(sys.argv[1])), 3)" "$PORT" 2>/dev/null || {
    echo "No Showdown server on localhost:$PORT. Start it in its own terminal: ./scripts/start_server.sh $PORT" >&2; exit 1; }
TAGS="$(curl -fsS --max-time 10 http://localhost:11434/api/tags)" || {
    echo "Ollama isn't answering on localhost:11434. Start Ollama and try again." >&2; exit 1; }
echo "$TAGS" | "$PYTHON" -c "import json,sys; m=sys.argv[1]; sys.exit(0 if any(x['name'] in (m, m + ':latest') for x in json.load(sys.stdin)['models']) else 1)" "$MODEL" || {
    echo "Ollama has no model $MODEL. Run: ollama pull $MODEL" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is not installed or not on PATH; see scripts/pokechamp/README.md (setup)." >&2; exit 1; }

#Fresh usernames each run, so a battle left over from a crashed run can't block this one
SUFFIX="$(printf '%04x' $((RANDOM % 65536)))"
PC_USER="PChamp-$SUFFIX"
BOT_USER="PokeBot-$SUFFIX"
READY_FILE="$STATE_DIR/$PC_USER.ready"
mkdir -p "$STATE_DIR" "$(dirname "$SERVE_OUT")" "$(dirname "$SERVE_LOG")"

#Both sides print non-ASCII text (PokeChamp's banners), also into redirected files
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
export PYTHONUNBUFFERED=1  #so the log is current if PokeChamp hangs

#Starts PokeChamp's side in the background, its stdout and stderr appended to $SERVE_LOG
start_serve() {
    local stamp
    stamp="$(date "+%Y-%m-%d %H:%M:%S")"
    echo "===== $stamp serve_pokechamp.py started as $PC_USER vs $BOT_USER ($MODEL) =====" >>"$SERVE_LOG"
    echo "Starting PokeChamp ($MODEL) as $PC_USER; its output is appended to $SERVE_LOG"
    (cd "$REPO_ROOT" && exec uv run --project "$POKECHAMP_DIR" python "$SERVE" \
        --model "$MODEL" --username "$PC_USER" --opponent "$BOT_USER" --n "$N" --port "$PORT" \
        --out "$SERVE_OUT" --ready-file "$READY_FILE" \
        >>"$SERVE_LOG" 2>&1) &
    SERVE_PID=$!
}

SERVE_PID=""
OURS_PID=""
cleanup() {
    for pid in "$OURS_PID" "$SERVE_PID"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then pkill -P "$pid" 2>/dev/null || true; kill "$pid" 2>/dev/null || true; fi
    done
    rm -f "$READY_FILE"
}
trap cleanup EXIT

#1. PokeChamp's side, then wait until it's logged in (loading takes up to a minute)
start_serve
DEADLINE=$((SECONDS + 300))
while [ ! -f "$READY_FILE" ]; do
    kill -0 "$SERVE_PID" 2>/dev/null || { echo "PokeChamp's side exited while starting; see $SERVE_LOG." >&2; exit 1; }
    [ $SECONDS -lt $DEADLINE ] || { echo "PokeChamp's side didn't log in within 5 minutes; see $SERVE_LOG." >&2; exit 1; }
    sleep 2
done
echo "PokeChamp is logged in."

#2. Our side; PokeChamp's side is restarted if it dies meanwhile
OURS_ARGS=(scripts/vs_pokechamp.py --checkpoint "$CHECKPOINT" --agent-name "$AGENT_NAME"
    --pokechamp-user "$PC_USER" --username "$BOT_USER" --n "$N" --port "$PORT" --model "$MODEL"
    --out-dir "$OUT_DIR" --pokechamp-log "$SERVE_OUT")
[ -z "$UNTIL" ] || OURS_ARGS+=(--until "$UNTIL")
(cd "$REPO_ROOT" && exec "$PYTHON" "${OURS_ARGS[@]}") &
OURS_PID=$!
while kill -0 "$OURS_PID" 2>/dev/null; do
    if [ -n "$SERVE_PID" ] && ! kill -0 "$SERVE_PID" 2>/dev/null; then
        SERVE_CODE=0
        wait "$SERVE_PID" || SERVE_CODE=$?
        SERVE_PID=""  #reaped; a clean exit (code 0, all --n accepted) isn't restarted
        if [ "$SERVE_CODE" -ne 0 ]; then
            echo "PokeChamp's side exited (code $SERVE_CODE); restarting it in 15 s."
            sleep 15
            rm -f "$READY_FILE"
            start_serve
        fi
    fi
    sleep 5
done
OURS_CODE=0
wait "$OURS_PID" || OURS_CODE=$?
echo "Our side finished (exit code $OURS_CODE). Results: $OUT_DIR/$AGENT_NAME.jsonl"
