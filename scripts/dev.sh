#!/usr/bin/env bash
# ── DashBot Dev Server ──────────────────────────────────────────────────────
# Starts FastAPI, Webhook, and ngrok in one shot.
# Usage: ./scripts/dev.sh
# Stop:  Ctrl+C (kills all three)
# ────────────────────────────────────────────────────────────────────────────

set -e

FLASK_PORT=8000
WEBHOOK_PORT=8001
CONDA_ENV_NAME="datathon"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

if ! command -v conda >/dev/null 2>&1; then
    echo -e "${RED}Error: conda not found in PATH.${NC}"
    exit 1
fi

CONDA_BIN="$(command -v conda)"

if ! "$CONDA_BIN" env list | grep -E "^[[:space:]]*${CONDA_ENV_NAME}[[:space:]]" >/dev/null 2>&1; then
    echo -e "${RED}Error: conda environment '${CONDA_ENV_NAME}' not found.${NC}"
    exit 1
fi

run_in_datathon() {
    "$CONDA_BIN" run -n "$CONDA_ENV_NAME" --no-capture-output "$@"
}

if ! command -v ngrok >/dev/null 2>&1; then
    echo -e "${RED}Error: ngrok not found in PATH.${NC}"
    exit 1
fi

# Move to project root (parent of scripts/)
cd "$(dirname "$0")/.."

echo -e "${CYAN}========================================${NC}"
echo -e "${CYAN}  DashBot Dev Server${NC}"
echo -e "${CYAN}========================================${NC}"
echo -e "${CYAN}  Conda Env: ${CONDA_ENV_NAME}${NC}"
echo ""

# Track child PIDs so we can clean up on exit
PIDS=()

cleanup() {
    local exit_code="${1:-0}"
    echo ""
    echo -e "${YELLOW}Shutting down...${NC}"
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null
    echo -e "${GREEN}All services stopped.${NC}"
    exit "$exit_code"
}

trap 'cleanup 0' SIGINT SIGTERM

ensure_port_free() {
    local port="$1"
    local service_name="$2"
    if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
        echo -e "${RED}Error: ${service_name} port ${port} is already in use.${NC}"
        echo -e "${YELLOW}Tip: stop the process using that port and run ./scripts/dev.sh again.${NC}"
        exit 1
    fi
}

ensure_running() {
    local pid="$1"
    local service_name="$2"
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then
        echo -e "${RED}Error: ${service_name} failed to start.${NC}"
        cleanup 1
    fi
}

ensure_port_free "$FLASK_PORT" "FastAPI"
ensure_port_free "$WEBHOOK_PORT" "Webhook"

# 1. FastAPI server
echo -e "${GREEN}[1/3]${NC} Starting FastAPI server on port ${FLASK_PORT}..."
run_in_datathon python -m uvicorn flask_app.app:app --reload --port "$FLASK_PORT" &
fastapi_pid=$!
PIDS+=($fastapi_pid)
ensure_running "$fastapi_pid" "FastAPI server"

# 2. Webhook server
echo -e "${GREEN}[2/3]${NC} Starting Webhook server on port ${WEBHOOK_PORT}..."
run_in_datathon python -m uvicorn whatsapp.webhook:app --reload --port "$WEBHOOK_PORT" &
webhook_pid=$!
PIDS+=($webhook_pid)
ensure_running "$webhook_pid" "Webhook server"

# Give servers a moment to start
sleep 2

# 3. ngrok tunnel
echo -e "${GREEN}[3/3]${NC} Starting ngrok tunnel to port ${WEBHOOK_PORT}..."
ngrok http "$WEBHOOK_PORT" --log=stdout &
ngrok_pid=$!
PIDS+=($ngrok_pid)
ensure_running "$ngrok_pid" "ngrok tunnel"

sleep 3
echo ""
echo -e "${CYAN}========================================${NC}"
echo -e "${GREEN}  All services running!${NC}"
echo -e "${CYAN}========================================${NC}"
echo -e "  FastAPI:  http://localhost:${FLASK_PORT}"
echo -e "  Webhook:  http://localhost:${WEBHOOK_PORT}"
echo -e "  ngrok:    Check ngrok dashboard at http://localhost:4040"
echo -e ""
echo -e "  Logs:     src/logs/webhook.log"
echo -e "            src/logs/app.log"
echo -e ""
echo -e "${YELLOW}  Press Ctrl+C to stop all services${NC}"
echo -e "${CYAN}========================================${NC}"
echo ""

# Wait for any child to exit
wait
