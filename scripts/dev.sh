#!/usr/bin/env bash
# ── RaqBlitz Dev Server ─────────────────────────────────────────────────────
# Starts FastAPI, Webhook, and ngrok in one shot.
# Usage: ./scripts/dev.sh
# Stop:  Ctrl+C (kills all three)
# ────────────────────────────────────────────────────────────────────────────

set -e

FLASK_PORT=8000
WEBHOOK_PORT=8001

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Move to project root (parent of scripts/)
cd "$(dirname "$0")/.."

echo -e "${CYAN}========================================${NC}"
echo -e "${CYAN}  RaqBlitz Dev Server${NC}"
echo -e "${CYAN}========================================${NC}"
echo ""

# Track child PIDs so we can clean up on exit
PIDS=()

cleanup() {
    echo ""
    echo -e "${YELLOW}Shutting down...${NC}"
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null
    echo -e "${GREEN}All services stopped.${NC}"
    exit 0
}

trap cleanup SIGINT SIGTERM

# 1. FastAPI server
echo -e "${GREEN}[1/3]${NC} Starting FastAPI server on port ${FLASK_PORT}..."
python -m uvicorn flask_app.app:app --reload --port "$FLASK_PORT" &
PIDS+=($!)

# 2. Webhook server
echo -e "${GREEN}[2/3]${NC} Starting Webhook server on port ${WEBHOOK_PORT}..."
python -m uvicorn whatsapp.webhook:app --reload --port "$WEBHOOK_PORT" &
PIDS+=($!)

# Give servers a moment to start
sleep 2

# 3. ngrok tunnel
echo -e "${GREEN}[3/3]${NC} Starting ngrok tunnel to port ${WEBHOOK_PORT}..."
ngrok http "$WEBHOOK_PORT" --log=stdout &
PIDS+=($!)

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
