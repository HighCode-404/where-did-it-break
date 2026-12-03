#!/bin/sh
# Serves on your network so a phone on the same Wi-Fi can open it.
cd "$(dirname "$0")"
[ -f .env ] || cp .env.example .env
echo "Phone: http://$(ipconfig getifaddr en0 2>/dev/null || echo YOUR-LAPTOP-IP):8000"
exec .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file .env
