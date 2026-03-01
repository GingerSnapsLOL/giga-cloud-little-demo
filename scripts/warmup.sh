#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-http://localhost:8000}"

echo "[warmup] health..."
curl -s "$HOST/health" >/dev/null || true

echo "[warmup] bert..."
curl -s -X POST "$HOST/bert/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"I like these job requirements!\"}" >/dev/null || true

echo "[warmup] mistral..."
curl -s -X POST "$HOST/mistral/generate" \
  -H "Content-Type: application/json" \
  -d "{\"prompt\":\"User: Say hi in one short sentence\\nAssistant:\",\"max_new_tokens\":32,\"temperature\":0.2}" \
  >/dev/null || true

echo "[warmup] done"