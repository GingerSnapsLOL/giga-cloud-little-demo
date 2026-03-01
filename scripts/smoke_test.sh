#!/usr/bin/env bash
# Smoke test: health + basic inference + print prompt/response + optional latency summary

BASE_URL="${BASE_URL:-http://localhost:8000}"
LAT_FILE="${LAT_FILE:-artifacts/service_latency.json}"

set -euo pipefail

# Helper: pretty print JSON or raw
pp_json() {
  python - <<'PY' 2>/dev/null || cat
import json,sys
try:
    print(json.dumps(json.load(sys.stdin), indent=2, ensure_ascii=False))
except Exception:
    sys.stdin.seek(0)
    print(sys.stdin.read())
PY
}

post_json () {
  local url="$1"
  local payload="$2"

  # -sS: silent but show errors
  # -f : fail on non-2xx
  # --retry: in case the service/model is still warming up
  local resp
  resp=$(curl -sS -f --retry 3 --retry-delay 1 \
    -H "Content-Type: application/json" \
    -X POST "$url" \
    -d "$payload")

  # sanity: make sure it's JSON
  python - <<'PY' "$resp"
import json,sys
s = sys.argv[1]
obj = json.loads(s)
print(json.dumps(obj, ensure_ascii=False))
PY
}


extract_text() {
  python - <<'PY'
import json,sys
j = json.load(sys.stdin)
for k in ("text","generated_text","output","completion","response","message","answer"):
    if k in j and isinstance(j[k], str):
        print(j[k])
        raise SystemExit(0)
# sometimes nested
for k in ("result","data"):
    v = j.get(k)
    if isinstance(v, dict):
        for kk in ("text","generated_text","output","completion","response","message","answer"):
            if kk in v and isinstance(v[kk], str):
                print(v[kk])
                raise SystemExit(0)
print("")  # nothing found
PY
}


echo "Smoke test: ${BASE_URL}"
echo

# --- Health check ---
echo "[smoke] health..."
curl -sf "${BASE_URL}/health" | grep -q '"ok":true' || { echo "[smoke] Health check failed"; exit 1; }
echo "[smoke] Health OK"
echo "--------------------------------"
echo "BERT predict"
echo "--------------------------------"
# --- BERT predict ---
echo "[smoke] bert predict..."
BERT_PAYLOAD_1='{"text":"This work fit my needs perfectly!"}'
BERT_PAYLOAD_2='{"text":"Working with bash scripts is a pain."}'

echo "[smoke] bert request #1: ${BERT_PAYLOAD_1}"
post_json "$BASE_URL/bert/predict" "$BERT_PAYLOAD_1"
echo "--------------------------------"
echo

echo "[smoke] bert request #2: ${BERT_PAYLOAD_2}"
post_json "$BASE_URL/bert/predict" "$BERT_PAYLOAD_2"
echo "--------------------------------"
echo

# --- Mistral generate ---
echo "--------------------------------"
echo "Mistral generate"
echo "--------------------------------"
echo "[smoke] mistral generate..."

M_PAYLOAD_1='{"prompt":"User: Say hi in one short sentence\nAssistant:","max_new_tokens":48,"temperature":0.2}'
M_PAYLOAD_2='{"prompt":"User: Write 2 bullet points about working with AI models in a cloud servece company\nAssistant:","max_new_tokens":96,"temperature":0.2}'

echo "[smoke] mistral request #1:"
post_json "$BASE_URL/mistral/generate" "$M_PAYLOAD_1"
echo "--------------------------------"
echo

echo "[smoke] mistral request #2:"
post_json "$BASE_URL/mistral/generate" "$M_PAYLOAD_2"
echo

echo "--------------------------------"
echo "Latency summary"
echo "--------------------------------"
# --- Optional: latency summary from warmup.py ---
if [ -f "${LAT_FILE}" ]; then
  echo "[smoke] latency summary (${LAT_FILE}):"
  cat "${LAT_FILE}" | pp_json
  echo
else
  echo "[smoke] latency summary: not found (${LAT_FILE})"
  echo
fi

echo "[smoke] Smoke test passed."