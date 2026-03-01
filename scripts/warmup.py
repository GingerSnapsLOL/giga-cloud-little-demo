import argparse
import os
import statistics
import time
import json
import requests

from pathlib import Path



def post_json(url: str, payload: dict, timeout: int = 120) -> float:
    t0 = time.time()
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    _ = r.json()
    return (time.time() - t0) * 1000.0


def get(url: str, timeout: int = 10) -> bool:
    try:
        r = requests.get(url, timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def summarize(times_ms: list[float]) -> dict:
    if not times_ms:
        return {"avg_ms": None, "p50_ms": None, "p95_ms": None, "n": 0}
    ts = sorted(times_ms)
    p50 = statistics.median(ts)
    p95 = ts[int(0.95 * (len(ts) - 1))]
    avg = sum(ts) / len(ts)
    return {"avg_ms": avg, "p50_ms": p50, "p95_ms": p95, "n": len(ts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("HOST", "http://localhost:8000"))
    ap.add_argument("--bert_dir", default=os.environ.get("BERT_DIR", "artifacts/bert_sst2"))
    ap.add_argument("--mistral_adapter", default=os.environ.get("MISTRAL_ADAPTER", "artifacts/mistral_lora"))
    ap.add_argument("--samples", type=int, default=7, help="How many timing samples per endpoint")
    args = ap.parse_args()

    host = args.host.rstrip("/")
    health_url = f"{host}/health"
    bert_url = f"{host}/bert/predict"
    mistral_url = f"{host}/mistral/generate"

    # wait for service
    print(f"[warmup] waiting for {health_url} ...")
    for _ in range(60):
        if get(health_url, timeout=2):
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("Service not responding on /health")

    # Decide what we can warm up
    bert_ok = Path(args.bert_dir).exists()
    mistral_ok = Path(args.mistral_adapter).exists()

    print(f"[warmup] bert artifacts present: {bert_ok} ({args.bert_dir})")
    print(f"[warmup] mistral adapter present: {mistral_ok} ({args.mistral_adapter})")

    # Warmup BERT
    if bert_ok:
        payload = {"text": "I like these job requirements!"}
        # one cold run
        try:
            cold = post_json(bert_url, payload, timeout=30)
            print(f"[warmup] bert cold: {cold:.1f}ms")
        except Exception as e:
            print(f"[warmup] bert cold failed: {e}")
        # timed runs
        times = []
        for _ in range(args.samples):
            try:
                times.append(post_json(bert_url, payload, timeout=30))
            except Exception as e:
                print(f"[warmup] bert sample failed: {e}")
        bert_stats = summarize(times)
        print(f"[warmup] bert: {bert_stats}")
    else:
        print("[warmup] skipping bert (no artifacts)")

    # Warmup Mistral
    if mistral_ok:
        payload = {
            "prompt": "User: Say hi in one short sentence\nAssistant:",
            "max_new_tokens": 32,
            "temperature": 0.2,
        }
        # one cold run (may be very slow)
        try:
            cold = post_json(mistral_url, payload, timeout=180)
            print(f"[warmup] mistral cold: {cold:.1f}ms")
        except Exception as e:
            print(f"[warmup] mistral cold failed: {e}")
        # timed runs
        times = []
        for _ in range(max(3, args.samples // 2)):
            try:
                times.append(post_json(mistral_url, payload, timeout=180))
            except Exception as e:
                print(f"[warmup] mistral sample failed: {e}")
        mistral_stats = summarize(times)
        print(f"[warmup] mistral: {mistral_stats}")
    else:
        print("[warmup] skipping mistral (no adapter)")


    Path("artifacts").mkdir(exist_ok=True)
    with open("artifacts/service_latency.json", "w", encoding="utf-8") as f:
        json.dump({"bert": bert_stats, "mistral": mistral_stats}, f, indent=2)


if __name__ == "__main__":
    main()