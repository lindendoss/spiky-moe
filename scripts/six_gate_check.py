#!/usr/bin/env python3
"""6-Gate Acceptance Verifier & Proof Recipe Emitter for Spiky-MoE endpoints.

Verifies an OpenAI-compatible local endpoint against six automated gates
(inspired by sybil-solutions/local-ai-registry):
  1. load      — /v1/models responds HTTP 200
  2. chat      — clean short reply
  3. reasoning — reasoning/thinking finishes cleanly (finish_reason == "stop")
  4. tools     — native tool_calls fires cleanly
  5. context   — recalls an exact needle token inside a ~2,400-token context
  6. speed     — real decode throughput >= min_tps (default 15.0 tok/s)

Usage:
  python3 scripts/six_gate_check.py --url http://127.0.0.1:8081 --out recipe_proof.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path


def _req(url: str, payload: dict | None = None, api_key: str = "", timeout: float = 60.0) -> tuple[int, dict]:
    hdrs = {}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        hdrs["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    r = urllib.request.Request(url, data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return 0, {"error": str(exc)}


def run_checks(base_url: str, model: str, api_key: str, min_tps: float = 15.0) -> dict:
    base_url = base_url.rstrip("/")
    t0 = time.perf_counter()
    gates: dict[str, dict] = {}

    st, mdata = _req(f"{base_url}/v1/models", api_key=api_key, timeout=10.0)
    served = model
    if st == 200 and not served and isinstance(mdata.get("data"), list) and mdata["data"]:
        served = mdata["data"][0].get("id") or "local"
    gates["load"] = {"pass": st == 200, "http": st, "served": served}
    if not gates["load"]["pass"]:
        return {"passed_all": False, "gates_passed": [], "gates": gates, "elapsed_s": round(time.perf_counter() - t0, 2)}

    st, r2 = _req(
        f"{base_url}/v1/chat/completions",
        {"model": served, "messages": [{"role": "user", "content": "Reply with exactly READY."}], "max_tokens": 32, "temperature": 0.0},
        api_key=api_key,
    )
    t2 = (((r2.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    gates["chat"] = {"pass": st == 200 and "ready" in t2.lower(), "sample": t2[:60]}

    st, r3 = _req(
        f"{base_url}/v1/chat/completions",
        {
            "model": served,
            "messages": [{"role": "user", "content": "A patient has acute IOP 54 mmHg, fixed mid-dilated pupil, and corneal edema. Name the diagnosis and first-line systemic carbonic anhydrase inhibitor in 2 sentences."}],
            "max_tokens": 2048,
            "temperature": 0.0,
        },
        api_key=api_key,
    )
    c3 = (r3.get("choices") or [{}])[0]
    a3 = ((c3.get("message") or {}).get("content") or "").strip()
    gates["reasoning"] = {
        "pass": st == 200 and c3.get("finish_reason") == "stop" and "acetazolamide" in a3.lower(),
        "finish_reason": c3.get("finish_reason"),
        "answer_chars": len(a3),
    }

    st, r4 = _req(
        f"{base_url}/v1/chat/completions",
        {
            "model": served,
            "messages": [{"role": "user", "content": "Call the ping tool with target='cluster'."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping a target node",
                    "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
                },
            }],
            "max_tokens": 256,
            "temperature": 0.0,
        },
        api_key=api_key,
    )
    tcs = (((r4.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or [])
    gates["tools"] = {"pass": st == 200 and bool(tcs) and ((tcs[0].get("function") or {}).get("name") == "ping"), "calls": len(tcs)}

    filler = "Pharmacokinetic steady-state concentration profile remained within baseline range across visits. " * 140
    needle = "SPIKY-PROOF-9421"
    st, r5 = _req(
        f"{base_url}/v1/chat/completions",
        {
            "model": served,
            "messages": [{"role": "user", "content": f"{filler}\nTOKEN: {needle}\n{filler}\nWhat is the exact TOKEN? Reply with only the token."}],
            "max_tokens": 64,
            "temperature": 0.0,
        },
        api_key=api_key,
    )
    a5 = (((r5.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    gates["context"] = {"pass": st == 200 and needle in a5, "prompt_tokens": (r5.get("usage") or {}).get("prompt_tokens", 0)}

    t_s = time.perf_counter()
    st, r6 = _req(
        f"{base_url}/v1/chat/completions",
        {
            "model": served,
            "messages": [{"role": "user", "content": "Write a clean Python class implementing a thread-safe LRU cache with get and put."}],
            "max_tokens": 384,
            "temperature": 0.0,
        },
        api_key=api_key,
    )
    dt_s = max(0.01, time.perf_counter() - t_s)
    u6 = r6.get("usage") or {}
    da6 = u6.get("dankattn") or {}
    ct = int(u6.get("completion_tokens") or 0)
    wall_s = (float(da6["wall_ms"]) / 1000.0) if float(da6.get("wall_ms") or 0.0) > 0 else dt_s
    tps = round(ct / wall_s, 1) if ct > 0 else 0.0
    gates["speed"] = {"pass": st == 200 and tps >= min_tps, "tps": tps, "completion_tokens": ct}

    passed = [k for k, v in gates.items() if v.get("pass")]
    proof = {
        "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "served": served,
        "gates_passed": passed,
        "gates_str": " ".join(passed),
        "passed_all": len(passed) == 6,
        "tps": tps,
        "gates": gates,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    proof["proof_sha256"] = hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()[:16]
    return proof


def main() -> None:
    ap = argparse.ArgumentParser(description="6-Gate Spiky-MoE Acceptance Verifier")
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--min-tps", type=float, default=15.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = run_checks(args.url, args.model, args.api_key, min_tps=args.min_tps)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    raise SystemExit(0 if res.get("passed_all") else 1)


if __name__ == "__main__":
    main()
