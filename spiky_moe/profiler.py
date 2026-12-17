"""Optional live router profiler for custom user document folders (--docs ./my_papers/)."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
import numpy as np

TEXT_EXTS = {".txt", ".md", ".py", ".rs", ".zig", ".c", ".h", ".cpp", ".hpp", ".metal", ".cu", ".tex", ".json", ".csv"}


def read_docs_chunks(docs_dir: str | Path, chunk_chars: int = 2200, max_chunks: int = 80) -> list[str]:
    """Read local text/code/PDF files into ~500-token chunks for live router profiling."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Docs path not found: {root}")
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())

    texts: list[str] = []
    for p in files:
        ext = p.suffix.lower()
        if ext in TEXT_EXTS:
            t = p.read_text(errors="ignore").strip()
            if len(t) > 200:
                texts.append(t)
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore
                reader = PdfReader(str(p))
                t = "\n".join((pg.extract_text() or "") for pg in reader.pages[:30]).strip()
                if len(t) > 200:
                    texts.append(t)
            except ImportError:
                print(f"[warn] Skipping PDF {p.name} (install pypdf to profile PDFs directly)")

    chunks: list[str] = []
    for t in texts:
        for off in range(0, len(t), chunk_chars):
            seg = t[off:off + chunk_chars].strip()
            if len(seg) >= 400:
                chunks.append(seg)
                if len(chunks) >= max_chunks:
                    return chunks
    return chunks


def read_usage_bin(path: str | Path, n_layers: int = 40, n_experts: int = 384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = Path(path).read_bytes()
    expected = n_layers * n_experts * 16 + n_layers * 8
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes in {path}, got {len(raw)}")
    c = np.frombuffer(raw, dtype=np.uint64, count=n_layers * n_experts, offset=0).reshape(n_layers, n_experts).copy()
    w = np.frombuffer(raw, dtype=np.float64, count=n_layers * n_experts, offset=n_layers * n_experts * 8).reshape(n_layers, n_experts).copy()
    t = np.frombuffer(raw, dtype=np.uint64, count=n_layers, offset=n_layers * n_experts * 16).copy()
    return c, w, t


def profile_docs_live(
    docs_dir: str | Path,
    endpoint: str,
    model_id: str,
    usage_bin_path: str | Path,
    max_chunks: int = 80,
) -> np.ndarray:
    """Prefill custom user docs against a Sushi server started with SUSHI_PROFILE_EXPERTS=<usage_bin_path>."""
    chunks = read_docs_chunks(docs_dir, max_chunks=max_chunks)
    if not chunks:
        raise ValueError(f"No readable text/code/PDF chunks found under {docs_dir}")

    ub = Path(usage_bin_path)
    _, w0, t0 = read_usage_bin(ub) if ub.exists() else (None, np.zeros((40, 384)), np.zeros(40, dtype=np.uint64))

    url = endpoint.rstrip("/") + "/v1/chat/completions"
    t_start = time.perf_counter()
    ptok_tot = 0
    for i, ch in enumerate(chunks):
        body = {
            "model": model_id,
            "messages": [{"role": "user", "content": ch}],
            "max_tokens": 1,
            "temperature": 0.0,
            "reasoning_effort": "off",
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read())
        ptok_tot += resp.get("usage", {}).get("prompt_tokens", 0)
        if (i + 1) % 10 == 0 or i == len(chunks) - 1:
            print(f"  [profile {i+1}/{len(chunks)}] cum_tok={ptok_tot:,} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    _, w1, t1 = read_usage_bin(ub)
    dw = np.maximum(0.0, w1 - w0)
    dt = t1 - t0
    print(f"Custom docs profiled: {int(dt[0]):,} tokens across {len(chunks)} chunks!")
    return dw
