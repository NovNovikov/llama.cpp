#!/usr/bin/env python3
"""Offline native DSpark wire acceptance regression (requires NumPy).

From the repository root, against a CPU build:
    python tests/test-dspark-wire.py --server build/bin/llama-server

On Windows pass the full path to llama-server.exe. All weights and metadata
are deterministic synthetic GGUFs written to a temporary directory. The test
binds only loopback, uses no model download, and checks token IDs and actual
draft acceptance, not model quality or throughput.
"""

import argparse
import contextlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
try:
    import gguf
    import numpy as np
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "yaml", "tqdm"}:
        raise
    print(f"SKIP: install the repository gguf-py dependencies ({error.name} unavailable)", file=sys.stderr)
    sys.exit(77)


N_EMBD = 64
N_VOCAB = 320
N_HEAD = 8
N_HEAD_KV = 4
N_FF = 128
N_POS = 256
N_DRAFT_BLOCK = 4
TAPS = [0, 1]
PROMPT = [260, 261, 262]
N_PREDICT = 12
EXPECTED = list(range(PROMPT[-1] + 1, PROMPT[-1] + N_PREDICT + 1))


def writer(path, arch, layers):
    w = gguf.GGUFWriter(path, arch)
    w.add_name(f"Test fixture: {arch}")
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_context_length(N_POS)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_block_count(layers)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(N_EMBD // N_HEAD)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model("llama")
    w.add_token_list(
        ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
        + [f"▁word{i}" for i in range(259, N_VOCAB)]
    )
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * (N_VOCAB - 259))
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_unk_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_mask_token_id(3)
    return w


def save(w):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()


def add_layers(w, n_layer, rng=None):
    n_kv = N_EMBD // N_HEAD * N_HEAD_KV
    shapes = {
        "attn_q": (N_EMBD, N_EMBD), "attn_k": (n_kv, N_EMBD),
        "attn_v": (n_kv, N_EMBD), "attn_output": (N_EMBD, N_EMBD),
        "ffn_gate": (N_FF, N_EMBD), "ffn_down": (N_EMBD, N_FF), "ffn_up": (N_FF, N_EMBD),
    }
    for i in range(n_layer):
        for norm in ("attn_norm", "ffn_norm"):
            w.add_tensor(f"blk.{i}.{norm}.weight", np.ones(N_EMBD, dtype=np.float32))
        for name, shape in shapes.items():
            weights = np.zeros(shape, dtype=np.float32) if rng is None else rng.normal(0.0, 0.02, shape).astype(np.float32)
            w.add_tensor(f"blk.{i}.{name}.weight", weights)


def make_target(work):
    path = work / "target.gguf"
    w = writer(path, "llama", 2)
    # Zero decoder weights leave each one-hot embedding intact. Set one
    # readout per feature used by the prompt and desired continuation.
    embeddings = np.zeros((N_VOCAB, N_EMBD), dtype=np.float32)
    readout = np.zeros_like(embeddings)
    for feature, token in enumerate(PROMPT + EXPECTED):
        embeddings[token, feature] = 1.0
        if token < EXPECTED[-1]:
            readout[token + 1, feature] = 1.0
    w.add_tensor("token_embd.weight", embeddings)
    w.add_tensor("output.weight", readout)
    w.add_tensor("output_norm.weight", np.ones(N_EMBD, dtype=np.float32))
    add_layers(w, 2)
    save(w)
    return path


def make_draft(work, arch, sample_from_anchor):
    path = work / f"{arch}-{sample_from_anchor}.gguf"
    w = writer(path, arch, 1)
    w.add_block_size(N_DRAFT_BLOCK)
    w.add_target_layers(TAPS)
    w.add_sample_from_anchor(sample_from_anchor)
    w.add_has_confidence_head(False)
    rank = len(EXPECTED)
    if arch == "dspark":
        w.add_markov_rank(rank)

    # The draft borrows the target embedding and readout. Two target feature
    # taps give FC an input width of 2*N_EMBD, not just one hidden vector.
    rng = np.random.default_rng(42)
    w.add_tensor("fc.weight", rng.normal(0.0, 0.02, (N_EMBD, len(TAPS) * N_EMBD)).astype(np.float32))
    for name in ("enc.output_norm.weight", "output_norm.weight"):
        w.add_tensor(name, np.ones(N_EMBD, dtype=np.float32))
    add_layers(w, 1, rng)

    # Fit the toy Markov table only to this short target continuation: its
    # strong bias ensures the verifier really exercises acceptance.
    w1 = np.zeros((N_VOCAB, rank), dtype=np.float32)
    w2 = np.zeros_like(w1)
    previous = [PROMPT[-1], *EXPECTED[:-1]]
    for col, (prev, nxt) in enumerate(zip(previous, EXPECTED)):
        w1[prev, col] = 1.0
        w2[nxt, col] = 100.0
    w.add_tensor("markov_w1.weight", w1)
    w.add_tensor("markov_w2.weight", w2)
    save(w)

    # The fixture must not silently add an alias which fixes the old bug
    # before the real loader has had a chance to see the legacy wire.
    r = gguf.GGUFReader(path)
    other = "dspark" if arch == "dflash" else "dflash"
    assert r.get_field("general.architecture").contents() == arch
    assert r.get_field(arch + ".block_size").contents() == N_DRAFT_BLOCK
    assert r.get_field(other + ".block_size") is None
    return path


def run(server, work, target, label, timeout=30, extra=()):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, obj=None):
        data = None if obj is None else json.dumps(obj).encode()
        with opener.open(urllib.request.Request(url + route, data, {"Content-Type": "application/json"}), timeout=5) as r:
            assert r.status == 200
            return json.load(r)

    log_path = work / (label + ".log")
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [str(server), "-m", str(target), "--host", "127.0.0.1", "--port", str(port),
             "-t", "2", "-ngl", "0", "-c", str(N_POS), "--parallel", "1", *extra],
            cwd=work, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    assert request("/health")["status"] == "ok"
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.05)
            else:
                raise RuntimeError(f"{label}: health never reported ready (rc={proc.poll()})")
            try:
                return request("/completion", {
                    "prompt": PROMPT, "n_predict": N_PREDICT, "temperature": 0.0,
                    "seed": 42, "cache_prompt": False, "return_tokens": True,
                })
            except urllib.error.HTTPError as error:
                raise RuntimeError(f"{label}: completion HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}") from error
        except Exception:
            print("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-35:]), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    proc.wait(3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="path to built llama-server executable")
    parser.add_argument("--timeout", type=float, default=30, help="per-case server startup timeout (seconds)")
    args = parser.parse_args()
    server = args.server.resolve()
    if not server.is_file():
        parser.error(f"not a server executable: {server}")

    failures = []
    with tempfile.TemporaryDirectory(prefix="llama-dspark-wire-") as directory:
        work = Path(directory)
        target = make_target(work)
        baseline = run(server, work, target, "baseline", args.timeout)
        assert baseline["tokens"] == EXPECTED, baseline
        assert baseline["timings"].get("draft_n", 0) == 0, baseline
        for anchor in (True, False):
            for arch in ("dflash", "dspark"):
                draft = make_draft(work, arch, anchor)
                for mode in ("draft-dflash", "draft-dspark", "auto"):
                    spec = ["--spec-type", mode] if mode != "auto" else []
                    label = f"{arch}-{mode}-anchor-{str(anchor).lower()}"
                    try:
                        decoded = run(
                            server, work, target, label, args.timeout,
                            [*spec, "-md", str(draft), "-ngld", "0",
                             "--spec-draft-n-max", str(N_DRAFT_BLOCK - 1), "--spec-draft-n-min", "1",
                             "--spec-draft-p-min", "0"],
                        )
                        offered = decoded["timings"].get("draft_n", 0)
                        accepted = decoded["timings"].get("draft_n_accepted", 0)
                        assert decoded["tokens"] == EXPECTED, (label, decoded["tokens"], EXPECTED)
                        assert offered >= accepted > 0, (label, offered, accepted)
                        logs = (work / (label + ".log")).read_text(encoding="utf-8", errors="replace")
                        assert "adding speculative implementation 'draft-dspark'" in logs, label
                        assert f"block_size={N_DRAFT_BLOCK}," in logs, label
                        assert f"n_extract={len(TAPS)}" in logs, label
                        assert f"sample_from_anchor={str(anchor).lower()}" in logs, label
                        print(f"{label}: {accepted}/{offered} draft tokens accepted; {N_PREDICT} IDs match.", flush=True)
                    except (AssertionError, KeyError, RuntimeError, urllib.error.URLError) as exc:
                        print(f"{label}: FAIL: {exc}", file=sys.stderr, flush=True)
                        failures.append(label)
    if failures:
        raise SystemExit(f"{len(failures)} DSpark wire cases failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
