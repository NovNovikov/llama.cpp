#!/usr/bin/env python3
"""Offline tiny target + base DSpark (DFlash architecture, Markov tensors) GGUF.

Adapted from the MIT-licensed fork's tests/test-dspark-wire.py (a1048afb).
No model weights are downloaded; this is a deterministic synthetic fixture.
Run from repository root:
  PYTHONPATH=gguf-py python tools/server/tests/manual/dspark-fixtures.py --out build/dspark-fixtures
"""
import argparse
from pathlib import Path

import gguf
import numpy as np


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


def make_draft(work):
    path = work / "dspark.gguf"
    w = writer(path, "dflash", 1)
    w.add_block_size(N_DRAFT_BLOCK)
    w.add_target_layers(TAPS)
    w.add_sample_from_anchor(False)
    w.add_has_confidence_head(False)
    rank = len(EXPECTED)

    # The draft borrows the target embedding and readout. Two target feature
    # taps give FC an input width of 2*N_EMBD, not just one hidden vector.
    rng = np.random.default_rng(42)
    w.add_tensor("fc.weight", rng.normal(0.0, 0.02, (N_EMBD, len(TAPS) * N_EMBD)).astype(np.float32))
    for name in ("enc.output_norm.weight", "output_norm.weight"):
        w.add_tensor(name, np.ones(N_EMBD, dtype=np.float32))
    add_layers(w, 1, rng)
    for norm in ("attn_q_norm", "attn_k_norm"):
        w.add_tensor(f"blk.0.{norm}.weight", np.ones(N_EMBD // N_HEAD, dtype=np.float32))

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

    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    make_target(args.out)
    make_draft(args.out)
