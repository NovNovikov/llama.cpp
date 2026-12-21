"""Restart the fork disk cache with both range-capable and whole-only KV backends.

For an offline run including the HY models, generate tiny fixtures:
  test-llama-archs --arch '^(llama|hy_v4|hy_v4_flash)$' --seed 7 --out <dir>
then set LLAMA_TEST_MERGE_FIXTURES to <dir>.
"""

import os

import pytest

from utils import ServerPreset


@pytest.mark.fresh_server
@pytest.mark.parametrize("model, expected_delta", [
    pytest.param(None, True, id="dense"),
    pytest.param("hy_v4-moe.gguf", False, id="hy-v4-dsa"),
    pytest.param("hy_v4_flash-moe.gguf", False, id="hy-v4-flash-dsa-iswa"),
])
def test_slot_save_incremental_restart(tmp_path, monkeypatch, model, expected_delta):
    server = ServerPreset.tinyllama2()
    synthetic_models = os.environ.get("LLAMA_TEST_MERGE_FIXTURES")
    if model is not None and not synthetic_models:
        pytest.skip("set LLAMA_TEST_MERGE_FIXTURES to the directory of tiny synthetic models")
    if synthetic_models:
        server.model_file = os.path.join(synthetic_models, model or "llama-dense.gguf")
        server.model_hf_repo = None
        server.model_hf_file = None
    server.n_gpu_layer = 0
    server.n_threads = 2
    server.n_slots = 1
    server.n_ctx = 256
    server.n_batch = 128
    server.n_ubatch = 64
    server.cache_ram = 0
    server.no_cache_idle_slots = True
    server.share_console = True
    server.slot_save_path = str(tmp_path)
    for name, value in {
        "SLOT_SAVE_AUTO": "1",
        "SLOT_SAVE_INCREMENTAL": "1",
        "SLOT_SAVE_BLOCK": "16",
        "SLOT_SAVE_MIN_TOKENS": "16",
        "SLOT_SAVE_CONTEXT_MIN_TOKENS": "16",
        "SLOT_RESTORE_MIN_TOKENS": "16",
        "SLOT_SAVE_MAX_MB": "0",
        "SLOT_SAVE_MAX_COUNT": "0",
    }.items():
        monkeypatch.setenv("LLAMA_ARG_" + name, value)

    prompt = [3 + i % 50 for i in range(216)]
    for length, reused in [(128, 0), (200, 128), (216, 200)]:
        server.log_path = str(tmp_path / f"{length}.log")
        server.start()
        try:
            response = server.make_request("POST", "/completion", data={
                "prompt": prompt[:length],
                "n_predict": 1,
                "temperature": 0.0,
                "cache_prompt": True,
                "id_slot": 0,
            })
            assert response.status_code == 200
            assert response.body["timings"]["cache_n"] == reused
            assert response.body["timings"]["prompt_n"] == length - reused
        finally:
            server.stop()
        suffix = "delta-v2" if reused and expected_delta else "whole"
        assert len(list(tmp_path.glob(f"auto-*-{length}-{suffix}.bin"))) == 1
        if reused:
            log = (tmp_path / f"{length}.log").read_text(encoding="utf-8", errors="replace")
            expected_chain = 2 if length == 216 and expected_delta else 1
            assert f"chain={expected_chain}, file=" in log
    if not expected_delta:
        assert not list(tmp_path.glob("auto-*-delta-v2.bin"))


@pytest.mark.fresh_server
@pytest.mark.parametrize("case", ["whole", "missing-meta", "interrupted-with-root", "interrupted-without-root"])
def test_failed_disk_restore_preserves_generation(tmp_path, monkeypatch, case):
    # Synthetic local model only. A shorter RAM checkpoint contains recurrent state,
    # not the global KV; it cannot be re-used after a failed destructive disk load.
    fixture_dir = os.environ.get("LLAMA_TEST_MERGE_FIXTURES")
    if not fixture_dir:
        pytest.skip("set LLAMA_TEST_MERGE_FIXTURES to the tiny Qwen3.5 fixture directory")
    server = ServerPreset.tinyllama2()
    server.model_file = os.path.join(fixture_dir, "qwen35-dense.gguf")
    server.model_hf_repo = server.model_hf_file = None
    server.n_gpu_layer, server.n_threads, server.n_slots = 0, 2, 1
    server.n_ctx, server.n_batch, server.n_ubatch = 512, 64, 32
    server.cache_ram, server.no_cache_idle_slots = 0, True
    server.slot_save_path = str(tmp_path)
    for k, v in {"SLOT_SAVE_AUTO": 1, "SLOT_SAVE_BLOCK": 16, "SLOT_SAVE_MIN_TOKENS": 16,
                 "SLOT_SAVE_CONTEXT_MIN_TOKENS": 16, "SLOT_RESTORE_MIN_TOKENS": 16,
                 "SLOT_SAVE_IDLE_SECONDS": 0, "SLOT_SAVE_INCREMENTAL": 0,
                 "CTX_CHECKPOINTS": 8, "CHECKPOINT_MIN_SPACING_NT": 1}.items():
        monkeypatch.setenv("LLAMA_ARG_" + k, str(v))

    def post(path, payload):
        response = server.make_request("POST", path, data=payload)
        assert response.status_code == 200
        return response.body

    def complete(tokens, predict=1, cached=True):
        return post("/completion", {"prompt": tokens, "n_predict": predict, "temperature": 0.0,
                                    "cache_prompt": cached, "id_slot": 0, "return_tokens": True})

    seed = [3 + (i*19 + 37) % 57 for i in range(96)]
    anchor_file = {"filename": "initial.bin"}
    server.start()
    try:
        anchor = seed + complete(seed)["tokens"]
        post("/slots/0?action=save", anchor_file)
        a = anchor + [69 + (i*21 + 4) % 54 for i in range(113)]
        b = anchor + [5 + (i*11 + 23) % 44 for i in range(50)]
        complete(a)
        post("/slots/0?action=restore", anchor_file)
        complete(b)
        state, = tmp_path.glob("auto-*-210-whole.bin")
        if case == "missing-meta":
            state.with_suffix(state.suffix + ".meta").unlink()
        elif case.startswith("interrupted"):
            # A local interrupted write left a zero-length payload but a valid index.
            with state.open("wb"):
                pass
            if case == "interrupted-without-root":
                for root in tmp_path.glob("auto-*-96-whole.bin"):
                    root.unlink()
        prompt = a + [74, 62]
        resumed = complete(prompt, predict=4)
        cold = complete(prompt, predict=4, cached=False)
        assert len(resumed["tokens"]) == 4 and resumed["tokens"] == cold["tokens"]
        count = resumed["timings"]["cache_n"]
        if case == "whole":
            assert count == len(a)
        elif case == "missing-meta":
            assert count > 0  # plain refusal never touched the resident slot
        else:
            assert count == (len(seed) if case == "interrupted-with-root" else 0)
    finally:
        server.stop()
