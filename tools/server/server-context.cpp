#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../../src/llama-ext.h"
#include "../../ggml/src/ggml-backend-moe-cache.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <thread>

#ifndef _WIN32
#include <unistd.h> // getpid() for per-writer-unique temp filenames (cross-process atomicity)
#else
#include <process.h> // _getpid()
#define getpid _getpid
#endif

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

static int32_t server_prompt_tail_batch_limit(int32_t remaining_tokens, int32_t n_batch) {
    if (n_batch <= 0 || remaining_tokens <= n_batch) {
        return n_batch;
    }

    const int32_t tail_tokens = remaining_tokens - n_batch;

    // If the natural final tail would be much smaller than a full prompt batch,
    // split the final two batches more evenly to avoid a disproportionately slow
    // tiny last decode call.
    if (tail_tokens > 0 && tail_tokens < n_batch/2) {
        return (remaining_tokens + 1)/2;
    }

    return n_batch;
}

static void server_accumulate_runtime_memory_buffers(
        const llama_context * ctx,
        bool include_model,
        llama_memory_breakdown_data & device,
        llama_memory_breakdown_data & host) {

    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        auto & total = ggml_backend_buft_is_host(buft) ? host : device;
        if (include_model) {
            total.model += mb.model;
        }
        total.context += mb.context;
        total.compute += mb.compute;
    }

}

#if defined(_WIN32)
static void server_log_wddm_process_memory(
        const char * stage,
        uint64_t known_device,
        uint64_t cuda_host_compute) {
    using create_dxgi_factory1_t = HRESULT (WINAPI *)(REFIID riid, void ** pp_factory);

    HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    if (dxgi == nullptr) {
        return;
    }

    const auto create_factory = reinterpret_cast<create_dxgi_factory1_t>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1 * factory = nullptr;
    if (create_factory == nullptr || FAILED(create_factory(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory)))) {
        FreeLibrary(dxgi);
        return;
    }

    DXGI_QUERY_VIDEO_MEMORY_INFO selected_local = {};
    DXGI_QUERY_VIDEO_MEMORY_INFO selected_shared = {};
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1 * adapter = nullptr;
        const HRESULT hr = factory->EnumAdapters1(i, &adapter);
        if (hr == DXGI_ERROR_NOT_FOUND || FAILED(hr) || adapter == nullptr) {
            break;
        }

        IDXGIAdapter3 * adapter3 = nullptr;
        if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void **>(&adapter3)))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO local = {};
            DXGI_QUERY_VIDEO_MEMORY_INFO shared = {};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) &&
                    SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared)) &&
                    local.CurrentUsage > selected_local.CurrentUsage) {
                selected_local = local;
                selected_shared = shared;
            }
            adapter3->Release();
        }
        adapter->Release();
    }

    factory->Release();
    FreeLibrary(dxgi);

    if (selected_local.CurrentUsage > 0 || selected_shared.CurrentUsage > 0) {
        constexpr double MiB = 1024.0 * 1024.0;
        // DXGI non-local usage includes intentional CUDA_Host mappings and driver
        // bookkeeping. It can only be treated as overflow once the local WDDM
        // budget is exhausted.
        const bool local_budget_exhausted =
                selected_local.Budget > 0 && selected_local.CurrentUsage >= selected_local.Budget;
        const uint64_t ram_spill = local_budget_exhausted && selected_shared.CurrentUsage > cuda_host_compute
                ? selected_shared.CurrentUsage - cuda_host_compute
                : 0;
        const double local_usage = selected_local.CurrentUsage/MiB;
        const double local_budget = selected_local.Budget/MiB;
        const double local_headroom =
                ((double) selected_local.Budget - (double) selected_local.CurrentUsage)/MiB;
        const double known = known_device/MiB;
        const double delta = ((double) selected_local.CurrentUsage - (double) known_device)/MiB;

        SRV_INF(
                "memory[%s]: local=%.2f MiB | budget=%.2f MiB | headroom=%+.2f MiB | "
                "known=%.2f MiB | delta=%+.2f MiB | local-res=%.2f MiB | "
                "avail-res=%.2f MiB | shared=%.2f MiB | RAM spill=%.2f MiB\n",
                stage,
                local_usage,
                local_budget,
                local_headroom,
                known,
                delta,
                selected_local.CurrentReservation/MiB,
                selected_local.AvailableForReservation/MiB,
                selected_shared.CurrentUsage/MiB,
                ram_spill/MiB);
    }
}

static std::atomic<uint64_t> server_cuda_host_compute = 0;
static std::atomic<uint64_t> server_known_device = 0;

static std::atomic<bool> server_wddm_logged_first_target_pp  = false;
static std::atomic<bool> server_wddm_logged_first_spec_pp    = false;
static std::atomic<bool> server_wddm_logged_first_target_tg  = false;
static std::atomic<bool> server_wddm_logged_first_spec_tg    = false;
static std::atomic<bool> server_wddm_logged_first_draft_gen  = false;

static void server_log_wddm_memory_report() {
    server_log_wddm_process_memory(
            "runtime-callback",
            server_known_device.load(std::memory_order_acquire),
            server_cuda_host_compute.load(std::memory_order_acquire));
}

static void server_log_runtime_memory_usage(
        const char * stage,
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft) {
    llama_memory_breakdown_data device;
    llama_memory_breakdown_data host;
    server_accumulate_runtime_memory_buffers(ctx_tgt, true, device, host);
    if (ctx_dft) {
        const bool shares_model = llama_get_model(ctx_dft) == llama_get_model(ctx_tgt);
        server_accumulate_runtime_memory_buffers(ctx_dft, !shares_model, device, host);
    }
    const uint64_t known_device = device.model + device.context + device.compute;
    server_known_device.store(known_device, std::memory_order_release);
    server_cuda_host_compute.store(host.compute, std::memory_order_release);
    server_log_wddm_process_memory(stage, known_device, host.compute);
}
#endif

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

// --- KV restore-reuse: logits sidecar -------------------------------------------
// When a slot's full state is saved to disk (SLOT_SAVE) for a recurrent/hybrid (FULL) model,
// we additionally persist the last decoded token's full-vocab logits in a small sidecar file
// (<state>.logits). On SLOT_RESTORE of an exact-prompt "regenerate" request, those logits let
// the server emit the first token WITHOUT re-decoding into the (un-rewindable) restored
// recurrent state — which would otherwise crash. The sidecar is independent of libllama's
// state-file format (so that format is left untouched) and is purely best-effort: any
// missing/corrupt/vocab-mismatched sidecar degrades gracefully to the existing behavior.
static constexpr uint32_t SLOT_LOGITS_MAGIC   = 0x474C4B4Cu; // "LKLG" (llama kv logits), LE
static constexpr uint32_t SLOT_LOGITS_VERSION = 1u;

static std::string slot_logits_sidecar_path(const std::string & state_filepath) {
    return state_filepath + ".logits";
}

// Best-effort "touch": bump the mtime of an auto-cache snapshot's 3-file unit (state + .logits +
// .meta) to now, so a snapshot that is REUSED (read/restored) but never rewritten is treated as
// recently-used by the mtime LRU. Without this, the LRU is least-recently-WRITTEN, which would
// evict a hot base snapshot that N forked requests keep restoring from (it never gets rewritten).
// Never throws and never errors out the caller: every failure is swallowed via error_code (the
// file may have been concurrently evicted by another process; that is harmless here). This only
// runs on a successful restore, off the generation hot path.
static void auto_touch_unit(const std::string & state_filepath) {
    const auto now = std::filesystem::file_time_type::clock::now();
    std::error_code ec;
    std::filesystem::last_write_time(state_filepath, now, ec);
    std::filesystem::last_write_time(slot_logits_sidecar_path(state_filepath), now, ec);
    std::filesystem::last_write_time(state_filepath + ".meta", now, ec);
}

// Best-effort write of the logits sidecar. Returns the number of bytes written (0 on failure or
// when there is nothing valid to write). Never throws. The file is written to a temp path and
// atomically renamed so a partial/interrupted write can never leave a corrupt sidecar in place.
// Fields are serialized byte-by-byte little-endian (not a raw struct fwrite) for portability;
// the float payload is documented LE-only, matching llama.cpp's native-LE state-file contract.
static size_t slot_logits_write(const std::string & state_filepath,
                                const std::vector<float> & logits,
                                int32_t n_vocab,
                                uint32_t n_tokens) {
    if (logits.empty() || (int32_t) logits.size() != n_vocab || n_vocab <= 0) {
        return 0;
    }
    const std::string sidecar = slot_logits_sidecar_path(state_filepath);
    const std::string tmp     = sidecar + ".tmp";

    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) {
        return 0;
    }
    auto put_u32 = [&](uint32_t v) {
        const unsigned char b[4] = {
            (unsigned char)( v        & 0xFF),
            (unsigned char)((v >> 8)  & 0xFF),
            (unsigned char)((v >> 16) & 0xFF),
            (unsigned char)((v >> 24) & 0xFF),
        };
        f.write((const char *) b, 4);
    };
    put_u32(SLOT_LOGITS_MAGIC);
    put_u32(SLOT_LOGITS_VERSION);
    put_u32((uint32_t) n_vocab);
    put_u32(n_tokens);
    f.write((const char *) logits.data(), (std::streamsize) logits.size() * sizeof(float));
    f.flush();
    if (!f.good()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return 0;
    }
    f.close();
    std::error_code ec;
    std::filesystem::rename(tmp, sidecar, ec); // atomic replace
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return 0;
    }
    return 16 + logits.size() * sizeof(float);
}

// Read a logits sidecar. Returns true and fills `out` (size n_vocab) iff a valid sidecar exists
// whose vocab matches `expect_n_vocab` AND whose recorded token count matches `expect_n_tokens`
// (the count of the state just restored). The token-count check is AUTHORITATIVE: it binds the
// sidecar to the exact state it was saved against, so a sidecar that was somehow written for a
// different state length can never be reused. Any mismatch / short read / missing file => false
// with `out` cleared, so the caller falls back to existing behavior. Never throws.
static bool slot_logits_read(const std::string & state_filepath,
                             int32_t expect_n_vocab,
                             uint32_t expect_n_tokens,
                             std::vector<float> & out) {
    out.clear();
    if (expect_n_vocab <= 0) {
        return false;
    }
    const std::string sidecar = slot_logits_sidecar_path(state_filepath);
    std::ifstream f(sidecar, std::ios::binary);
    if (!f) {
        return false;
    }
    auto get_u32 = [&](uint32_t & v) -> bool {
        unsigned char b[4];
        f.read((char *) b, 4);
        if (f.gcount() != 4) {
            return false;
        }
        v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
        return true;
    };
    uint32_t magic = 0, version = 0, n_vocab = 0, n_tokens = 0;
    if (!get_u32(magic) || !get_u32(version) || !get_u32(n_vocab) || !get_u32(n_tokens)) {
        return false;
    }
    if (magic != SLOT_LOGITS_MAGIC || version != SLOT_LOGITS_VERSION ||
        (int32_t) n_vocab != expect_n_vocab || n_tokens != expect_n_tokens) {
        return false;
    }
    out.resize(n_vocab);
    const std::streamsize want = (std::streamsize) n_vocab * (std::streamsize) sizeof(float);
    f.read((char *) out.data(), want);
    if (f.gcount() != want) {
        out.clear();
        return false;
    }
    return true;
}

// --- KV restore-reuse: bounded slot-save store ----------------------------------
// One slot-save snapshot = a state file plus its optional <name>.logits sidecar and (for auto-cache
// snapshots) its <name>.meta sidecar; all are always evicted together as a single unit, keyed by
// the state file's mtime (LRU).
struct slot_save_unit {
    std::string state_path;
    std::string sidecar_path; // "<state>.logits", "" if none
    std::string meta_path;    // "<state>.meta",   "" if none (auto disk cache)
    uintmax_t   bytes = 0;
    std::filesystem::file_time_type mtime;
    // Tree-aware eviction (U5): a checkpoint node's identity, derived entirely from disk. A node is
    // identified by the PAIR (`node_id`, `n_tokens`) — both parsed from the auto filename
    // "auto-<fp>-<chain_hash>-<n_tokens>.bin": `node_id` is the middle-hex chain-hash and `n_tokens` is
    // the trailing token count. This pair is what a child delta's parent link (`parent_id`, `range_lo`)
    // resolves to — exactly the pair U4 restore feeds to auto_state_filename(parent_id, range_lo). Keying
    // on the pair (not chain_hash alone) is essential: a continuation that does NOT cross a whole-block
    // boundary shares its parent's chain-hash, so node_id ALONE would make the child collide with — and
    // even self-reference — its parent. `node_id`/`n_tokens` are 0 for any file that is not an auto-*
    // snapshot. `parent_id`/`range_lo`/`range_hi` come from the .meta (a v3 delta has parent_id != 0; a v1
    // whole snapshot or a foreign/manual file is a parentless root). When every file is a v1 root the tree
    // logic collapses to flat mtime LRU.
    uint64_t    node_id   = 0;
    uint32_t    n_tokens  = 0;
    uint64_t    parent_id = 0;
    uint32_t    range_lo  = 0;
    uint32_t    range_hi  = 0;
    bool        is_node   = false; // true => v3 delta node (parent_id != 0)
};

// Read only the delta-node section of a state file's .meta (parent_id + [range_lo, range_hi)). Thin
// wrapper over slot_meta_read (defined further down, after model_fp) so slot_save_enforce_limits — which
// lives above the fingerprint/meta machinery — can resolve the checkpoint tree without pulling model_fp
// into scope. Returns false (and leaves the outputs as a parentless root) for a v1/foreign/absent meta.
static bool slot_node_meta_probe(const std::string & state_filepath,
                                 uint64_t & parent_id, uint32_t & range_lo, uint32_t & range_hi);

// Parse a node's identity PAIR (chain_hash, n_tokens) from an auto-cache state filename
// ("auto-<fp_model>-<chain_hash>-<n_tokens>.bin"): the middle 16-hex group is the chain-hash a child
// delta stores as its parent_id, and the trailing decimal group is the token count a child delta stores
// as its parent link's range_lo. The pair is the node's unique key on disk. Returns false (and leaves
// both outputs 0) for any name that is not an auto snapshot — a foreign/manual file is then treated as
// its own parentless root and always ages by plain mtime. n_tokens is clamped to uint32_t; the save side
// bounds token counts far below 2^32 (slot_meta_read rejects tok_count > 2^28).
static bool slot_save_parse_node_id(const std::string & state_path, uint64_t & node_id, uint32_t & n_tokens) {
    node_id  = 0;
    n_tokens = 0;
    const size_t slash = state_path.find_last_of("/\\");
    const std::string name = (slash == std::string::npos) ? state_path : state_path.substr(slash + 1);
    // layout: "auto-" (5) + 16 hex fp + "-" + 16 hex chain_hash + "-" + digits + ".bin"
    static const char pfx[] = "auto-";
    const size_t pfx_len = 5, hex_len = 16;
    if (name.size() < pfx_len + hex_len + 1 + hex_len + 1 ||
        name.compare(0, pfx_len, pfx) != 0 ||
        name[pfx_len + hex_len] != '-' ||
        name[pfx_len + hex_len + 1 + hex_len] != '-') {
        return false;
    }
    uint64_t id = 0;
    for (size_t k = pfx_len + hex_len + 1; k < pfx_len + hex_len + 1 + hex_len; ++k) {
        const char c = name[k];
        uint64_t d;
        if      (c >= '0' && c <= '9') { d = (uint64_t) (c - '0'); }
        else if (c >= 'a' && c <= 'f') { d = (uint64_t) (c - 'a' + 10); }
        else if (c >= 'A' && c <= 'F') { d = (uint64_t) (c - 'A' + 10); }
        else { return false; }
        id = (id << 4) | d;
    }
    // trailing decimal token count, terminated by '.' (the ".bin" extension). At least one digit.
    size_t k = pfx_len + hex_len + 1 + hex_len + 1;
    if (k >= name.size() || name[k] < '0' || name[k] > '9') {
        return false;
    }
    uint64_t nt = 0;
    for (; k < name.size() && name[k] >= '0' && name[k] <= '9'; ++k) {
        nt = nt * 10 + (uint64_t) (name[k] - '0');
        if (nt > 0xffffffffull) {
            return false; // token count out of range for a real snapshot
        }
    }
    node_id  = id;
    n_tokens = (uint32_t) nt;
    return true;
}

// Enforce --slot-save-max-count / --slot-save-max-bytes over `dir` using LRU-by-mtime eviction.
// `just_written` is the state path that was just saved: it is never evicted, but if it ALONE
// exceeds the byte cap it is deleted (with its sidecar) and `oversized` is set so the caller can
// reject the save rather than evict everything else. Operates strictly within `dir`; uses only
// the error_code std::filesystem overloads so it never throws across the server loop.
//
// IMPORTANT: this runs ONLY for the opt-in --slot-save-auto cache (callers gate on
// auto_cache_enabled()); a plain manual --slot-save-path save never reaches it and never deletes
// anything. When a cap is set on the auto cache, --slot-save-path is treated as a server-owned
// store — any regular file in it (other than recognized "<X>.logits" sidecars and "*.tmp"
// temporaries) is an eviction candidate. Point --slot-save-max-count/-mb at a DEDICATED directory;
// do not mix unrelated files into the auto-cache directory. (With no caps set — the default —
// nothing is ever deleted and the directory is left exactly as before.)
// `just_written` is the state path the server built as `slot_save_path + filename`, where
// `slot_save_path` is the raw CLI string. directory_iterator(dir) yields its own spelling
// (`dir / filename`, backslash on Windows), so raw string equality does NOT identify the
// just-saved unit across separator styles. Compare basenames instead: both paths are
// guaranteed to be in `dir`, and auto filenames are unique per directory.
static void slot_save_enforce_limits(const std::string & dir,
                                     int32_t max_count, int64_t max_bytes,
                                     const std::string & just_written,
                                     bool & oversized) {
    oversized = false;
    if (max_count <= 0 && max_bytes <= 0) {
        return; // both unlimited
    }
    const std::string just_written_name = std::filesystem::path(just_written).filename().string();
    const auto is_just_written = [&](const std::string & p) {
        return std::filesystem::path(p).filename().string() == just_written_name;
    };

    std::error_code ec;
    std::vector<slot_save_unit> units;
    uintmax_t this_unit_bytes = 0;

    // First pass: enumerate every regular file once and record the full set of paths so we can
    // tell a real sidecar (sibling of a state file we wrote) from a state file a client happened
    // to name "foo.logits". We must NOT blindly skip every "*.logits" — fs_validate_filename
    // allows that suffix, so a state file literally named "foo.logits" would otherwise escape both
    // caps entirely. Only "<X>.logits" where "<X>" also exists is treated as a sidecar.
    std::vector<std::string> all_files;
    {
        std::set<std::string> present;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) {
                continue;
            }
            all_files.push_back(it->path().string());
            present.insert(all_files.back());
        }

        for (const std::string & p : all_files) {
            std::error_code fec;
            // in-flight temp files are never counted or evicted (a concurrent save owns them). A
            // save streams its state to "<fname>.<pid>.<nonce>.tmp", then renames the ".logits"/
            // ".meta" sidecar temps to their final names AFTER renaming that state temp to <fname>;
            // in that publish window the sidecar temps ("…tmp.logits"/"…tmp.meta") have no base
            // file, so they must be matched here rather than reaped as orphaned sidecars below.
            if ((p.size() >= 4  && p.compare(p.size() - 4,  4,  ".tmp")        == 0) ||
                (p.size() >= 11 && p.compare(p.size() - 11, 11, ".tmp.logits") == 0) ||
                (p.size() >= 9  && p.compare(p.size() - 9,  9,  ".tmp.meta")   == 0)) {
                continue;
            }
            // a "<X>.logits" file is a sidecar ONLY when its state file "<X>" is also present;
            // accounted together with that state file below, so skip it here.
            if (p.size() >= 7 && p.compare(p.size() - 7, 7, ".logits") == 0 &&
                present.count(p.substr(0, p.size() - 7))) {
                continue;
            }
            // a "<X>.meta" file is the auto disk cache's tokens+fingerprint sidecar; treat it
            // exactly like ".logits" — accounted with its state file below, reaped if orphaned.
            if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".meta") == 0 &&
                present.count(p.substr(0, p.size() - 5))) {
                continue;
            }
            // reap an ORPHANED sidecar (its state file was evicted/lost): otherwise these silently
            // accumulate (we never count them) and eat real on-disk space forever.
            if (p.size() >= 7 && p.compare(p.size() - 7, 7, ".logits") == 0 &&
                !present.count(p.substr(0, p.size() - 7))) {
                std::filesystem::remove(p, fec);
                continue;
            }
            if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".meta") == 0 &&
                !present.count(p.substr(0, p.size() - 5))) {
                std::filesystem::remove(p, fec);
                continue;
            }

            slot_save_unit u;
            u.state_path = p;
            u.bytes = std::filesystem::file_size(p, fec);
            if (fec) {
                continue;
            }
            const std::string side = p + ".logits";
            if (present.count(side)) {
                const auto sb = std::filesystem::file_size(side, fec);
                if (!fec) {
                    u.sidecar_path = side;
                    u.bytes += sb;
                }
            }
            const std::string meta = p + ".meta";
            if (present.count(meta)) {
                const auto mb = std::filesystem::file_size(meta, fec);
                if (!fec) {
                    u.meta_path = meta;
                    u.bytes += mb;
                }
            }
            u.mtime = std::filesystem::last_write_time(p, fec);
            if (fec) {
                continue;
            }

            // Tree identity for U5 eviction: the node's own key (chain_hash, n_tokens) from the filename,
            // its parent link + range from the .meta. A file with no delta meta (v1 whole snapshot or a
            // foreign file) stays a parentless root (parent_id 0), so the eviction below reduces to today's
            // flat mtime LRU for it.
            slot_save_parse_node_id(p, u.node_id, u.n_tokens);
            slot_node_meta_probe(p, u.parent_id, u.range_lo, u.range_hi);
            u.is_node = (u.parent_id != 0);

            if (is_just_written(p)) {
                this_unit_bytes = u.bytes;
            }
            units.push_back(std::move(u));
        }
    }

    // a single snapshot larger than the byte cap is rejected: delete only the just-written unit,
    // do NOT cascade-evict every other (valid) snapshot to make room for something that can't fit.
    // NOTE: intentionally a no-op when max_bytes == 0 (byte cap disabled); in count-only mode an
    // individual snapshot's size is never bounded — only --slot-save-max-mb bounds per-snapshot size.
    if (max_bytes > 0 && this_unit_bytes > (uintmax_t) max_bytes) {
        for (const auto & u : units) {
            if (is_just_written(u.state_path)) {
                std::filesystem::remove(u.state_path, ec);
                if (!u.sidecar_path.empty()) {
                    std::filesystem::remove(u.sidecar_path, ec);
                }
                if (!u.meta_path.empty()) {
                    std::filesystem::remove(u.meta_path, ec);
                }
                break;
            }
        }
        oversized = true;
        return;
    }

    // ---- Tree-aware eviction (U5) --------------------------------------------------------------------
    // The auto cache is a FOREST of checkpoint trees, reconstructed here purely from what is on disk (no
    // in-RAM tree map). A v1 whole snapshot — or any foreign/manual file — is a parentless root; a v3
    // delta node points at the parent whose KV prefix it extends (parent_id == the parent file's
    // chain-hash == its filename's middle hex). Two rules make eviction tree-correct:
    //   (a) NEVER evict a node that still has a child on disk — its delta .bin is meaningless without its
    //       base — so we only ever evict LEAVES (child_count[node_id] == 0), oldest leaf first, which
    //       peels a lineage tip-to-root.
    //   (b) Age whole TREES by their most-recent node (tree_recency = MAX mtime in the tree) so a hot
    //       lineage keeps its cold shared base; the least-recently-used tree is drained before a warmer
    //       one is touched.
    // When every file is a v1 root (child_count all zero, each its own tree), tree_recency[root] == the
    // file's own mtime and every file is a leaf, so this reduces EXACTLY to today's flat mtime LRU
    // (golden-safe for the incremental-OFF path). Recomputed from disk each pass => cross-process correct.

    auto remove_unit_files = [&](const slot_save_unit & u) {
        std::filesystem::remove(u.state_path, ec);
        if (!u.sidecar_path.empty()) {
            std::filesystem::remove(u.sidecar_path, ec);
        }
        if (!u.meta_path.empty()) {
            std::filesystem::remove(u.meta_path, ec);
        }
    };

    // A node's on-disk identity is the PAIR (chain_hash, n_tokens): a continuation that does not cross a
    // whole-block boundary shares its parent's chain_hash, so chain_hash ALONE would make the child
    // collide with — indeed parent_id == node_id, self-reference — its parent, pinning the true tip as
    // unevictable and defeating the caps. n_tokens (from the filename) disambiguates. The parent link is
    // the pair (parent_id, range_lo) — exactly the pair U4 restore feeds to auto_state_filename.
    using node_key = std::pair<uint64_t, uint32_t>; // (chain_hash, n_tokens)
    const auto self_key   = [](const slot_save_unit & u) -> node_key { return { u.node_id,   u.n_tokens }; };
    const auto parent_key = [](const slot_save_unit & u) -> node_key { return { u.parent_id, u.range_lo  }; };

    // (chain_hash, n_tokens) -> index, for parent-link resolution. Auto filenames are unique per pair; a
    // non-auto file has node_id 0 and is never a parent target.
    std::map<node_key, size_t> node_by_key;
    for (size_t i = 0; i < units.size(); ++i) {
        if (units[i].node_id != 0) {
            node_by_key[self_key(units[i])] = i;
        }
    }

    std::vector<char> alive(units.size(), 1);

    // Reap orphan deltas up front: a delta node whose base file is gone can never be restored (a base-less
    // delta .bin would corrupt a compose-load), so it is dead weight — delete it regardless of the caps.
    // Evicting one orphan can orphan its own children, so iterate to a fixed point. just_written is never
    // touched (a freshly saved node had its parent verified present at save time).
    for (bool changed = true; changed; ) {
        changed = false;
        for (size_t i = 0; i < units.size(); ++i) {
            if (!alive[i] || units[i].parent_id == 0 || is_just_written(units[i].state_path)) {
                continue;
            }
            const auto it = node_by_key.find(parent_key(units[i]));
            if (it == node_by_key.end() || !alive[it->second]) {
                remove_unit_files(units[i]);
                SRV_INF("auto-cache: removed orphan delta snapshot %s\n", units[i].state_path.c_str());
                alive[i] = 0;
                if (units[i].node_id != 0) {
                    const auto self = node_by_key.find(self_key(units[i]));
                    if (self != node_by_key.end() && self->second == i) {
                        node_by_key.erase(self);
                    }
                }
                changed = true;
            }
        }
    }

    // child_count[(chain_hash, n_tokens)] = live children of that node (a node is a LEAF iff
    // child_count[self_key] == 0).
    std::map<node_key, size_t> child_count;
    for (size_t i = 0; i < units.size(); ++i) {
        if (alive[i] && units[i].parent_id != 0) {
            child_count[parent_key(units[i])]++;
        }
    }

    // Root index per node (walk parent links to a parentless node) + tree_recency = MAX mtime over each
    // tree. root_of[i] is always an alive index; a bounded hop count guards a corrupt cycle.
    std::vector<size_t> root_of(units.size(), 0);
    for (size_t i = 0; i < units.size(); ++i) {
        if (!alive[i]) {
            continue;
        }
        size_t cur = i;
        for (size_t hops = 0; hops <= units.size(); ++hops) {
            if (units[cur].parent_id == 0) {
                break; // parentless => this is the root
            }
            const auto it = node_by_key.find(parent_key(units[cur]));
            if (it == node_by_key.end() || !alive[it->second] || it->second == cur) {
                break; // post-reap this should not happen; treat cur as the root defensively
            }
            cur = it->second;
        }
        root_of[i] = cur;
    }

    std::unordered_map<size_t, std::filesystem::file_time_type> tree_recency;
    for (size_t i = 0; i < units.size(); ++i) {
        if (!alive[i]) {
            continue;
        }
        const size_t r = root_of[i];
        const auto it = tree_recency.find(r);
        if (it == tree_recency.end() || it->second < units[i].mtime) {
            tree_recency[r] = units[i].mtime;
        }
    }

    size_t    count = 0;
    uintmax_t total = 0;
    for (size_t i = 0; i < units.size(); ++i) {
        if (alive[i]) {
            count++;
            total += units[i].bytes;
        }
    }

    // Pick the evictable leaf with the smallest (tree_recency[root], mtime): the oldest tip of the
    // least-recently-used tree. Returns units.size() when nothing is evictable (every remaining node has
    // a live child, or all that is left is just_written).
    auto pick_leaf = [&]() -> size_t {
        size_t best = units.size();
        for (size_t i = 0; i < units.size(); ++i) {
            if (!alive[i] || is_just_written(units[i].state_path)) {
                continue;
            }
            if (units[i].node_id != 0) {
                const auto cc = child_count.find(self_key(units[i]));
                if (cc != child_count.end() && cc->second > 0) {
                    continue; // not a leaf: a delta still depends on it
                }
            }
            if (best == units.size()) {
                best = i;
                continue;
            }
            const auto & ur = tree_recency[root_of[i]];
            const auto & br = tree_recency[root_of[best]];
            bool better;
            if      (ur < br) { better = true; }
            else if (br < ur) { better = false; }
            else              { better = (units[i].mtime < units[best].mtime); }
            if (better) {
                best = i;
            }
        }
        return best;
    };

    auto evict_leaf = [&]() -> bool {
        const size_t i = pick_leaf();
        if (i == units.size()) {
            return false;
        }
        remove_unit_files(units[i]);
        SRV_INF("auto-cache: evicted %s snapshot %s\n",
                units[i].is_node ? "leaf delta" : "whole", units[i].state_path.c_str());
        alive[i] = 0;
        total -= std::min(total, (uintmax_t) units[i].bytes);
        count = (count > 0) ? count - 1 : 0;
        if (units[i].parent_id != 0) { // evicting a leaf may expose its parent as a new leaf
            const auto it = child_count.find(parent_key(units[i]));
            if (it != child_count.end() && it->second > 0) {
                it->second--;
            }
        }
        return true;
    };

    if (max_count > 0) {
        while (count > (size_t) max_count) {
            if (!evict_leaf()) {
                SRV_WRN("%s", "slot-save cache is over --slot-save-max-count but every remaining snapshot "
                              "has a live child delta; leaving it above the limit\n");
                break;
            }
        }
    }
    if (max_bytes > 0) {
        while (total > (uintmax_t) max_bytes) {
            if (!evict_leaf()) {
                SRV_WRN("%s", "slot-save cache is over --slot-save-max-bytes but every remaining snapshot "
                              "has a live child delta; leaving it above the limit\n");
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// --- Auto disk prompt/KV cache (opt-in: --slot-save-auto) ---
//
// Persists per-slot KV snapshots to disk (state file + '.meta' [tokens + fingerprint]
// + '.logits' sidecar) and indexes them by a chained hash over token IDs, so a cold
// process can reuse a warm process's KV with no client/router involvement.
//
// Design invariants (all must hold; comments below reference them by number):
//   1. Off by default: every hook's FIRST statement is auto_cache_enabled(); when
//      false there is no scan, index, hashing, or allocation — behavior is unchanged.
//   2. Never restore on hash alone: the snapshot's token-ID array must byte-compare
//      equal to the request prefix before any restore (collision-safe).
//   3. Model identity: each snapshot carries a fingerprint (model/vocab/ctx/rope/
//      KV-type/FULL-vs-attention/LoRA); a mismatch refuses the restore.
//   4. Fallback totality: any failure (corrupt file, fp/vocab mismatch, IO error,
//      no match) falls back to a normal prefill — never crash, never wrong output.
//   5. Hot-path purity: the multi-GB save runs only on slot release/reassign, never
//      during generation; restore happens once before prefill.
//
// Concurrency: all slot work runs on the single server-loop thread, so the index is
// single-threaded and the mutex below is uncontended today; it becomes load-bearing
// only if the save I/O is later moved to a worker thread (do not make save async
// without keeping the mutex honest). Independent of legacy --prompt-cache and the
// in-memory prefix-reuse path; auto-restore fires only when in-memory reuse is poor.
// ---------------------------------------------------------------------------

static constexpr uint32_t SLOT_META_MAGIC   = 0x544D4B4Cu; // "LKMT" (llama kv meta), LE
static constexpr uint32_t SLOT_META_VERSION = 1u;
// Media whole snapshots use v2 (v1 layout + projector/media identity records). Delta nodes retain
// v3, which keeps all existing incremental cache sidecars byte-compatible.
static constexpr uint32_t SLOT_META_VERSION_MEDIA = 2u;
static constexpr uint32_t SLOT_META_VERSION_NODE = 3u;
// v4 combines the v2 media tail with the v3 delta-node tail, in that order.
static constexpr uint32_t SLOT_META_VERSION_MEDIA_NODE = 4u;
// v5/v6 identify range snapshots written after DSV4 gained a real range-state
// serializer. Older v3/v4 DSV4 deltas can contain a second complete raw KV and
// must remain permanently ineligible for automatic restore.
static constexpr uint32_t SLOT_META_VERSION_SAFE_NODE = 5u;
static constexpr uint32_t SLOT_META_VERSION_SAFE_MEDIA_NODE = 6u;
// v7-v10 add the auto-snapshot state ABI.  A state file's payload layout is not
// self-describing, so an incompatible reader must reject it before attempting a
// load rather than treating an EOF as a corrupt checkpoint.
static constexpr uint32_t SLOT_META_VERSION_STATE_ABI = 7u;
static constexpr uint32_t SLOT_META_VERSION_STATE_ABI_MEDIA = 8u;
static constexpr uint32_t SLOT_META_VERSION_STATE_ABI_SAFE_NODE = 9u;
static constexpr uint32_t SLOT_META_VERSION_STATE_ABI_SAFE_MEDIA_NODE = 10u;
// Bump whenever the serialized llama state consumed by automatic snapshots changes.
// v2: Qwen4-Exp QSA state switched from the fork's serialized history to upstream's indexer KV layout.
// v3: gate snapshots on executable version (build number + commit). Recurrent/hybrid state folds
// the full prefix through the then-current algorithms, so state computed by older code is unsound
// even when the serialization layout is unchanged. Bumping purges all pre-fix on-disk snapshots.
static constexpr uint32_t AUTO_SNAPSHOT_STATE_ABI = 3u;
static constexpr uint32_t SLOT_META_MEDIA_MAX = 4096u;
static constexpr uint32_t SLOT_META_ID_MAX    = 256u;

// Model/quant/context fingerprint that MUST match for a restore to be sound. All
// fields are stable inference-affecting identity captured once at model load and
// compared by exact equality (pure-CPU int compares). See invariant 3. The blob
// produced by llama_state_seq_save_file is only safe to load into a context with
// identical KV geometry — a Q4_0-KV blob loaded into an F16 ctx, or a different
// rope/yarn scale (positions are baked into the saved state), silently corrupts —
// so cache_type_k/v and rope_scale are NOT optional.
struct model_fp {
    uint64_t fp_model      = 0; // hash of model metadata, file identity, projector, and KV-affecting transforms
    uint32_t fp_n_vocab    = 0;
    uint32_t fp_n_ctx_train= 0;
    uint32_t fp_n_embd     = 0;
    uint32_t fp_n_layer    = 0;
    uint32_t fp_rope_type  = 0;
    uint32_t fp_cache_k    = 0; // ggml_type of K cache (enum int)
    uint32_t fp_cache_v    = 0; // ggml_type of V cache (enum int)
    uint32_t fp_n_ctx      = 0; // effective per-seq n_ctx
    uint32_t fp_kv_full    = 0; // 1 if COMMON_CONTEXT_SEQ_RM_TYPE_FULL else 0
    uint32_t fp_block      = 0; // slot_save_block this snapshot was hashed with
    uint64_t fp_rope_scale = 0; // bit-pattern of effective rope_freq_scale (position-critical)
    // rope_freq_base and ALL YaRN params also bake positions into the saved KV state exactly as
    // rope_freq_scale does — a same-model run differing only in --rope-freq-base or any --yarn-*
    // flag would otherwise pass the fingerprint and silently restore positionally-corrupt state.
    // All are bit-cast (float->u32) into identity; yarn_orig_ctx is an int. "0/negative = use
    // model-trained value" is normalized in auto_compute_fingerprint so equal effective configs match.
    uint64_t fp_rope_base       = 0; // bit-pattern of effective rope_freq_base
    uint32_t fp_yarn_ext        = 0; // bit-pattern of yarn_ext_factor
    uint32_t fp_yarn_attn       = 0; // bit-pattern of yarn_attn_factor
    uint32_t fp_yarn_beta_fast  = 0; // bit-pattern of yarn_beta_fast
    uint32_t fp_yarn_beta_slow  = 0; // bit-pattern of yarn_beta_slow
    uint32_t fp_yarn_orig_ctx   = 0; // yarn_orig_ctx (int)
    uint64_t fp_lora       = 0; // hash of active LoRA-set ids+scales (0 if none)
    // refuse cross-shape restores: 1 if the server was launched with --mmproj (mctx != nullptr),
    // else 0. The auto-cache only ever persists text-only prefixes, but mmproj-aware rope (M-RoPE)
    // and projector wiring CAN alter the text KV layout, so we conservatively REFUSE to cross-load
    // a text-only-server snapshot into an mmproj server (or vice-versa) — they get disjoint stores.
    // Removing this bit later would require proving the text KV layout is identical across the two
    // deployment shapes.
    uint32_t fp_mmproj_loaded   = 0;
    // Projector identity is persisted only by v2 media sidecars. Text-only v1/v3 units remain
    // projector-independent and therefore keep their frozen layout.
    uint64_t fp_mmproj          = 0;
    // Serialized llama-state layout used by automatic snapshots. Zero is legacy metadata that
    // predates an explicit ABI and must never match a current snapshot.
    uint32_t fp_state_abi       = 0;
    // Executable identity that produced the state. Files predating these fields are
    // shorter on disk and fail the read; same-source rebuilds keep the values.
    uint32_t fp_build           = 0; // llama_build_number()
    uint64_t fp_commit          = 0; // FNV-1a of llama_commit()

    // exact field-by-field equality (C++17: no defaulted operator==). Any difference REFUSES the
    // restore (invariant 3). Note: fp_block is intentionally part of identity — a snapshot hashed
    // with a different block size cannot be longest-prefix-matched against the current index.
    // fp_n_ctx is intentionally excluded: positions are absolute, capacity is enforced at
    // restore, and position-affecting ctx differences already surface via the rope fields.
    bool operator==(const model_fp & o) const {
        return fp_model == o.fp_model && fp_n_vocab == o.fp_n_vocab &&
               fp_n_ctx_train == o.fp_n_ctx_train && fp_n_embd == o.fp_n_embd &&
               fp_n_layer == o.fp_n_layer && fp_rope_type == o.fp_rope_type &&
               fp_cache_k == o.fp_cache_k && fp_cache_v == o.fp_cache_v &&
               fp_kv_full == o.fp_kv_full &&
               fp_block == o.fp_block && fp_rope_scale == o.fp_rope_scale &&
               fp_rope_base == o.fp_rope_base && fp_yarn_ext == o.fp_yarn_ext &&
               fp_yarn_attn == o.fp_yarn_attn && fp_yarn_beta_fast == o.fp_yarn_beta_fast &&
               fp_yarn_beta_slow == o.fp_yarn_beta_slow && fp_yarn_orig_ctx == o.fp_yarn_orig_ctx &&
               fp_lora == o.fp_lora && fp_mmproj_loaded == o.fp_mmproj_loaded &&
               fp_state_abi == o.fp_state_abi &&
               fp_build == o.fp_build && fp_commit == o.fp_commit &&
               // v1 text and v3 text-delta sidecars deliberately do not carry a
               // projector hash. Zero is therefore an "identity not applicable"
               // sentinel for those formats, not a hash mismatch. v2 media
               // sidecars always carry a nonzero projector fingerprint, and so
               // still require an exact match.
               (fp_mmproj == 0 || o.fp_mmproj == 0 || fp_mmproj == o.fp_mmproj);
    }
};

// 64-bit chained block hash over token IDs. Each token folds via FNV-1a then a
// splitmix avalanche; block k's output seeds block k+1, so the hash at every block
// boundary commits to the ENTIRE prefix [0, (k+1)*B). Collision resistance is only
// a candidate-narrowing accelerator: we NEVER trust it alone (invariant 2) — the
// caller byte-verifies tokens before any restore. Block boundaries are the only
// resumable prefix lengths (vLLM-APC / SGLang-radix granularity).
static inline uint64_t auto_hash_mix64(uint64_t h, uint64_t value) {
    h ^= value;
    h *= 0x100000001b3ULL;                                  // FNV-1a 64-bit prime
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 32; // splitmix64 finalize
    return h;
}

static inline uint64_t auto_hash_mix(uint64_t h, int32_t tok) {
    return auto_hash_mix64(h, (uint64_t) (uint32_t) tok);
}

// Stable enough file identity for the disk KV cache. This is deliberately not a
// content hash: it runs at server startup, and canonical path + size + mtime
// reliably invalidates a locally replaced model, LoRA, or projector without
// reading multi-GB weight files again.
static uint64_t auto_file_identity_hash(const std::string & path) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
    const std::string identity_path = ec ? path : canonical.generic_u8string();
    for (const unsigned char c : identity_path) {
        hash ^= (uint64_t) c;
        hash *= 0x100000001b3ULL;
    }
    if (ec) {
        return auto_hash_mix64(hash, UINT64_MAX);
    }

    const uintmax_t size = std::filesystem::file_size(canonical, ec);
    if (ec) {
        return auto_hash_mix64(hash, UINT64_MAX - 1);
    }
    const auto modified = std::filesystem::last_write_time(canonical, ec);
    if (ec) {
        return auto_hash_mix64(hash, UINT64_MAX - 2);
    }
    hash = auto_hash_mix64(hash, (uint64_t) size);
    return auto_hash_mix64(hash, (uint64_t) modified.time_since_epoch().count());
}

// Fingerprint the projector's GGUF header plus its file identity. Media KV
// embeddings depend on projector weights and geometry, so a projector swap must
// invalidate a media disk snapshot even when the text model is unchanged.
static bool mmproj_header_fingerprint(const std::string & path, uint64_t & out) {
    out = 0;
    gguf_init_params params = { true, nullptr };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (gctx == nullptr) {
        return false;
    }

    uint64_t hash = 0xcbf29ce484222325ULL;
    auto mix_bytes = [&hash](const void * ptr, size_t size) {
        const auto * bytes = static_cast<const unsigned char *>(ptr);
        for (size_t i = 0; i < size; ++i) {
            hash ^= (uint64_t) bytes[i];
            hash *= 0x100000001b3ULL;
        }
    };
    auto mix_u64 = [&hash](uint64_t value) {
        hash = auto_hash_mix64(hash, value);
    };
    auto mix_string = [&](const char * value) {
        const size_t size = strlen(value);
        mix_u64(size);
        mix_bytes(value, size);
    };
    auto scalar_size = [](gguf_type type) -> size_t {
        switch (type) {
            case GGUF_TYPE_UINT8:  case GGUF_TYPE_INT8:  case GGUF_TYPE_BOOL:    return 1;
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:                         return 2;
            case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
            default:                                                             return 0;
        }
    };

    const int64_t n_kv = gguf_get_n_kv(gctx);
    mix_u64((uint64_t) n_kv);
    for (int64_t i = 0; i < n_kv; ++i) {
        mix_string(gguf_get_key(gctx, i));
        const gguf_type type = gguf_get_kv_type(gctx, i);
        mix_u64((uint64_t) type);
        if (type == GGUF_TYPE_STRING) {
            mix_string(gguf_get_val_str(gctx, i));
        } else if (type == GGUF_TYPE_ARRAY) {
            const gguf_type array_type = gguf_get_arr_type(gctx, i);
            const size_t array_count = gguf_get_arr_n(gctx, i);
            mix_u64((uint64_t) array_type);
            mix_u64(array_count);
            if (array_type == GGUF_TYPE_STRING) {
                for (size_t j = 0; j < array_count; ++j) {
                    mix_string(gguf_get_arr_str(gctx, i, j));
                }
            } else if (array_count > 0 && scalar_size(array_type) > 0) {
                mix_bytes(gguf_get_arr_data(gctx, i), array_count * scalar_size(array_type));
            }
        } else if (scalar_size(type) > 0) {
            mix_bytes(gguf_get_val_data(gctx, i), scalar_size(type));
        }
    }
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    mix_u64((uint64_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        mix_string(gguf_get_tensor_name(gctx, i));
        mix_u64((uint64_t) gguf_get_tensor_type(gctx, i));
        const int64_t * shape = gguf_get_tensor_ne(gctx, i);
        for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            mix_u64((uint64_t) shape[dim]);
        }
    }
    gguf_free(gctx);

    mix_u64(auto_file_identity_hash(path));
    out = hash;
    return true;
}

// Returns, for each block boundary b in [1 .. n/B], the cumulative chain hash
// committing to tokens[0 .. b*B). out[k] = hash of prefix length (k+1)*B. The
// chain is salted with `salt` (the model fingerprint hash) so two different models
// can never produce the same boundary hash for identical tokens. A trailing
// partial block is NOT a boundary (only whole-block prefixes are index keys).
static std::vector<uint64_t> auto_block_hashes(
        const llama_tokens & toks, int B, uint64_t salt, uint64_t * full_hash_out = nullptr) {
    std::vector<uint64_t> out;
    if (B <= 0) {
        if (full_hash_out) {
            *full_hash_out = 0;
        }
        return out;
    }
    out.reserve(toks.size() / (size_t) B);
    uint64_t h = 0xcbf29ce484222325ULL ^ salt; // FNV offset basis, fingerprint-salted
    for (size_t i = 0; i < toks.size(); ++i) {
        h = auto_hash_mix(h, toks[i]);
        if ((i + 1) % (size_t) B == 0) {
            out.push_back(h);
        }
    }
    if (full_hash_out) {
        *full_hash_out = h;
    }
    return out;
}

static inline uint64_t auto_hash_splitmix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// Same prefix chain as the text-only variant, but each media cell commits to the
// uploaded-media identity and its position inside the chunk. Boundaries strictly
// inside a chunk are omitted: a saved KV prefix must never end halfway through an
// embedding sequence. Empty media is intentionally bit-identical to v1 hashing.
static std::vector<uint64_t> auto_block_hashes(const llama_tokens & cells,
                                               const std::vector<server_media_record> & media,
                                               int B, uint64_t salt, uint64_t fp_mmproj,
                                               uint64_t * full_hash_out = nullptr) {
    if (media.empty()) {
        return auto_block_hashes(cells, B, salt, full_hash_out);
    }
    std::vector<uint64_t> out;
    if (B <= 0) {
        if (full_hash_out) {
            *full_hash_out = 0;
        }
        return out;
    }
    out.reserve(cells.size() / (size_t) B);
    size_t record_index = 0;
    bool seeded = false;
    uint64_t record_seed = 0;
    uint64_t h = 0xcbf29ce484222325ULL ^ salt;
    for (size_t i = 0; i < cells.size(); ++i) {
        if (cells[i] == LLAMA_TOKEN_NULL) {
            while (record_index < media.size() && i >= (size_t) media[record_index].start_idx + media[record_index].n_tokens) {
                ++record_index;
                seeded = false;
            }
            if (record_index >= media.size() || i < media[record_index].start_idx) {
                if (full_hash_out) {
                    *full_hash_out = 0;
                }
                return {}; // corrupt/incomplete media layout; never index it
            }
            const auto & record = media[record_index];
            if (!seeded) {
                uint64_t id_hash = 0xcbf29ce484222325ULL;
                for (unsigned char c : record.id) {
                    id_hash ^= (uint64_t) c;
                    id_hash *= 0x100000001b3ULL;
                }
                uint64_t shape = 0;
                shape = auto_hash_mix(shape, (int32_t) record.n_tokens);
                shape = auto_hash_mix(shape, (int32_t) record.n_pos);
                shape = auto_hash_mix(shape, (int32_t) record.is_audio);
                record_seed = id_hash ^ shape ^ fp_mmproj;
                seeded = true;
            }
            h = auto_hash_mix64(h, auto_hash_splitmix64(record_seed ^ (uint64_t) (i - record.start_idx)));
        } else {
            h = auto_hash_mix(h, cells[i]);
        }
        // A media chunk can cover every block-aligned position in a short prompt.
        // Its end is also a safe deterministic resume point, so index it as well.
        const bool at_chunk_end = cells[i] == LLAMA_TOKEN_NULL && record_index < media.size() &&
                                  i + 1 == (size_t) media[record_index].start_idx + media[record_index].n_tokens;
        if (((i + 1) % (size_t) B == 0 || at_chunk_end) &&
            boundary_is_chunk_safe(cells, media, i + 1)) {
            out.push_back(h);
        }
    }
    // A complete prompt never ends inside a chunk. Keep even a tiny media-only
    // prompt indexable when it did not cross either a block or a chunk boundary.
    if (out.empty() && !cells.empty() && boundary_is_chunk_safe(cells, media, cells.size())) {
        out.push_back(h);
    }
    if (full_hash_out) {
        *full_hash_out = h;
    }
    return out;
}

struct auto_prefix_hash {
    uint32_t n_tokens;
    uint64_t hash;
};

// Exact, resumable prefix hashes for lookup. Unlike block hashes, each entry commits to the
// entire snapshot prefix, including a trailing partial block. Media-chunk interiors are omitted.
static std::vector<auto_prefix_hash> auto_prefix_hashes(const llama_tokens & toks, uint64_t salt) {
    std::vector<auto_prefix_hash> out;
    out.reserve(toks.size());
    uint64_t h = 0xcbf29ce484222325ULL ^ salt;
    for (size_t i = 0; i < toks.size(); ++i) {
        h = auto_hash_mix(h, toks[i]);
        out.push_back({ (uint32_t) (i + 1), h });
    }
    return out;
}

static std::vector<auto_prefix_hash> auto_prefix_hashes(
        const llama_tokens & cells, const std::vector<server_media_record> & media,
        uint64_t salt, uint64_t fp_mmproj) {
    if (media.empty()) {
        return auto_prefix_hashes(cells, salt);
    }
    std::vector<auto_prefix_hash> out;
    out.reserve(cells.size());
    size_t record_index = 0;
    bool seeded = false;
    uint64_t record_seed = 0;
    uint64_t h = 0xcbf29ce484222325ULL ^ salt;
    for (size_t i = 0; i < cells.size(); ++i) {
        bool at_chunk_end = false;
        if (cells[i] == LLAMA_TOKEN_NULL) {
            while (record_index < media.size() && i >= (size_t) media[record_index].start_idx + media[record_index].n_tokens) {
                ++record_index;
                seeded = false;
            }
            if (record_index >= media.size() || i < media[record_index].start_idx) {
                return {}; // corrupt/incomplete media layout; never restore from it
            }
            const auto & record = media[record_index];
            if (!seeded) {
                uint64_t id_hash = 0xcbf29ce484222325ULL;
                for (unsigned char c : record.id) {
                    id_hash ^= (uint64_t) c;
                    id_hash *= 0x100000001b3ULL;
                }
                uint64_t shape = 0;
                shape = auto_hash_mix(shape, (int32_t) record.n_tokens);
                shape = auto_hash_mix(shape, (int32_t) record.n_pos);
                shape = auto_hash_mix(shape, (int32_t) record.is_audio);
                record_seed = id_hash ^ shape ^ fp_mmproj;
                seeded = true;
            }
            h = auto_hash_mix64(h, auto_hash_splitmix64(record_seed ^ (uint64_t) (i - record.start_idx)));
            at_chunk_end = i + 1 == (size_t) record.start_idx + record.n_tokens;
        } else {
            h = auto_hash_mix(h, cells[i]);
        }
        if (cells[i] != LLAMA_TOKEN_NULL || at_chunk_end) {
            out.push_back({ (uint32_t) (i + 1), h });
        }
    }
    return out;
}

// One in-memory index entry: the longest snapshot that reaches a given block
// boundary. Mirrors slot_save_unit's mtime LRU semantics for reconciliation.
struct auto_cache_entry {
    std::string state_path; // full state file path (sidecars derived via *_path helpers)
    uint32_t    n_tokens = 0;
    model_fp    fp;         // snapshot's fingerprint (must equal the live one to be used)
    // PINNED: a sibling "<state_path>.pin" marker exists. A pinned entry is NEVER dropped from its
    // by_boundary bucket when the per-boundary cap (AUTO_MAX_CANDIDATES_PER_BOUNDARY) is exceeded, so a
    // pinned base — the SHORTEST entry in a bucket shared with many longer divergent siblings, yet the
    // only real strict-prefix parent the incremental save parent-find can use — stays findable past 32
    // warm siblings. Set from disk during the scan; re-stat'd authoritatively when a drop is forced (a
    // .pin touched AFTER the entry was first indexed — the normal deploy order — is still honoured).
    bool        pinned = false;
};

// boundary-hash -> entries covering that prefix length, used by PART restore and
// incremental-parent selection. Touched only from the single server-loop thread in v1 (mtx documented above). `scanned`
// guards the one-time startup scan; `dir_mtime`/`last_refresh` drive the cheap
// cross-process refresh (see auto_index_refresh): a peer process that writes a new
// snapshot bumps the slot-save directory's mtime, which the next lookup notices and
// re-scans — so a freshly-created cache becomes visible to OTHER processes without a
// restart (no inotify/no background thread; one stat per gated check).
struct auto_cache_index {
    std::mutex mtx;
    // boundary-hash -> snapshots reaching that prefix length, longest first. Kept multi-valued so a
    // longer (superset) snapshot never shadows a shorter exact-length one: a FULL/recurrent/hybrid/SWA
    // model can only restore a snapshot that is a WHOLE prefix of the request, so when the request ends
    // before the longer snapshot the shorter one is the ONLY usable candidate (auto_index_lookup picks
    // model-appropriately). Incremental saving makes overlapping supersets the common case.
    std::unordered_map<uint64_t, std::vector<auto_cache_entry>> by_boundary;
    // exact full-prefix hash -> snapshots ending at that exact prefix. This is the restore index:
    // it rejects divergent tails before any .meta file needs to be opened.
    std::unordered_map<uint64_t, std::vector<auto_cache_entry>> by_prefix;
    std::unordered_set<std::string> indexed_files;    // state paths already scanned (incremental refresh)
    bool scanned = false;
    std::filesystem::file_time_type dir_mtime{};      // dir mtime as of the last scan
    std::chrono::steady_clock::time_point last_refresh{}; // throttle: skip stat storms in a burst
};

// Cross-process refresh throttle: at most one dir-mtime stat per this interval on the hot lookup
// path (a forced refresh on a lookup miss bypasses it). Sub-second so a peer's new snapshot is
// visible within ~1 prefill of being written — effectively immediate from the user's view.
static constexpr int AUTO_REFRESH_MIN_MS = 1000;

// Multi-candidate index bounds. A boundary may be reached by several snapshots of different lengths
// (incremental saving makes every save a superset of the previous). They are kept longest-first so a
// longer snapshot never shadows a shorter exact-length one that a FULL model needs; the per-boundary
// list is capped (dropping the shortest UNPINNED entry — a pinned base is never dropped). A RESTORE
// lookup returns at most AUTO_MAX_RESTORE_ATTEMPTS candidates for the caller to try in order (each
// attempt is an expensive .meta read + byte-compare); the incremental SAVE parent-find instead passes
// SIZE_MAX so the deepest strict-prefix parent (the SHORTEST entry, e.g. a pinned base) is never hidden
// by the cap behind longer divergent siblings sharing the same boundary bucket.
static constexpr size_t AUTO_MAX_CANDIDATES_PER_BOUNDARY = 32;
static constexpr size_t AUTO_MAX_RESTORE_ATTEMPTS        = 4;

// Sidecar path twins for an auto snapshot's state file. `.logits` is the committed
// (byte-identical) regenerate sidecar; `.meta` is the NEW tokens+fingerprint
// sidecar this feature adds so the startup scan / pre-restore verify reads only a
// tiny file, never the multi-GB state.
static std::string slot_meta_sidecar_path(const std::string & state_filepath) {
    return state_filepath + ".meta";
}

// Best-effort atomic write of the .meta sidecar (LE, temp+rename — the exact idiom
// of slot_logits_write). Layout: magic/version, fingerprint fields including state ABI, tok_count,
// chain_hash, then int32 tokens[tok_count]. Returns true on success. Never throws.
static bool slot_meta_write(const std::string & state_filepath,
                            const model_fp & fp,
                            const llama_tokens & toks,
                            uint64_t chain_hash,
                            bool     is_node   = false, // true => delta-node meta (v3) with parent+range
                            uint64_t parent_id = 0,     // parent node's chain_hash (0 = root)
                            uint32_t range_lo  = 0,     // this node's .bin holds KV cells [range_lo,
                            uint32_t range_hi  = 0,     // range_hi); ignored for a whole snapshot
                            const std::vector<server_media_record> & media = {}) {
    if (media.size() > SLOT_META_MEDIA_MAX) {
        return false;
    }
    for (const auto & record : media) {
        if (record.id.empty() || record.id.size() > SLOT_META_ID_MAX) {
            return false;
        }
    }
    const std::string sidecar = slot_meta_sidecar_path(state_filepath);
    const std::string tmp     = sidecar + ".tmp";

    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    auto put_u32 = [&](uint32_t v) {
        const unsigned char b[4] = {
            (unsigned char)( v        & 0xFF),
            (unsigned char)((v >> 8)  & 0xFF),
            (unsigned char)((v >> 16) & 0xFF),
            (unsigned char)((v >> 24) & 0xFF),
        };
        f.write((const char *) b, 4);
    };
    auto put_u64 = [&](uint64_t v) {
        put_u32((uint32_t)(v & 0xFFFFFFFFu));
        put_u32((uint32_t)(v >> 32));
    };
    put_u32(SLOT_META_MAGIC);
    put_u32(is_node ? (media.empty() ? SLOT_META_VERSION_STATE_ABI_SAFE_NODE : SLOT_META_VERSION_STATE_ABI_SAFE_MEDIA_NODE)
                    : (media.empty() ? SLOT_META_VERSION_STATE_ABI           : SLOT_META_VERSION_STATE_ABI_MEDIA));
    put_u64(fp.fp_model);
    put_u32(fp.fp_n_vocab);
    put_u32(fp.fp_n_ctx_train);
    put_u32(fp.fp_n_embd);
    put_u32(fp.fp_n_layer);
    put_u32(fp.fp_rope_type);
    put_u32(fp.fp_cache_k);
    put_u32(fp.fp_cache_v);
    put_u32(fp.fp_n_ctx);
    put_u32(fp.fp_kv_full);
    put_u32(fp.fp_block);
    put_u64(fp.fp_rope_scale);
    // rope_freq_base + YaRN fingerprint fields
    put_u64(fp.fp_rope_base);
    put_u32(fp.fp_yarn_ext);
    put_u32(fp.fp_yarn_attn);
    put_u32(fp.fp_yarn_beta_fast);
    put_u32(fp.fp_yarn_beta_slow);
    put_u32(fp.fp_yarn_orig_ctx);
    put_u64(fp.fp_lora);
    // mmproj deployment-shape bit — refuses cross-shape restores.
    put_u32(fp.fp_mmproj_loaded);
    put_u32(fp.fp_state_abi);
    put_u32(fp.fp_build);
    put_u64(fp.fp_commit);
    put_u32((uint32_t) toks.size());
    put_u64(chain_hash);
    // token IDs as raw LE int32 (llama_token == int32_t; llama.cpp's on-disk
    // contract is native-LE, matching slot_logits_write's float payload).
    f.write((const char *) toks.data(), (std::streamsize) toks.size() * sizeof(int32_t));
    // Media identity data needed to verify a future request and to rehydrate tracking after
    // a disk restore. It follows the frozen common payload.
    if (!media.empty()) {
        put_u64(fp.fp_mmproj);
        put_u32((uint32_t) media.size());
        for (const auto & record : media) {
            put_u32(record.start_idx);
            put_u32(record.n_tokens);
            put_u32(record.n_pos);
            put_u32(record.nx);
            put_u32(record.ny);
            put_u32(record.is_audio);
            put_u32((uint32_t) record.id.size());
            f.write(record.id.data(), (std::streamsize) record.id.size());
        }
    }
    // Delta-node section: the KV .bin holds only cells [range_lo, range_hi); parent_id
    // chains this node to the snapshot it extends (0 = root). It follows any v2 media tail.
    if (is_node) {
        put_u64(parent_id);
        put_u32(range_lo);
        put_u32(range_hi);
    }
    f.flush();
    if (!f.good()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    f.close();
    std::error_code ec;
    std::filesystem::rename(tmp, sidecar, ec); // atomic replace
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

// Read a .meta sidecar. Returns true and fills `fp_out` + `toks_out` iff a valid
// sidecar exists. Any short read / bad magic / version mismatch => false with
// outputs cleared (invariant 4). Never throws. Note: `chain_hash` is recorded for
// debuggability but the authority for reuse is always the byte-compared tokens.
static bool slot_meta_read(const std::string & state_filepath,
                           model_fp & fp_out,
                           llama_tokens & toks_out,
                           uint64_t * parent_out   = nullptr,  // delta-node fields (v3); for a v1
                           uint32_t * range_lo_out = nullptr,  // whole snapshot they default to a
                           uint32_t * range_hi_out = nullptr,  // root covering [0, tok_count)
                           std::vector<server_media_record> * media_out = nullptr,
                           uint32_t * version_out = nullptr) {
    fp_out = model_fp{};
    toks_out.clear();
    if (media_out) {
        media_out->clear();
    }
    const std::string sidecar = slot_meta_sidecar_path(state_filepath);
    std::ifstream f(sidecar, std::ios::binary);
    if (!f) {
        return false;
    }
    auto get_u32 = [&](uint32_t & v) -> bool {
        unsigned char b[4];
        f.read((char *) b, 4);
        if (f.gcount() != 4) {
            return false;
        }
        v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
        return true;
    };
    auto get_u64 = [&](uint64_t & v) -> bool {
        uint32_t lo = 0, hi = 0;
        if (!get_u32(lo) || !get_u32(hi)) {
            return false;
        }
        v = (uint64_t) lo | ((uint64_t) hi << 32);
        return true;
    };
    uint32_t magic = 0, version = 0;
    if (!get_u32(magic) || !get_u32(version)) {
        return false;
    }
    if (magic != SLOT_META_MAGIC ||
        (version != SLOT_META_VERSION && version != SLOT_META_VERSION_MEDIA &&
         version != SLOT_META_VERSION_NODE && version != SLOT_META_VERSION_MEDIA_NODE &&
         version != SLOT_META_VERSION_SAFE_NODE && version != SLOT_META_VERSION_SAFE_MEDIA_NODE &&
         version != SLOT_META_VERSION_STATE_ABI && version != SLOT_META_VERSION_STATE_ABI_MEDIA &&
         version != SLOT_META_VERSION_STATE_ABI_SAFE_NODE && version != SLOT_META_VERSION_STATE_ABI_SAFE_MEDIA_NODE)) {
        return false;
    }
    model_fp fp;
    uint32_t tok_count = 0;
    uint64_t chain_hash = 0;
    if (!get_u64(fp.fp_model)         || !get_u32(fp.fp_n_vocab)       || !get_u32(fp.fp_n_ctx_train) ||
        !get_u32(fp.fp_n_embd)        || !get_u32(fp.fp_n_layer)       || !get_u32(fp.fp_rope_type)   ||
        !get_u32(fp.fp_cache_k)       || !get_u32(fp.fp_cache_v)       || !get_u32(fp.fp_n_ctx)       ||
        !get_u32(fp.fp_kv_full)       || !get_u32(fp.fp_block)         || !get_u64(fp.fp_rope_scale)  ||
        // rope_freq_base + YaRN — must be read in the same order slot_meta_write emits.
        !get_u64(fp.fp_rope_base)     || !get_u32(fp.fp_yarn_ext)      || !get_u32(fp.fp_yarn_attn)   ||
        !get_u32(fp.fp_yarn_beta_fast)|| !get_u32(fp.fp_yarn_beta_slow)|| !get_u32(fp.fp_yarn_orig_ctx)||
        // mmproj deployment-shape bit — read in the same order slot_meta_write emits.
        !get_u64(fp.fp_lora)          || !get_u32(fp.fp_mmproj_loaded) ||
        ((version >= SLOT_META_VERSION_STATE_ABI) && !get_u32(fp.fp_state_abi)) ||
        !get_u32(fp.fp_build)         || !get_u64(fp.fp_commit)        ||
        !get_u32(tok_count)           || !get_u64(chain_hash)) {
        return false;
    }
    (void) chain_hash;
    // sanity-bound the count so a corrupt header cannot make us allocate gigabytes.
    if (tok_count > (1u << 28)) {
        return false;
    }
    toks_out.resize(tok_count);
    const std::streamsize want = (std::streamsize) tok_count * (std::streamsize) sizeof(int32_t);
    f.read((char *) toks_out.data(), want);
    if (f.gcount() != want) {
        toks_out.clear();
        return false;
    }
    // v1/v3/v5/v7/v9 are text-only layouts. Reject NULL cells rather than letting a damaged or relabelled
    // media sidecar bypass its projector and media-identity checks.
    if (version == SLOT_META_VERSION || version == SLOT_META_VERSION_NODE ||
        version == SLOT_META_VERSION_SAFE_NODE || version == SLOT_META_VERSION_STATE_ABI ||
        version == SLOT_META_VERSION_STATE_ABI_SAFE_NODE) {
        for (const llama_token tok : toks_out) {
            if (tok == LLAMA_TOKEN_NULL) {
                toks_out.clear();
                return false;
            }
        }
    }
    std::vector<server_media_record> media;
    if (version == SLOT_META_VERSION_MEDIA || version == SLOT_META_VERSION_MEDIA_NODE ||
        version == SLOT_META_VERSION_SAFE_MEDIA_NODE || version == SLOT_META_VERSION_STATE_ABI_MEDIA ||
        version == SLOT_META_VERSION_STATE_ABI_SAFE_MEDIA_NODE) {
        uint32_t n_media = 0;
        if (!get_u64(fp.fp_mmproj) || !get_u32(n_media) || n_media == 0 || n_media > SLOT_META_MEDIA_MAX) {
            toks_out.clear();
            return false;
        }
        uint64_t next_free = 0;
        uint64_t n_covered = 0;
        media.reserve(n_media);
        for (uint32_t i = 0; i < n_media; ++i) {
            server_media_record record;
            uint32_t id_len = 0;
            if (!get_u32(record.start_idx) || !get_u32(record.n_tokens) || !get_u32(record.n_pos) ||
                !get_u32(record.nx) || !get_u32(record.ny) || !get_u32(record.is_audio) ||
                !get_u32(id_len) || id_len == 0 || id_len > SLOT_META_ID_MAX ||
                record.n_tokens == 0 || (uint64_t) record.start_idx < next_free ||
                (uint64_t) record.start_idx + record.n_tokens > tok_count) {
                toks_out.clear();
                return false;
            }
            record.id.resize(id_len);
            f.read(&record.id[0], (std::streamsize) id_len);
            if (f.gcount() != (std::streamsize) id_len) {
                toks_out.clear();
                return false;
            }
            for (uint32_t pos = record.start_idx; pos < record.start_idx + record.n_tokens; ++pos) {
                if (toks_out[pos] != LLAMA_TOKEN_NULL) {
                    toks_out.clear();
                    return false;
                }
            }
            next_free = (uint64_t) record.start_idx + record.n_tokens;
            n_covered += record.n_tokens;
            media.push_back(std::move(record));
        }
        uint64_t n_null = 0;
        for (const llama_token token : toks_out) {
            n_null += token == LLAMA_TOKEN_NULL;
        }
        if (n_covered != n_null) {
            toks_out.clear();
            return false;
        }
    }
    // defaults for a whole-snapshot (v1) meta: it is its own root covering [0, tok_count).
    uint64_t parent_id = 0;
    uint32_t range_lo  = 0;
    uint32_t range_hi  = tok_count;
    if (version == SLOT_META_VERSION_NODE || version == SLOT_META_VERSION_MEDIA_NODE ||
        version == SLOT_META_VERSION_SAFE_NODE || version == SLOT_META_VERSION_SAFE_MEDIA_NODE ||
        version == SLOT_META_VERSION_STATE_ABI_SAFE_NODE || version == SLOT_META_VERSION_STATE_ABI_SAFE_MEDIA_NODE) {
        if (!get_u64(parent_id) || !get_u32(range_lo) || !get_u32(range_hi)) {
            toks_out.clear();
            return false;
        }
    }
    if (f.peek() != std::char_traits<char>::eof()) {
        toks_out.clear();
        return false;
    }
    if (parent_out)   { *parent_out   = parent_id; }
    if (range_lo_out) { *range_lo_out = range_lo; }
    if (range_hi_out) { *range_hi_out = range_hi; }
    if (media_out)    { *media_out    = std::move(media); }
    if (version_out)  { *version_out  = version; }
    fp_out = fp;
    return true;
}

// Forward-declared above slot_save_enforce_limits: expose only the delta-node fields so eviction can
// resolve the tree without model_fp in scope. Leaves the outputs as a parentless root ([0,0) with no
// parent) for a v1 whole snapshot, a foreign file, or any read failure (invariant 4 — never crash).
static bool slot_node_meta_probe(const std::string & state_filepath,
                                 uint64_t & parent_id, uint32_t & range_lo, uint32_t & range_hi) {
    parent_id = 0;
    range_lo  = 0;
    range_hi  = 0;
    model_fp     fp;
    llama_tokens toks;
    return slot_meta_read(state_filepath, fp, toks, &parent_id, &range_lo, &range_hi);
}

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // idle-delay flush: cleared each time the slot is released (a fresh idle period begins), set
    // once its warm KV has been flushed to the auto disk cache, so the timed idle wake attempts the
    // flush at most once per idle period (auto_save_slot_if_useful's dedup covers any re-attempt).
    bool auto_idle_flushed = false;

    // A completed prompt with disk snapshots at its RAM-checkpoint boundaries does not need an
    // additional tail-only automatic snapshot when the slot later becomes idle or is reclaimed.
    bool auto_disk_checkpoint_published = false;

    // Cold-prefill shared-context base target. The prefill loop stops exactly at
    // this block-aligned position, saves the whole resident state, then disarms.
    int32_t ctx_save_pos = -1;

    // generation props
    int32_t n_ctx       = 0;  // context size per slot
    int32_t n_keep      = 0;
    int32_t n_decoded   = 0;
    int32_t i_batch     = -1;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    int64_t t_start_process_prompt = 0;
    int64_t t_start_generation     = 0;
    int32_t n_decoded_last = 0;
    double t_prompt_processing = 0.0;
    double t_token_generation  = 0.0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;
    bool just_restored  = false;

    std::vector<float> logits_last;
    int32_t logits_last_n_tokens = -1;
    std::vector<float> restored_logits;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    // A saved distribution belongs to precisely the KV state that produced it.
    // Replacing a sequence is not safe even when the new state has the same token count.
    void discard_private_logits() {
        just_restored = false;
        restored_logits.clear();
        logits_last.clear();
        logits_last_n_tokens = -1;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool replaced = false;
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx, &replaced);
        if (replaced || !res) { discard_private_logits(); }
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();
        discard_private_logits();

        shares_cells = false;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // stats
    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;
    int32_t n_draft_total       = 0;
    int32_t n_draft_accepted    = 0;
    int32_t n_draft_verif_steps = 0;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;

        n_prompt_tokens_cache = 0;
        ctx_save_pos = -1;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_draft_total       = 0;
        n_draft_accepted    = 0;
        n_draft_verif_steps = 0;
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        restored_logits.clear();
        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state             = SLOT_STATE_IDLE;
            auto_idle_flushed = false; // fresh idle period: eligible for a timed idle flush again

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        other.discard_private_logits();
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        other.discard_private_logits();
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        other.discard_private_logits();
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

void server_metrics::on_prompt_eval(const server_slot & slot) {
    n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
    n_prompt_tokens_processed       += slot.n_prompt_tokens_processed;
    t_prompt_processing             += slot.t_prompt_processing;
    t_prompt_processing_total       += slot.t_prompt_processing;

    n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
}

void server_metrics::on_prediction(const server_slot & slot) {
    n_tokens_predicted_total  += slot.n_decoded;
    n_tokens_predicted        += slot.n_decoded;
    t_tokens_generation       += slot.t_token_generation;
    t_tokens_generation_total += slot.t_token_generation;
}

void server_metrics::on_decoded(const std::vector<server_slot> & slots) {
    n_decode_total++;
    for (const auto & slot : slots) {
        if (slot.is_processing()) {
            n_busy_slots_total++;
        }
        n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
    }
}

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

static std::string debug_make_timestamp_utc() {
    const auto now = std::chrono::system_clock::now();
    const auto tt  = std::chrono::system_clock::to_time_t(now);
    const auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;

    std::tm tm_utc = {};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms.count() << 'Z';
    return oss.str();
}

static std::string debug_extract_request_id(const server_http_req & req, const std::string & fallback_request_id) {
    for (const auto & h : req.headers) {
        if (h.first == "x-request-id" || h.first == "X-Request-Id" || h.first == "X-Request-ID") {
            return h.second;
        }
    }
    return fallback_request_id;
}

static void debug_append_jsonl_record(const std::string & path, const char * flag_name, const json & rec) {
    static std::mutex log_mutex;

    std::lock_guard<std::mutex> lock(log_mutex);
    std::ofstream out(path, std::ios::app | std::ios::binary);
    if (!out.is_open()) {
        SRV_WRN("failed to open %s path for append: %s\n", flag_name, path.c_str());
        return;
    }
    out << rec.dump() << '\n';
}

// Debug helper: print final generated output to the server console when explicitly enabled.
// This is intended for prompt/output rendering diagnostics only.
static void debug_log_generated_output_console(const common_params & params, const server_slot & slot, const std::string & generated_output) {
    if (params.log_generated_output.empty() || generated_output.empty()) {
        return;
    }

    SLT_INF(slot, "generated_output debug BEGIN (%zu chars)\n", generated_output.size());
    SLT_INF(slot, "%s\n", generated_output.c_str());
    SLT_INF(slot, "%s", "generated_output debug END\n");
}

// Debug helper:
// appends one JSONL record with the final generated output from server chat/completion paths.
// Kept separate from built-in prompt logging so output tracing can be enabled independently.
static void debug_log_generated_output_jsonl(
        const common_params & params,
        const server_slot & slot,
        const std::string & generated_output) {
    if (params.log_generated_output.empty() || generated_output.empty() || !slot.task) {
        return;
    }

    json rec = {
        {"timestamp",          debug_make_timestamp_utc()},
        {"output_char_length", (int64_t) generated_output.size()},
        {"generated_output",   generated_output},
    };

    if (!slot.task->debug_endpoint.empty()) {
        rec["endpoint"] = slot.task->debug_endpoint;
    }
    if (!slot.task->debug_request_id.empty()) {
        rec["request_id"] = slot.task->debug_request_id;
    }
    if (slot.id >= 0) {
        rec["slot_id"] = slot.id;
    }
    rec["output_token_count"] = slot.stats.n_gen;

    debug_append_jsonl_record(params.log_generated_output, "--log-generated-output", rec);
}

static std::string server_checkpoint_roles(
        const server_slot & slot,
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints,
        const std::list<std::shared_ptr<const common_prompt_checkpoint>>::const_iterator it) {
    std::vector<std::string> roles;

    if (it == checkpoints.begin()) {
        roles.emplace_back("oldest");
    }

    const auto it_last = std::prev(checkpoints.end());
    if (it == it_last) {
        roles.emplace_back("newest");
    } else if (checkpoints.size() >= 2 && it == std::prev(it_last)) {
        roles.emplace_back("tail");
    }

    if (roles.empty()) {
        roles.emplace_back("middle");
    }

    std::ostringstream oss;
    for (size_t i = 0; i < roles.size(); ++i) {
        if (i > 0) {
            oss << '+';
        }
        oss << roles[i];
    }

    return oss.str();
}

static std::list<std::shared_ptr<const common_prompt_checkpoint>>::iterator server_select_checkpoint_to_evict(
        server_slot & slot,
        std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints) {
    GGML_ASSERT(!checkpoints.empty());

    const int64_t prompt_total_nt = slot.task ? slot.task->n_tokens() : slot.prompt.n_tokens();
    const auto it_last = std::prev(checkpoints.end());
    const auto it_tail = checkpoints.size() >= 2 ? std::prev(it_last) : checkpoints.end();

    uint64_t best_score = std::numeric_limits<uint64_t>::max();
    auto best_it = checkpoints.begin();

    for (auto it = checkpoints.begin(); it != checkpoints.end(); ++it) {
        const auto it_prev = it == checkpoints.begin() ? checkpoints.end() : std::prev(it);
        const auto it_next = std::next(it);

        const int64_t prev_nt = it_prev == checkpoints.end() ? 0 : (*it_prev)->n_tokens;
        const int64_t next_nt = it_next == checkpoints.end() ? prompt_total_nt : (*it_next)->n_tokens;
        const int64_t left_gap        = std::max<int64_t>(0, (*it)->n_tokens - prev_nt);
        const int64_t right_gap       = std::max<int64_t>(0, next_nt - (*it)->n_tokens);
        const int64_t span_if_removed = std::max<int64_t>(0, next_nt - prev_nt);

        // Keep long-range anchors plus a short tail, then thin the dense middle
        // first when the checkpoint count cap is reached.
        uint64_t keep_score = 0;
        if (it == checkpoints.begin()) {
            keep_score += 1000000000000ULL;
        }
        if (it == it_last) {
            keep_score += 900000000000ULL;
        }
        if (it_tail != checkpoints.end() && it == it_tail) {
            keep_score += 400000000000ULL;
        }
        keep_score += (uint64_t) std::min<int64_t>(left_gap, right_gap) * 1024ULL;
        keep_score += (uint64_t) std::min<int64_t>(span_if_removed, 1 << 20);

        if (keep_score < best_score) {
            best_score = keep_score;
            best_it = it;
        }
    }

    return best_it;
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // Header + file-identity fingerprint of the loaded projector; zero without --mmproj.
    uint64_t fp_mmproj = 0;
    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        auto_writer_stop_and_join();
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    struct scoped_llama_log_filter {
        ggml_log_callback original_callback = nullptr;
        void * original_user_data = nullptr;

        static void filtered_callback(ggml_log_level level, const char * text, void * user_data) {
            auto * self = static_cast<scoped_llama_log_filter *>(user_data);
            if (level >= GGML_LOG_LEVEL_ERROR && self->original_callback != nullptr) {
                self->original_callback(level, text, self->original_user_data);
            }
        }

        scoped_llama_log_filter() {
            llama_log_get(&original_callback, &original_user_data);
            llama_log_set(filtered_callback, this);
        }

        ~scoped_llama_log_filter() {
            llama_log_set(original_callback, original_user_data);
        }
    };

    common_params params_base;

#if defined(_WIN32)
    std::chrono::steady_clock::time_point last_embedding_memory_log{};
#endif

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;
    std::unordered_map<std::string, int> cache_key_slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;
    float  slot_cache_key_similarity = 0.0f;
    size_t slot_cache_key_min_prefix = 0;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    // --- auto disk prompt/KV cache (opt-in: --slot-save-auto) ---
    // Default-constructed: empty and untouched when the feature is OFF (invariant 1).
    // `cur_fp` is the live model fingerprint, computed once at load (only when enabled).
    auto_cache_index auto_idx;
    model_fp         cur_fp;

    // The worker owns at most one captured host-state blob. A second checkpoint
    // while it is writing is intentionally skipped rather than queuing another
    // multi-hundred-MiB copy or delaying prompt processing.
    struct auto_snapshot_job {
        int slot_id = -1;
        std::string fname;
        model_fp fp;
        llama_tokens toks;
        std::vector<server_media_record> media;
        std::vector<uint64_t> block_hashes;
        uint64_t prefix_hash = 0;
        std::vector<uint8_t> state_data;
        std::vector<float> logits;
        int n_vocab = 0;
        bool have_parent = false;
        uint64_t parent_id = 0;
        uint32_t parent_hi = 0;
    };

    std::mutex auto_writer_mtx;
    std::condition_variable auto_writer_cv;
    std::optional<auto_snapshot_job> auto_writer_job;
    std::thread auto_writer_thread;
    bool auto_writer_busy = false;
    bool auto_writer_stop = false;

    // The ONE gate for the entire auto disk cache. When false, NO hook below does
    // any work (no scan, no hash, no alloc). This is invariant 1 — the first
    // statement of every auto_* hook is `if (!auto_cache_enabled()) return;`.
    bool auto_cache_enabled() const {
        return params_base.slot_save_auto && !params_base.slot_save_path.empty();
    }

    bool auto_publish_snapshot(auto_snapshot_job && job) {
        static std::atomic<uint64_t> s_tmp_nonce{0};
        const uint64_t nonce = s_tmp_nonce.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp = job.fname + "." + std::to_string((long) getpid()) + "." +
                                std::to_string(nonce) + ".tmp";

        const size_t nwrite = llama_state_seq_save_file_data(
            tmp.c_str(), job.state_data.data(), job.state_data.size(), job.toks.data(), job.toks.size());
        if (nwrite == 0) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            SRV_WRN("auto-save: background snapshot write failed for slot %d\n", job.slot_id);
            return false;
        }
        if (!job.logits.empty()) {
            slot_logits_write(tmp, job.logits, job.n_vocab, (uint32_t) job.toks.size());
        }
        const bool meta_ok = job.have_parent
            ? slot_meta_write(tmp, job.fp, job.toks, job.block_hashes.back(), /*is_node=*/true,
                              job.parent_id, job.parent_hi, (uint32_t) job.toks.size(), job.media)
            : slot_meta_write(tmp, job.fp, job.toks, job.block_hashes.back(), false, 0, 0, 0, job.media);
        if (!meta_ok) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            std::filesystem::remove(slot_logits_sidecar_path(tmp), ec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), ec);
            return false;
        }

        std::error_code ec;
        std::filesystem::rename(tmp, job.fname, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            std::filesystem::remove(slot_logits_sidecar_path(tmp), ec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), ec);
            return false;
        }
        std::filesystem::rename(slot_logits_sidecar_path(tmp), slot_logits_sidecar_path(job.fname), ec);
        ec.clear();
        std::filesystem::rename(slot_meta_sidecar_path(tmp), slot_meta_sidecar_path(job.fname), ec);
        if (ec) {
            std::error_code rec;
            std::filesystem::remove(job.fname, rec);
            std::filesystem::remove(slot_logits_sidecar_path(job.fname), rec);
            std::filesystem::remove(slot_logits_sidecar_path(tmp), rec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), rec);
            return false;
        }

        SRV_INF("auto-save: background snapshot saved (%s, tokens=%zu, range=[%u,%zu)) to %s\n",
                job.have_parent ? (job.media.empty() ? "delta" : "media-delta") :
                                  (job.media.empty() ? "whole" : "media-whole"),
                job.toks.size(), job.have_parent ? job.parent_hi : 0, job.toks.size(), job.fname.c_str());

        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            auto_cache_entry e{ job.fname, (uint32_t) job.toks.size(), job.fp };
            for (uint64_t bh : job.block_hashes) {
                auto_index_insert_locked(bh, e);
            }
            auto_index_insert_prefix_locked(job.prefix_hash, e);
            auto_idx.indexed_files.insert(job.fname);
        }
        bool oversized = false;
        if (auto_cache_enabled() &&
            (params_base.slot_save_max_count > 0 || params_base.slot_save_max_bytes > 0)) {
            slot_save_enforce_limits(params_base.slot_save_path,
                                     params_base.slot_save_max_count,
                                     params_base.slot_save_max_bytes,
                                     job.fname, oversized);
        }
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            auto_index_drop_missing_locked();
            std::error_code mec;
            const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, mec);
            if (!mec) {
                auto_idx.dir_mtime = dmt;
            }
        }
        return !oversized;
    }

    void auto_writer_start() {
        if (auto_writer_thread.joinable()) {
            return;
        }
        auto_writer_thread = std::thread([this] {
            while (true) {
                auto_snapshot_job job;
                {
                    std::unique_lock<std::mutex> lk(auto_writer_mtx);
                    auto_writer_cv.wait(lk, [this] { return auto_writer_stop || auto_writer_job.has_value(); });
                    if (!auto_writer_job.has_value()) {
                        return;
                    }
                    job = std::move(*auto_writer_job);
                    auto_writer_job.reset();
                }
                auto_publish_snapshot(std::move(job));
                {
                    std::lock_guard<std::mutex> lk(auto_writer_mtx);
                    auto_writer_busy = false;
                }
                auto_writer_cv.notify_all();
            }
        });
    }

    bool auto_enqueue_snapshot(auto_snapshot_job && job) {
        std::lock_guard<std::mutex> lk(auto_writer_mtx);
        if (auto_writer_busy) {
            return false;
        }
        auto_writer_start();
        auto_writer_busy = true;
        auto_writer_job.emplace(std::move(job));
        auto_writer_cv.notify_one();
        return true;
    }

    void auto_writer_stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(auto_writer_mtx);
            auto_writer_stop = true;
        }
        auto_writer_cv.notify_all();
        if (auto_writer_thread.joinable()) {
            auto_writer_thread.join();
        }
    }

    // keeps the prompts for the next start, the idle slots included
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
#if defined(_WIN32)
        if (ggml_moe_cache.set_memory_report_callback) {
            ggml_moe_cache.set_memory_report_callback(nullptr);
        }
        server_cuda_host_compute.store(0, std::memory_order_release);
#endif
        flush_prompt_cache();

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
        fp_mmproj = 0;
    }

    // ----- auto disk cache: fingerprint, index, restore, save (all gated by auto_cache_enabled()) -----

    // Hash the active LoRA set's file identities and scales; 0 when no adapter is active.
    static uint64_t auto_lora_hash(const std::vector<common_adapter_lora_info> & lora) {
        uint64_t h = 0xcbf29ce484222325ULL;
        bool any = false;
        for (const auto & a : lora) {
            if (a.scale == 0.0f) {
                continue; // disabled adapter does not affect inference identity
            }
            any = true;
            h = auto_hash_mix64(h, auto_file_identity_hash(a.path));
            uint32_t sc; std::memcpy(&sc, &a.scale, sizeof(sc));
            h = auto_hash_mix(h, (int32_t) sc);
        }
        return any ? h : 0;
    }

    // Control vectors alter the activations that produce every following layer's
    // K/V rows. Keep their ordered file identities and the effective layer range
    // in the model identity used for persistent snapshots.
    static uint64_t auto_control_vector_hash(
            const std::vector<common_control_vector_load_info> & control_vectors,
            int32_t layer_start,
            int32_t layer_end,
            int32_t n_layer) {
        if (control_vectors.empty()) {
            return 0;
        }

        uint64_t h = 0xcbf29ce484222325ULL;
        for (const auto & control_vector : control_vectors) {
            h = auto_hash_mix64(h, auto_file_identity_hash(control_vector.fname));
            uint32_t strength;
            std::memcpy(&strength, &control_vector.strength, sizeof(strength));
            h = auto_hash_mix64(h, strength);
        }

        // Match common_init_from_params(), which resolves omitted/non-positive
        // bounds immediately before calling llama_set_adapter_cvec().
        const int32_t effective_start = layer_start <= 0 ? 1 : layer_start;
        const int32_t effective_end   = layer_end   <= 0 ? n_layer : layer_end;
        h = auto_hash_mix64(h, (uint32_t) effective_start);
        h = auto_hash_mix64(h, (uint32_t) effective_end);
        return h;
    }

    // The model loader retains the first override for each key. Hash that exact
    // effective map in key order rather than the CLI order (and skip the empty
    // sentinel appended by common_params_parse()).
    static uint64_t auto_kv_overrides_hash(const std::vector<llama_model_kv_override> & overrides) {
        std::map<std::string, const llama_model_kv_override *> effective;
        for (const auto & override : overrides) {
            if (override.key[0] != '\0') {
                effective.emplace(override.key, &override);
            }
        }
        if (effective.empty()) {
            return 0;
        }

        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix_string = [&h](const char * value, size_t size) {
            h = auto_hash_mix64(h, size);
            for (size_t i = 0; i < size; ++i) {
                h = auto_hash_mix64(h, (unsigned char) value[i]);
            }
        };

        for (const auto & item : effective) {
            const auto & override = *item.second;
            mix_string(item.first.data(), item.first.size());
            h = auto_hash_mix64(h, (uint32_t) override.tag);
            switch (override.tag) {
                case LLAMA_KV_OVERRIDE_TYPE_INT:
                    h = auto_hash_mix64(h, (uint64_t) override.val_i64);
                    break;
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                    uint64_t value;
                    std::memcpy(&value, &override.val_f64, sizeof(value));
                    h = auto_hash_mix64(h, value);
                } break;
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:
                    h = auto_hash_mix64(h, override.val_bool ? 1u : 0u);
                    break;
                case LLAMA_KV_OVERRIDE_TYPE_STR: {
                    size_t length = 0;
                    while (length < sizeof(override.val_str) && override.val_str[length] != '\0') {
                        ++length;
                    }
                    mix_string(override.val_str, length);
                } break;
                default:
                    h = auto_hash_mix64(h, UINT64_MAX);
                    break;
            }
        }
        return h;
    }

    // Compute the live model fingerprint once at load (invariant 3). Pure-CPU; only called from
    // an auto_cache_enabled() branch so it costs nothing when OFF.
    // See README "Automatic disk prompt cache" for which flags invalidate the cache.
    model_fp auto_compute_fingerprint() const {
        model_fp fp;
        // Model identity string (arch + params + quant), hardened with model-file identity,
        // size/n_params/n_embd/n_layer, projector, and KV-affecting runtime transforms.
        char desc[256] = {0};
        llama_model_desc(model_tgt, desc, sizeof(desc));
        uint64_t h = 0xcbf29ce484222325ULL;
        for (const char * p = desc; *p; ++p) {
            h ^= (uint64_t) (unsigned char) *p; h *= 0x100000001b3ULL;
        }
        const uint64_t sz = llama_model_size(model_tgt);
        const uint64_t np = llama_model_n_params(model_tgt);
        h = auto_hash_mix(h, (int32_t) (sz & 0xFFFFFFFFu)); h = auto_hash_mix(h, (int32_t) (sz >> 32));
        h = auto_hash_mix(h, (int32_t) (np & 0xFFFFFFFFu)); h = auto_hash_mix(h, (int32_t) (np >> 32));
        h = auto_hash_mix64(h, auto_file_identity_hash(params_base.model.path));
        h = auto_hash_mix64(h, fp_mmproj);
        h = auto_hash_mix64(h, auto_control_vector_hash(
                params_base.control_vectors,
                params_base.control_vector_layer_start,
                params_base.control_vector_layer_end,
                llama_model_n_layer(model_tgt)));
        h = auto_hash_mix64(h, auto_kv_overrides_hash(params_base.kv_overrides));
        fp.fp_state_abi = AUTO_SNAPSHOT_STATE_ABI;
        h = auto_hash_mix64(h, fp.fp_state_abi);
        // Executable identity: state computed by other code is unsound even when
        // the layout matches, so it joins both the fingerprint and the store name.
        fp.fp_build = (uint32_t) llama_build_number();
        h = auto_hash_mix64(h, fp.fp_build);
        uint64_t hc = 0xcbf29ce484222325ULL;
        for (const char * p = llama_commit(); p && *p; ++p) {
            hc ^= (uint64_t) (unsigned char) *p; hc *= 0x100000001b3ULL;
        }
        fp.fp_commit = hc;
        h = auto_hash_mix64(h, fp.fp_commit);

        fp.fp_model       = h;
        fp.fp_n_vocab     = (uint32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
        fp.fp_n_ctx_train = (uint32_t) llama_model_n_ctx_train(model_tgt);
        fp.fp_n_embd      = (uint32_t) llama_model_n_embd(model_tgt);
        fp.fp_n_layer     = (uint32_t) llama_model_n_layer(model_tgt);
        fp.fp_rope_type   = (uint32_t) llama_model_rope_type(model_tgt);
        // K/V cache type has no live-ctx getter — capture from the server's own params (the value
        // used to construct ctx_tgt). Blob-layout-critical: a Q4_0-KV blob into an F16 ctx corrupts.
        fp.fp_cache_k     = (uint32_t) params_base.cache_type_k;
        fp.fp_cache_v     = (uint32_t) params_base.cache_type_v;
        fp.fp_n_ctx       = (uint32_t) llama_n_ctx_seq(ctx_tgt);
        fp.fp_kv_full     = (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) ? 1u : 0u;
        fp.fp_block       = (uint32_t) params_base.slot_save_block;
        // Positions are baked into the saved state. Read the context's resolved
        // configuration rather than reimplementing its model-default, NONE, and
        // YaRN resolution here.
        llama_context_rope_params rope = {};
        llama_context_get_rope_params(ctx_tgt, &rope);
        h = auto_hash_mix64(h, (uint32_t) rope.rope_scaling_type);
        auto bitcast_f = [](float v) -> uint32_t { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; };
        const uint32_t rsb = bitcast_f(rope.rope_freq_scale);
        fp.fp_rope_scale  = (uint64_t) rsb;
        fp.fp_rope_base      = (uint64_t) bitcast_f(rope.rope_freq_base);
        fp.fp_yarn_ext       = bitcast_f(rope.yarn_ext_factor);
        fp.fp_yarn_attn      = bitcast_f(rope.yarn_attn_factor);
        fp.fp_yarn_beta_fast = bitcast_f(rope.yarn_beta_fast);
        fp.fp_yarn_beta_slow = bitcast_f(rope.yarn_beta_slow);
        fp.fp_yarn_orig_ctx  = rope.yarn_orig_ctx;
        // LoRA: fingerprint the global adapter set so a snapshot under adapter A never restores
        // under B. (Per-request adapter overrides additionally gate at the restore hook.)
        fp.fp_lora        = auto_lora_hash(params_base.lora_adapters);
        // deployment-shape bit (invariant 3): text-only server vs --mmproj server get
        // disjoint stores (mmproj-aware rope/projector wiring can change the text KV layout).
        fp.fp_mmproj_loaded = (mctx != nullptr) ? 1u : 0u;
        fp.fp_mmproj        = fp_mmproj;
        return fp;
    }

    // Auto-snapshot filename: model-fp prefix lets the startup scan reject foreign-model files by
    // name before opening anything; chain-hash + token-count make it deterministic across processes
    // (a same-prefix save from another process yields the same name -> atomic-rename-idempotent).
    // Whole and range snapshots have separate names. Besides making their role explicit, this keeps
    // new, safe range states away from the pre-v5 delta files that saved a full DSV4 raw KV.
    std::string auto_state_filename(uint64_t chain_hash, size_t n_tokens) const {
        char buf[112]; // "auto-" + 16 hex fp + "-" + 16 hex hash + "-" + count + "-whole.bin" < 112
        snprintf(buf, sizeof(buf), "auto-%016" PRIx64 "-%016" PRIx64 "-%zu-whole.bin",
                 cur_fp.fp_model, chain_hash, n_tokens);
        return params_base.slot_save_path + std::string(buf);
    }

    std::string auto_delta_state_filename(uint64_t chain_hash, size_t n_tokens) const {
        char buf[116]; // same as whole, with the distinct "-delta-v2.bin" suffix
        snprintf(buf, sizeof(buf), "auto-%016" PRIx64 "-%016" PRIx64 "-%zu-delta-v2.bin",
                 cur_fp.fp_model, chain_hash, n_tokens);
        return params_base.slot_save_path + std::string(buf);
    }

    std::string auto_parent_state_filename(uint64_t chain_hash, size_t n_tokens) const {
        const std::string delta = auto_delta_state_filename(chain_hash, n_tokens);
        std::error_code ec;
        if (std::filesystem::exists(delta, ec) && !ec) {
            return delta;
        }
        return auto_state_filename(chain_hash, n_tokens);
    }

    bool auto_can_restore_delta(uint32_t version) const {
        return llama_state_seq_can_restore_range(ctx_tgt) &&
               (version == SLOT_META_VERSION_STATE_ABI_SAFE_NODE ||
                version == SLOT_META_VERSION_STATE_ABI_SAFE_MEDIA_NODE);
    }

    // Insert a snapshot at a boundary it reaches. Multiple snapshots are RETAINED per boundary
    // (longest first, deduped by length) so a longer superset does NOT shadow a shorter exact-length
    // snapshot — the shorter one is the only candidate a FULL model can restore when the request ends
    // before the longer one (see auto_index_lookup). The list is capped; the shortest is dropped first
    // (deep-context snapshots cost the most to lose and reconstruct).
    void auto_index_insert_locked(uint64_t boundary, const auto_cache_entry & e) {
        auto & v = auto_idx.by_boundary[boundary];
        for (auto & c : v) {
            if (c.n_tokens == e.n_tokens) {
                c.state_path = e.state_path; // same length/prefix: keep the newest file for this length
                c.fp         = e.fp;
                c.pinned     = e.pinned;
                return;
            }
        }
        // keep the vector sorted by descending n_tokens
        auto pos = std::lower_bound(v.begin(), v.end(), e,
            [](const auto_cache_entry & a, const auto_cache_entry & b) { return a.n_tokens > b.n_tokens; });
        v.insert(pos, e);
        if (v.size() > AUTO_MAX_CANDIDATES_PER_BOUNDARY) {
            // Over the cap: drop the SHORTEST UNPINNED entry — NEVER a pinned one. A pinned base is the
            // shortest entry in a boundary bucket shared with many longer divergent siblings, yet it is
            // the ONLY real strict-prefix parent the incremental save parent-find can use; dropping it
            // would force every later sibling to fall back to a whole (v1) snapshot. The .pin marker is
            // re-stat'd here for authority (a pin touched after the entry was first indexed — the normal
            // deploy order — is honoured, and the cached flag refreshed). Scan shortest-first (the vector
            // is sorted descending); if EVERY entry is pinned (pathological) the bucket is left one over
            // the cap rather than evict a pinned base.
            for (auto rit = v.rbegin(); rit != v.rend(); ++rit) {
                std::error_code pec;
                rit->pinned = std::filesystem::exists(rit->state_path + ".pin", pec) && !pec;
                if (!rit->pinned) {
                    v.erase(std::next(rit).base());
                    break;
                }
            }
        }
    }

    // Keep one newest snapshot per exact (hash, length) pair. The full prefix hash filters divergent
    // tails before restore; the token count remains part of the key because a hash alone is not an
    // identity proof. The caller byte-verifies the selected entry before loading its state.
    void auto_index_insert_prefix_locked(uint64_t prefix_hash, const auto_cache_entry & e) {
        auto & v = auto_idx.by_prefix[prefix_hash];
        for (auto & c : v) {
            if (c.n_tokens == e.n_tokens) {
                c.state_path = e.state_path;
                c.fp         = e.fp;
                c.pinned     = e.pinned;
                return;
            }
        }
        const auto pos = std::lower_bound(v.begin(), v.end(), e,
            [](const auto_cache_entry & a, const auto_cache_entry & b) { return a.n_tokens > b.n_tokens; });
        v.insert(pos, e);
        if (v.size() > AUTO_MAX_CANDIDATES_PER_BOUNDARY) {
            v.pop_back();
        }
    }

    // Scan the slot-save dir and (re)build index entries from .meta sidecars: header-only reads
    // (never the multi-GB state). Each bad/foreign file is skipped individually (invariant 4);
    // foreign-model files are left on disk (a sibling model may own them). Idempotent: re-running it
    // only ever keep-longer-inserts the same/new entries (auto_index_insert_locked), so it is safe to
    // call repeatedly for the cross-process refresh. Records the dir mtime so a refresh can cheaply
    // tell whether anything changed. CALLER MUST HOLD auto_idx.mtx.
    void auto_index_scan_locked() {
        std::error_code mec;
        const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, mec);
        if (!mec) {
            auto_idx.dir_mtime = dmt; // snapshot the dir mtime we are scanning at
        }
        std::error_code ec;
        for (std::filesystem::directory_iterator it(params_base.slot_save_path, ec), end;
             !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) {
                continue;
            }
            const std::string p = it->path().string();
            // only our own state files: basename "auto-*.bin" (sidecars and temps skipped). Requiring
            // the "auto-" basename prefix rejects foreign/manual .bin files BY NAME before we open any
            // sidecar — the stated scan optimization.
            const std::string base = it->path().filename().string();
            if (base.rfind("auto-", 0) != 0) {
                continue; // not one of ours
            }
            if (p.size() < 4 || p.compare(p.size() - 4, 4, ".bin") != 0) {
                continue;
            }
            // already indexed by a prior scan? cheap skip so a refresh only opens NEW files.
            if (auto_idx.indexed_files.count(p)) {
                continue;
            }
            model_fp fp;
            llama_tokens toks;
            std::vector<server_media_record> media;
            uint64_t parent_id = 0;
            uint32_t range_lo = 0;
            uint32_t meta_version = 0;
            if (!slot_meta_read(p, fp, toks, &parent_id, &range_lo, nullptr, &media, &meta_version)) {
                SRV_DBG("auto-cache scan: skip %s: invalid-meta\n", base.c_str());
                continue; // no/short/corrupt meta -> not indexable (invariant 4)
            }
            if (!(fp == cur_fp)) {
                SRV_DBG("auto-cache scan: skip %s: fingerprint-mismatch\n", base.c_str());
                continue; // foreign model / requant / different ctx geometry (invariant 3)
            }
            if ((parent_id != 0 || range_lo != 0) && !auto_can_restore_delta(meta_version)) {
                SRV_DBG("auto-cache scan: skip %s: unsafe-delta\n", base.c_str());
                continue; // never reserve a candidate slot for a delta we cannot compose
            }
            uint64_t prefix_hash = 0;
            const auto bhs = auto_block_hashes(toks, media, params_base.slot_save_block,
                                               cur_fp.fp_model, cur_fp.fp_mmproj, &prefix_hash);
            if (bhs.empty() || prefix_hash == 0) {
                continue;
            }
            std::error_code pec;
            const bool pinned = std::filesystem::exists(p + ".pin", pec) && !pec;
            auto_cache_entry e{ p, (uint32_t) toks.size(), fp, pinned };
            for (uint64_t bh : bhs) {
                auto_index_insert_locked(bh, e);
            }
            auto_index_insert_prefix_locked(prefix_hash, e);
            auto_idx.indexed_files.insert(p);
        }
    }

    // One-time startup scan: builds the initial index. Invariant 1: only ever called from an
    // auto_cache_enabled() branch.
    void auto_index_scan() {
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        if (auto_idx.scanned) {
            return;
        }
        auto_idx.scanned = true;
        auto_idx.last_refresh = std::chrono::steady_clock::now();
        auto_index_scan_locked();
    }

    // Cross-process refresh: make snapshots that OTHER processes created visible here WITHOUT a
    // restart. Cheap by design: throttled to at most once per AUTO_REFRESH_MIN_MS, and even then it
    // only does one stat of the dir mtime — a full re-scan happens ONLY when the dir actually changed
    // (a peer create/rename/delete bumps the dir mtime) or when `force` is set (a lookup miss, where
    // we are about to pay a cold prefill anyway so the scan is free in comparison). On a change we
    // also drop entries whose files a peer evicted. CALLER MUST HOLD auto_idx.mtx.
    void auto_index_refresh_locked(bool force) {
        const auto now = std::chrono::steady_clock::now();
        if (!force &&
            now - auto_idx.last_refresh < std::chrono::milliseconds(AUTO_REFRESH_MIN_MS)) {
            return; // throttled: avoid a stat storm during a burst of lookups
        }
        auto_idx.last_refresh = now;
        std::error_code ec;
        const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, ec);
        if (!ec && dmt == auto_idx.dir_mtime && !force) {
            return; // nothing changed on disk since the last scan
        }
        // a peer changed the dir (or forced): re-scan for NEW files, then reconcile deletions.
        auto_index_scan_locked();
        auto_index_drop_missing_locked();
    }

    // Longest-prefix lookup over the request tokens. FULL/recurrent/hybrid/SWA models use exact
    // full-prefix hashes, so divergent snapshots sharing only a block boundary never reach the
    // expensive .meta byte-compare. PART models retain the block-boundary lookup because they can
    // validly restore a longer snapshot and rewind inside it.
    std::vector<auto_cache_entry> auto_index_lookup(const llama_tokens & req,
                                                    const std::vector<server_media_record> & media = {},
                                                    size_t max_attempts = AUTO_MAX_RESTORE_ATTEMPTS) {
        std::vector<auto_cache_entry> out;
        if (!auto_cache_enabled()) {
            return out; // off by default
        }
        const bool full = (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
        if (full) {
            const auto prefix_hashes = auto_prefix_hashes(req, media, cur_fp.fp_model, cur_fp.fp_mmproj);
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            auto_index_refresh_locked(/*force=*/false);
            size_t n_fp_skip = 0;
            for (int attempt = 0; attempt < 2; ++attempt) {
                out.clear();
                for (auto it_hash = prefix_hashes.rbegin(); it_hash != prefix_hashes.rend(); ++it_hash) {
                    const auto it = auto_idx.by_prefix.find(it_hash->hash);
                    if (it == auto_idx.by_prefix.end()) {
                        continue;
                    }
                    for (const auto & c : it->second) {
                        if (c.n_tokens != it_hash->n_tokens) {
                            continue;
                        }
                        if (!(c.fp == cur_fp)) {
                            ++n_fp_skip;
                            continue;
                        }
                        out.push_back(c);
                        if (out.size() >= max_attempts) {
                            return out;
                        }
                    }
                }
                if (!out.empty()) {
                    return out;
                }
                if (attempt == 0) {
                    auto_index_refresh_locked(/*force=*/true);
                }
            }
            if (out.empty() && n_fp_skip > 0) {
                SRV_INF("auto-cache: index lookup skipped %zu snapshots on fingerprint mismatch\n", n_fp_skip);
            }
            return out;
        }

        const auto bhs = auto_block_hashes(req, media, params_base.slot_save_block,
                                           cur_fp.fp_model, cur_fp.fp_mmproj);
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        // Cross-process visibility: cheaply pick up snapshots a peer process created since our last
        // scan (throttled dir-mtime check). Then search; on a MISS, force a re-scan and search again
        // — the force is justified because a miss means we are about to cold-prefill, so the scan
        // cost is negligible against it, and a peer's snapshot written <1s ago (within the throttle
        // window) is still found on this first request rather than only the next one.
        auto_index_refresh_locked(/*force=*/false);
        size_t n_fp_skip = 0;
        for (int attempt = 0; attempt < 2; ++attempt) {
            out.clear();
            std::unordered_set<std::string> seen;
            for (size_t k = bhs.size(); k-- > 0; ) { // longest boundary first
                auto it = auto_idx.by_boundary.find(bhs[k]);
                if (it == auto_idx.by_boundary.end()) {
                    continue;
                }
                for (const auto_cache_entry & c : it->second) { // longest first within the boundary
                    if (!(c.fp == cur_fp)) {
                        ++n_fp_skip;
                        continue; // invariant 3
                    }
                    if (full && c.n_tokens > req.size()) {
                        continue; // a FULL snapshot longer than the request is never a whole prefix
                    }
                    if (!seen.insert(c.state_path).second) {
                        continue; // the same snapshot reaches several boundaries
                    }
                    out.push_back(c);
                    if (out.size() >= max_attempts) {
                        return out;
                    }
                }
            }
            if (!out.empty()) {
                return out;
            }
            if (attempt == 0) {
                auto_index_refresh_locked(/*force=*/true); // miss -> rescan once before giving up
            }
        }
        if (out.empty() && n_fp_skip > 0) {
            SRV_INF("auto-cache: index lookup skipped %zu snapshots on fingerprint mismatch\n", n_fp_skip);
        }
        return out;
    }

    void auto_index_drop_missing_from_locked(
            std::unordered_map<uint64_t, std::vector<auto_cache_entry>> & index,
            std::unordered_set<std::string> & gone) {
        for (auto it = index.begin(); it != index.end(); ) {
            auto & vec = it->second;
            for (auto vit = vec.begin(); vit != vec.end(); ) {
                std::error_code ec;
                if (!std::filesystem::exists(vit->state_path, ec) || ec) {
                    gone.insert(vit->state_path);
                    vit = vec.erase(vit);
                } else {
                    ++vit;
                }
            }
            if (vec.empty()) {
                it = index.erase(it);
            } else {
                ++it;
            }
        }
    }

    // After an LRU eviction (which deletes files silently — ours OR a peer process's), drop index
    // boundaries pointing at files that no longer exist, and forget them in indexed_files so a future
    // re-create can be re-indexed. Cheap stat per unique path; keeps index <-> disk consistent (invariant 4).
    // A lookup that races an eviction and finds a now-deleted file simply fails the load -> prefill.
    // CALLER MUST HOLD auto_idx.mtx.
    void auto_index_drop_missing_locked() {
        std::unordered_set<std::string> gone;
        auto_index_drop_missing_from_locked(auto_idx.by_boundary, gone);
        auto_index_drop_missing_from_locked(auto_idx.by_prefix, gone);
        for (const auto & p : gone) {
            auto_idx.indexed_files.erase(p);
        }
    }

    void auto_index_drop_missing() {
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        auto_index_drop_missing_locked();
    }

    // Restore a disk snapshot INTO `slot`, mirroring the SLOT_RESTORE handler body. Returns true on
    // success (slot.prompt.tokens / n_past-equivalent + just_restored + restored_logits are set as
    // for a manual restore). On ANY failure (load <=0, capacity exceeded) the slot seq is left
    // cleared and false is returned so the caller falls through to a normal prefill (invariant 4).
    bool do_slot_restore(server_slot & slot, const std::vector<std::string> & node_paths,
                         size_t * out_token_count = nullptr, size_t * out_nread = nullptr,
                         const server_tokens * restored_media_tokens = nullptr) {
        try {
            if (read_slot_snapshot(slot, node_paths, out_token_count, out_nread, restored_media_tokens)) {
                return true;
            }
        } catch (const std::exception & err) {
            SLT_WRN(slot, "rejected slot snapshot: %s\n", err.what());
        }

        // Reading may already have changed the sequence before token metadata failed.
        // Never keep a partially loaded target or a distribution for its former contents.
        slot.prompt_clear();
        if (out_token_count) { *out_token_count = 0; }
        if (out_nread)       { *out_nread = 0; }
        return false;
    }

    bool read_slot_snapshot(server_slot & slot, const std::vector<std::string> & node_paths,
                         size_t * out_token_count, size_t * out_nread,
                         const server_tokens * restored_media_tokens) {
        slot.discard_private_logits();
        if (node_paths.empty()) {
            slot.prompt_clear();
            if (out_nread)       { *out_nread = 0; }
            if (out_token_count) { *out_token_count = 0; }
            return false;
        }
        size_t token_count = 0;
        // Load the chain in position order: node [0] clears the destination seq (a whole base/root
        // snapshot), nodes [1..] append their delta cells with NO_CLEAR so base + deltas compose.
        // A 1-element chain is exactly the previous single clearing load. Keep its two-step load
        // so manual snapshots retain the target fork's serialized multimodal token metadata.
        if (node_paths.size() == 1) {
            size_t n_packed = 0;
            llama_tokens packed;
            size_t nread = llama_state_seq_load_file(
                ctx_tgt, node_paths.front().c_str(), slot.id, nullptr, 0, &n_packed);
            if (nread != 0) {
                packed.resize(std::max<size_t>(1, n_packed));
                nread = llama_state_seq_load_file(
                    ctx_tgt, node_paths.front().c_str(), slot.id, packed.data(), packed.size(), &n_packed);
            }
            if (out_nread) { *out_nread = nread; }
            if (nread == 0) {
                slot.prompt.tokens.clear();
                return false;
            }

            packed.resize(n_packed);
            server_tokens restored = restored_media_tokens != nullptr
                ? restored_media_tokens->clone()
                : server_tokens::deserialize(packed, mctx != nullptr);
            if (restored.size() > (size_t) slot.n_ctx || !restored.validate(ctx_tgt)) {
                slot.prompt_clear();
                return false;
            }
            token_count = restored.size();
            if (out_token_count) { *out_token_count = token_count; }
            slot.prompt.clear();
            slot.prompt.tokens = std::move(restored);
        } else {
            llama_tokens tokens;
            tokens.resize(slot.n_ctx);
            size_t total_nread = 0;
            for (size_t i = 0; i < node_paths.size(); ++i) {
                const llama_state_seq_flags flags = (i == 0) ? 0 : LLAMA_STATE_SEQ_FLAGS_NO_CLEAR;
                size_t node_token_count = 0;
                const size_t nread = llama_state_seq_load_file_ext(
                    ctx_tgt, node_paths[i].c_str(), slot.id, flags,
                    tokens.data(), tokens.size(), &node_token_count);
                if (nread == 0) {
                    slot.prompt_clear(); // a failed delta may already have damaged this sequence
                    if (out_nread)       { *out_nread = total_nread; }
                    if (out_token_count) { *out_token_count = 0; }
                    return false;
                }
                total_nread += nread;
                token_count = node_token_count; // the tip (last) node header carries the full [0, hi) list
            }
            if (out_nread)       { *out_nread = total_nread; }
            if (out_token_count) { *out_token_count = token_count; }
            tokens.resize(token_count);
            // A v4 media delta's .meta carries the whole token/record tiling, while
            // its chain composes the KV from a root plus range saves. Reuse the live,
            // identity-verified prefix to preserve its chunk mapping after the compose.
            server_tokens restored = restored_media_tokens != nullptr
                ? restored_media_tokens->clone()
                : server_tokens(tokens, mctx != nullptr);
            if (restored.size() > (size_t) slot.n_ctx || !restored.validate(ctx_tgt)) {
                slot.prompt_clear();
                return false;
            }
            slot.prompt.clear();
            slot.prompt.tokens = std::move(restored);
        }
        slot.just_restored = true;

        // Reconstruct a context checkpoint at the restored position so hybrid/recurrent (and SWA)
        // models — which cannot partially rewind — can reuse this state for the suffix; other
        // models do not need it.
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            const auto ckpt_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
            const auto ckpt_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
            if (ckpt_pos_min >= 0) {
                slot.prompt.checkpoints.clear();
                create_checkpoint(slot, 0, ckpt_pos_min, ckpt_pos_max);
            }
        }

        // The restored state's running distribution is unknown; invalidate any stale capture so a
        // later SLOT_SAVE cannot persist a mismatched sidecar.
        slot.logits_last.clear();
        slot.logits_last_n_tokens = -1;

        // Load the regenerate logits sidecar (FULL only) so an exact-prompt regenerate can emit the
        // first token without re-decoding into the restored recurrent state.
        slot.restored_logits.clear();
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            if (slot_logits_read(node_paths.back(), nv, (uint32_t) token_count, slot.restored_logits)) {
                SLT_INF(slot, "loaded logits sidecar (%d vocab, %zu tokens) — regenerate fast-path armed\n", nv, token_count);
            }
        }
        return true;
    }

    std::string checkpoint_text_preview(const server_tokens & tokens, size_t token_pos) const {
        constexpr size_t N_TOKENS_EACH_SIDE = 10;
        constexpr size_t N_CHARS_MAX = 320;

        const size_t center = std::min(token_pos, tokens.size());
        const size_t begin = center > N_TOKENS_EACH_SIDE ? center - N_TOKENS_EACH_SIDE : 0;
        const size_t end = std::min(tokens.size(), center + N_TOKENS_EACH_SIDE);

        std::string out;
        for (size_t i = begin; i < end && out.size() < N_CHARS_MAX; ++i) {
            if (i == center) {
                out += " | ";
            }
            const llama_token token = tokens[i];
            const std::string piece = token == LLAMA_TOKEN_NULL
                ? "[mtmd]"
                : common_token_to_piece(ctx_tgt, token);
            for (const char c : piece) {
                if (out.size() >= N_CHARS_MAX) {
                    break;
                }
                switch (c) {
                    case '\\': out += "\\\\"; break;
                    case '\n': out += "\\n";  break;
                    case '\r': out += "\\r";  break;
                    case '\t': out += "\\t";  break;
                    case '\"': out += "\\\""; break;
                    default:   out += c;      break;
                }
            }
        }
        if (end < tokens.size() || out.size() >= N_CHARS_MAX) {
            out += "…";
        }
        return out;
    }

    // Message-start delimiters alone cannot locate the end of an assistant reply when a template
    // emits text between that reply and the next user marker. A template may supply an explicit
    // assistant terminator; use it where available instead of treating the next user marker as an
    // implicit assistant end.
    int32_t last_historical_assistant_end(
            const server_tokens & tokens,
            const common_chat_msg_spans & spans) const {
        const auto & assistant_end_tokens = spans.assistant_end_tokens;
        if (assistant_end_tokens.empty()) {
            return spans.last_historical_assistant_message_end();
        }

        const auto & cell_tokens = tokens.get_cell_tokens();
        const int32_t last_user_pos = spans.last_user_message_pos();
        for (auto it = spans.spans.rbegin(); it != spans.spans.rend(); ++it) {
            if (it->role != COMMON_CHAT_ROLE_ASSISTANT ||
                (last_user_pos >= 0 && (int32_t) it->pos >= last_user_pos)) {
                continue;
            }

            const size_t end = std::min(tokens.size(), it->pos + it->len);
            for (size_t pos = it->pos; pos + assistant_end_tokens.size() <= end; ++pos) {
                if (std::equal(assistant_end_tokens.begin(), assistant_end_tokens.end(), cell_tokens.begin() + pos)) {
                    return (int32_t) (pos + assistant_end_tokens.size());
                }
            }
            return -1;
        }
        return -1;
    }

    // FULL/recurrent memory cannot discard a divergent suffix in place. Its raw LCP is
    // therefore NOT a usable RAM resume point: only a checkpoint at or before the
    // divergence is. This is computed before inspecting disk candidates so the disk
    // margin is measured against a real alternative rather than an impossible rewind.
    int usable_ram_prefix_for_disk(server_slot & slot, int raw_lcp) const {
        if (raw_lcp <= 0 || ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
            raw_lcp == (int) slot.prompt.tokens.size()) {
            SLT_INF(slot, "auto-restore: RAM raw prefix=%d, usable prefix=%d (direct reuse)\n",
                    raw_lcp, raw_lcp);
            return raw_lcp;
        }

        const llama_pos pos_diverge = slot.prompt.tokens.pos_next(raw_lcp);
        const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const bool has_new_tokens = raw_lcp < slot.task->n_tokens();
        const llama_pos pos_min_thold = std::max(0, pos_diverge - (has_new_tokens ? 0 : 1));
        const common_prompt_checkpoint * selected = nullptr;

        for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
            const auto & checkpoint = **it;
            const bool after_divergence = checkpoint.pos_max > pos_diverge;
            const bool tail_safe = checkpoint.pos_min == 0 || checkpoint.pos_min < pos_min_thold;
            const bool usable = pos_min >= pos_min_thold && !after_divergence && tail_safe;
            SLT_INF(slot,
                    "RAM checkpoint candidate: n_tokens=%" PRId64 " pos=[%d,%d] usable=%s reason=%s text=\"%s\"\n",
                    checkpoint.n_tokens, checkpoint.pos_min, checkpoint.pos_max,
                    usable ? "yes" : "no",
                    after_divergence ? "after-divergence" :
                    !tail_safe ? "tail-boundary" :
                    pos_min < pos_min_thold ? "memory-position" : "eligible",
                    checkpoint_text_preview(slot.prompt.tokens, checkpoint.n_tokens).c_str());
            if (usable && selected == nullptr) {
                selected = &checkpoint;
            }
        }

        int usable_prefix = 0;
        if (selected != nullptr) {
            const llama_pos pos_restore = std::min(
                pos_diverge, std::max(selected->pos_min + 1, selected->pos_max));
            usable_prefix = (int) std::min(
                slot.prompt.tokens.size_up_to_pos(pos_restore), (size_t) selected->n_tokens);
        }
        SLT_INF(slot,
                "auto-restore: RAM raw prefix=%d, usable checkpoint prefix=%d, divergence_pos=%d, checkpoints=%zu\n",
                raw_lcp, usable_prefix, pos_diverge, slot.prompt.checkpoints.size());
        return usable_prefix;
    }

    enum class auto_restore_result { rejected, loaded, slot_lost };

    // Verify persisted tokens, media identity and fingerprint before touching the slot.
    // Rejection preserves RAM; a failed load after clearing the resident KV does not.
    auto_restore_result auto_restore_into_slot(server_slot & slot, const auto_cache_entry & cand,
                               const server_tokens & req, int n_keep_mem) {
        // Disk snapshots contain target KV only. The draft KV and speculative
        // carry state cannot be reconstructed from them, so fall through to a
        // normal prompt evaluation when speculation is active.
        if (slot.can_speculate()) {
            return auto_restore_result::rejected;
        }

        // Read the small .meta sidecar (cells + fp + optional media records) — never opens the
        // multi-GB state file until identity has passed every gate.
        model_fp disk_fp;
        llama_tokens disk_toks;
        std::vector<server_media_record> disk_media;
        uint64_t disk_parent_id = 0;
        uint32_t disk_range_lo  = 0;
        uint32_t disk_range_hi  = 0;
        uint32_t disk_meta_version = 0;
        if (!slot_meta_read(cand.state_path, disk_fp, disk_toks,
                            &disk_parent_id, &disk_range_lo, &disk_range_hi, &disk_media,
                            &disk_meta_version)) {
            SLT_INF(slot, "auto-restore: disk candidate rejected (invalid metadata), file=%s\n",
                    cand.state_path.c_str());
            return auto_restore_result::rejected; // invariant 4
        }
        if (!(disk_fp == cur_fp)) {
            SLT_INF(slot, "auto-restore: disk candidate rejected (fingerprint mismatch), file=%s\n",
                    cand.state_path.c_str());
            return auto_restore_result::rejected; // invariant 3
        }
        const bool disk_is_delta = disk_parent_id != 0 || disk_range_lo != 0;
        const char * disk_kind = disk_is_delta
            ? (disk_media.empty() ? "delta" : "media-delta")
            : (disk_media.empty() ? "whole" : "media-whole");
        SLT_INF(slot, "auto-restore: disk candidate kind=%s, tokens=%zu, file=%s\n",
                disk_kind, disk_toks.size(), cand.state_path.c_str());
        // Even current sidecars can describe a full payload written by a non-range
        // backend. Recheck capability here before clearing or appending to the slot.
        if (disk_is_delta && !auto_can_restore_delta(disk_meta_version)) {
            SLT_WRN(slot, "auto-restore: unsupported disk delta snapshot skipped, file=%s\n",
                    cand.state_path.c_str());
            return auto_restore_result::rejected;
        }
        const llama_tokens & req_cells = req.get_cell_tokens();
        std::vector<server_media_record> req_media;
        try {
            req_media = req.extract_media_records();
        } catch (const std::exception & e) {
            SLT_WRN(slot, "auto-restore: refused media candidate, %s\n", e.what());
            return auto_restore_result::rejected;
        }
        if (disk_media.size() > req_media.size()) {
            SLT_INF(slot, "auto-restore: disk candidate rejected (media record count), file=%s\n",
                    cand.state_path.c_str());
            return auto_restore_result::rejected;
        }
        for (size_t i = 0; i < disk_media.size(); ++i) {
            const auto & disk = disk_media[i];
            const auto & live = req_media[i];
            if (disk.start_idx != live.start_idx || disk.n_tokens != live.n_tokens ||
                disk.n_pos != live.n_pos || disk.nx != live.nx || disk.ny != live.ny ||
                disk.is_audio != live.is_audio || disk.id != live.id) {
                SLT_INF(slot, "auto-restore: disk candidate rejected (media identity mismatch), file=%s\n",
                        cand.state_path.c_str());
                return auto_restore_result::rejected;
            }
        }
        // Byte-verify the cell stream. NULL equality alone is never enough: the record comparison
        // above proves each matched media run is the same image/audio with the same geometry.
        const size_t lim = std::min(disk_toks.size(), req_cells.size());
        size_t v = 0;
        while (v < lim && disk_toks[v] == req_cells[v]) {
            ++v;
        }
        // Only WHOLE-block prefixes are valid reuse lengths (hash boundaries).
        const int B = params_base.slot_save_block;
        int n_keep_disk;
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            // a FULL/recurrent/hybrid/SWA state cannot be PARTIALLY rewound —
            // do_slot_restore loads the ENTIRE L-token snapshot, and a later keep_first(n_past<L)
            // would issue a PARTIAL common_context_seq_rm that GGML_ABORTs the server (a FULL model's
            // llama_memory_seq_rm refuses a partial range). So we ONLY auto-restore a FULL snapshot
            // when the request diverges at or beyond the snapshot end (v == disk_toks.size(), i.e.
            // the whole snapshot is a verified prefix of the request). If the request diverges INSIDE
            // the snapshot, refuse and fall back to normal prefill — never restore a FULL snapshot we
            // would have to partially unwind. (No block-boundary clamp for FULL: only the exact whole
            // snapshot is a legal restore length here.)
            if (v != disk_toks.size()) {
                SLT_INF(slot, "auto-restore: disk candidate rejected (token mismatch; FULL needs whole prefix) "
                              "(verified %zu of %zu snapshot tokens; request %zu) — skipping %s\n",
                        v, disk_toks.size(), req_cells.size(), cand.state_path.c_str());
                return auto_restore_result::rejected;
            }
            n_keep_disk = (int) disk_toks.size();
        } else {
            // PART memory cannot continue from inside a snapshot: trimming the divergent tail
            // also drops the snapshot end window, and the window behind the divergence is gone.
            // Only whole-prefix snapshots are usable here (same rule as FULL above).
            if (v != disk_toks.size()) {
                SLT_INF(slot, "auto-restore: disk candidate rejected (request diverges inside snapshot, PART needs whole prefix), file=%s\n",
                        cand.state_path.c_str());
                return auto_restore_result::rejected;
            }
            n_keep_disk = (int) disk_toks.size();
        }
        if (n_keep_disk <= 0) {
            SLT_INF(slot, "auto-restore: disk candidate rejected (no whole-block token prefix), file=%s\n",
                    cand.state_path.c_str());
            return auto_restore_result::rejected;
        }
        if (n_keep_disk < params_base.slot_restore_min_tokens) {
            SLT_INF(slot, "auto-restore: disk candidate rejected (verified prefix %d below restore floor %d), recomputing\n",
                    n_keep_disk, params_base.slot_restore_min_tokens);
            return auto_restore_result::rejected;
        }
        // MARGIN gate (invariant 5): only pay a multi-GB load if disk strictly beats the
        // usable in-memory resume point by at least one block — never compare against
        // a FULL-model raw LCP that cannot be rewound to the divergence.
        if (n_keep_disk < n_keep_mem + B) {
            SLT_INF(slot, "auto-restore: disk candidate rejected (usable RAM prefix %d is within one block of disk %d)\n",
                    n_keep_mem, n_keep_disk);
            return auto_restore_result::rejected;
        }
        // Build the root->tip chain of node .bin paths (the tree is DERIVED FROM DISK — no in-RAM
        // map). A v1 whole snapshot is its own root: a single-element chain == the previous single
        // clearing load. A v3 delta only stores its tail cells, so walk parent links to the root and
        // load base + deltas in position order (NO_CLEAR) to recompose the full prefix. Do this
        // BEFORE touching the slot so any inconsistency (missing/corrupt/non-contiguous node) simply
        // returns 0 for a cold prefill, never disturbing the resident KV (invariant 4).
        std::vector<std::string> chain;
        chain.push_back(cand.state_path);
        if (disk_parent_id != 0 || disk_range_lo != 0) {
            uint64_t cur_parent_id = disk_parent_id;
            uint32_t cur_range_lo  = disk_range_lo;
            const size_t MAX_CHAIN_DEPTH = 4096; // bounded walk: a corrupt/looping link never hangs.
            while (true) {
                if (chain.size() > MAX_CHAIN_DEPTH) {
                    return auto_restore_result::rejected; // pathological depth -> cold prefill (invariant 4)
                }
                const std::string parent_path = auto_parent_state_filename(cur_parent_id, cur_range_lo);
                model_fp     parent_fp;
                llama_tokens parent_toks;
                std::vector<server_media_record> parent_media;
                uint64_t     parent_parent_id = 0;
                uint32_t     parent_lo        = 0;
                uint32_t     parent_hi        = 0;
                uint32_t     parent_meta_version = 0;
                if (!slot_meta_read(parent_path, parent_fp, parent_toks,
                                    &parent_parent_id, &parent_lo, &parent_hi, &parent_media,
                                    &parent_meta_version)) {
                    return auto_restore_result::rejected; // parent meta missing/corrupt -> cold prefill
                }
                if (!(parent_fp == cur_fp)) {
                    return auto_restore_result::rejected; // fingerprint drift on the parent -> cold prefill
                }
                if ((parent_parent_id != 0 || parent_lo != 0) && !auto_can_restore_delta(parent_meta_version)) {
                    return auto_restore_result::rejected; // never compose a legacy range state
                }
                // contiguity: the parent must end exactly where its child begins.
                if (parent_hi != cur_range_lo) {
                    return auto_restore_result::rejected;
                }
                // IDENTITY: hash + range-contiguity alone do NOT prove this .bin holds the request's
                // actual prefix — a parent_id/n_tokens filename collision (two distinct prefixes of
                // equal length whose block-boundary hash coincides) or a base rewritten for a
                // different prefix could land on the same deterministic name and compose the WRONG KV
                // for [0, parent_hi) under NO_CLEAR, silently. The tip's `disk_toks` is the
                // authoritative full [0, range_hi) token record and is already byte-verified against
                // the request (up to `v`), so byte-verify the parent's recorded tokens against that
                // tip prefix. Comparing to `disk_toks` (not `req`) also keeps the legitimate PART
                // mid-parent divergence case restorable: there the request diverges before parent_hi
                // yet the trimmed restore stays valid, and parent_toks still equals disk_toks[0,hi).
                if (parent_toks.size() != (size_t) parent_hi ||
                    (size_t) parent_hi > disk_toks.size() ||
                    !std::equal(parent_toks.begin(), parent_toks.end(), disk_toks.begin())) {
                    return auto_restore_result::rejected; // parent KV does not correspond to this prefix -> cold prefill
                }
                // NULL cell equality cannot identify an image/audio chunk. Every media record
                // inherited by this parent must be identical to the corresponding tip record.
                for (const auto & parent_media_record : parent_media) {
                    const auto it = std::lower_bound(disk_media.begin(), disk_media.end(), parent_media_record.start_idx,
                        [](const server_media_record & record, uint32_t start_idx) {
                            return record.start_idx < start_idx;
                        });
                    if (it == disk_media.end() || it->start_idx != parent_media_record.start_idx ||
                        it->n_tokens != parent_media_record.n_tokens || it->n_pos != parent_media_record.n_pos ||
                        it->nx != parent_media_record.nx || it->ny != parent_media_record.ny ||
                        it->is_audio != parent_media_record.is_audio || it->id != parent_media_record.id) {
                        return auto_restore_result::rejected;
                    }
                }
                // the parent .bin must exist (meta is published last, but an orphan-reap can race).
                { std::ifstream pf(parent_path, std::ios::binary); if (!pf) { return auto_restore_result::rejected; } }
                chain.push_back(parent_path);
                if (parent_parent_id == 0 && parent_lo == 0) {
                    break; // reached the root covering [0, hi)
                }
                cur_parent_id = parent_parent_id;
                cur_range_lo  = parent_lo;
            }
            // chain is tip..root; reverse to root..tip (position order) for the compose load.
            std::reverse(chain.begin(), chain.end());
        }
        server_tokens media_prefix;
        const server_tokens * restore_tracking = nullptr;
        if (!disk_media.empty()) {
            media_prefix = req.clone();
            media_prefix.keep_first(disk_toks.size());
            restore_tracking = &media_prefix;
        }
        // From here on a failed disk read must not reuse metadata from the old RAM state.
        slot.prompt_clear();
        if (!do_slot_restore(slot, chain, nullptr, nullptr, restore_tracking)) {
            SLT_WRN(slot, "auto-restore: disk load failed after clearing resident KV, file=%s\n",
                    cand.state_path.c_str());
            return auto_restore_result::slot_lost;
        }
        // do_slot_restore loaded the snapshot. The gates above allow only whole-prefix
        // snapshots (any model), so the existing regenerate / suffix-reuse path takes over
        // with no partial rewind. The verified prefix is what we claim as reused.
        // Bump every node on the chain's mtime so the LRU treats a reused-but-not-rewritten base (and
        // each shared delta) as recently-used (true LRU, not least-recently-written) — critical for
        // the fan-out case where many requests restore one hot base prefix, and so eviction keeps the
        // whole live chain warm. Best-effort; never errors the restore (invariant 4).
        for (const std::string & node_path : chain) {
            auto_touch_unit(node_path);
        }
        SLT_INF(slot, "auto-restore: accepted %s snapshot, reused %d tokens from disk (RAM prefix match was %d), chain=%zu, file=%s\n",
                disk_kind, n_keep_disk, n_keep_mem, chain.size(), cand.state_path.c_str());
        return auto_restore_result::loaded;
    }

    // AUTO-SAVE: persist a slot's KV before it is discarded, keyed by its token-prefix block hash.
    // Skips redundant writes (an equal-or-longer snapshot already covers this prefix), writes the
    // state + .logits + .meta as a 3-file unit (atomically, .meta LAST so a torn write is never
    // indexed), enforces the bounded LRU, then reconciles the index. Invariant 1: first statement
    // is the gate. `prefix_tokens` is normally SIZE_MAX (the whole live prompt); a RAM checkpoint
    // passes its own prefix length while the context still holds that exact checkpoint state.
    bool auto_save_slot_if_useful(
            server_slot & slot, size_t prefix_tokens = SIZE_MAX, bool queue_background = false) {
        if (!auto_cache_enabled()) {
            return false; // off by default
        }
        if (prefix_tokens == SIZE_MAX && slot.auto_disk_checkpoint_published) {
            return false; // checkpoint snapshots are the retained disk cache for this completed prompt
        }
        // exclusions reuse the existing guards. NOTE: an idle slot has already been reset(), so
        // `slot.task` is null here — the just-finished task survives as `slot.task_prev`. Use it for
        // the generative check (COMPLETION/INFILL only). Media identity is extracted per request;
        // an identity-less placeholder can never be verified later and is therefore not persisted.
        const auto & wtask = slot.task ? slot.task : slot.task_prev;
        if (!wtask || !wtask->need_sampling()) {
            return false;
        }
        // The fingerprint captures the GLOBAL LoRA set; refuse to persist a snapshot taken under a
        // per-request adapter override that differs from it (invariant 3). (Conservative: a future version
        // could fold the slot's adapters into the snapshot fingerprint instead.)
        if (!are_lora_equal(slot.lora, params_base.lora_adapters)) {
            return false;
        }
        const bool has_media = slot.prompt.tokens.has_media();
        std::vector<server_media_record> media;
        try {
            if (has_media) {
                media = slot.prompt.tokens.extract_media_records();
            }
        } catch (const std::exception & e) {
            SLT_WRN(slot, "auto-save: skipped media snapshot, %s\n", e.what());
            return false;
        }
        // The KV state is cell-aligned. For text this preserves the frozen v1 token stream;
        // media snapshots retain their NULL cells and carry the accompanying records in v2.
        llama_tokens toks = has_media ? slot.prompt.tokens.get_cell_tokens()
                                      : slot.prompt.tokens.get_text_tokens();
        if (prefix_tokens != SIZE_MAX) {
            if (prefix_tokens > toks.size() || !boundary_is_chunk_safe(toks, media, prefix_tokens)) {
                return false; // never publish a state with a token list that ends inside a media chunk
            }
            toks.resize(prefix_tokens);
            media.erase(std::remove_if(media.begin(), media.end(), [prefix_tokens](const server_media_record & record) {
                return (size_t) record.start_idx + record.n_tokens > prefix_tokens;
            }), media.end());
        }
        // effective floor = max(block, min-tokens): a snapshot must cover >= 1 block AND clear the
        // configured minimum-size threshold. A trivially small prefix saves little prefill against
        // the state-file write + later restore, so it is skipped.
        const int save_floor = std::max(params_base.slot_save_block, params_base.slot_save_min_tokens);
        if ((int) toks.size() < save_floor) {
            return false; // below the floor: not worth a multi-GB write
        }
        uint64_t prefix_hash = 0;
        const auto bhs = auto_block_hashes(toks, media, params_base.slot_save_block,
                                           cur_fp.fp_model, cur_fp.fp_mmproj, &prefix_hash);
        if (bhs.empty()) {
            return false;
        }
        const uint64_t full_hash = bhs.back(); // commits the whole whole-block prefix
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            const bool full = (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
            const auto & index = full ? auto_idx.by_prefix : auto_idx.by_boundary;
            const auto it = index.find(full ? prefix_hash : full_hash);
            if (it != index.end()) {
                for (const auto_cache_entry & c : it->second) {
                    model_fp disk_fp;
                    llama_tokens disk_toks;
                    uint64_t parent_id = 0;
                    uint32_t range_lo = 0;
                    if (!slot_meta_read(c.state_path, disk_fp, disk_toks,
                                        &parent_id, &range_lo)) {
                        continue;
                    }
                    if (!(disk_fp == cur_fp) || parent_id != 0 || range_lo != 0) {
                        continue; // an old delta must never suppress a whole replacement snapshot
                    }
                    // FULL: only an EXACT-length snapshot substitutes (a longer one is unusable, a
                    // shorter one is a different resume point) — otherwise this incremental save would
                    // be suppressed by a longer snapshot the model can never restore. PART: an
                    // equal-or-longer snapshot already covers this prefix (it can rewind to it).
                    if (full && (c.n_tokens != toks.size() || disk_toks != toks)) {
                        continue;
                    }
                    if (full ? (disk_toks.size() == toks.size()) : (disk_toks.size() >= toks.size())) {
                        return true; // a usable snapshot for this exact prefix already exists
                    }
                }
            }
        }

        // INCREMENTAL SAVE: when --slot-save-incremental, write only the KV cells added since the
        // deepest already-saved snapshot on this branch (a v3 text or v4 media delta node) instead of re-D2H'ing and
        // re-writing the whole prefix. Find the deepest candidate whose persisted tokens are a STRICT
        // prefix of this prompt under the same fingerprint; the delta .bin then holds cells
        // [parent_hi, N). The parent-find scans all candidates rather than the restore cap, so the
        // shortest shared base remains available after many divergent continuations.
        bool     have_parent = false;
        uint64_t parent_id   = 0;
        uint32_t parent_hi   = 0;
        // Only a memory backend with a composable range state can produce a delta.
        // Fall back to an independent whole snapshot on other backends.
        if (params_base.slot_save_incremental && llama_state_seq_can_restore_range(ctx_tgt)) {
            for (const auto_cache_entry & cand : auto_index_lookup(toks, media, /*max_attempts=*/SIZE_MAX)) {
                model_fp     disk_fp;
                llama_tokens disk_toks;
                std::vector<server_media_record> disk_media;
                if (!slot_meta_read(cand.state_path, disk_fp, disk_toks,
                                    nullptr, nullptr, nullptr, &disk_media)) {
                    continue; // unreadable meta -> not a usable parent (invariant 4)
                }
                if (!(disk_fp == cur_fp)) {
                    continue; // invariant 3
                }
                // STRICT prefix: disk_toks == toks[0:disk_toks.size()] AND disk_toks.size() < toks.size()
                // (a delta must add at least one token; an equal/longer snapshot is not a parent here).
                if (disk_toks.size() >= toks.size() ||
                    !std::equal(disk_toks.begin(), disk_toks.end(), toks.begin())) {
                    continue;
                }
                const size_t parent_size = disk_toks.size();
                if (!boundary_is_chunk_safe(toks, media, parent_size)) {
                    continue;
                }
                // Equal NULL cells alone do not prove that the candidate's inherited
                // images/audio are the same. Verify every record in its shared prefix.
                bool media_match = true;
                for (const auto & disk_record : disk_media) {
                    const auto it = std::lower_bound(media.begin(), media.end(), disk_record.start_idx,
                        [](const server_media_record & record, uint32_t start_idx) {
                            return record.start_idx < start_idx;
                        });
                    if (it == media.end() || it->start_idx != disk_record.start_idx ||
                        it->n_tokens != disk_record.n_tokens || it->n_pos != disk_record.n_pos ||
                        it->nx != disk_record.nx || it->ny != disk_record.ny ||
                        it->is_audio != disk_record.is_audio || it->id != disk_record.id) {
                        media_match = false;
                        break;
                    }
                }
                if (!media_match) {
                    continue;
                }
                // parent_id = the parent node's chain_hash = the last whole-block boundary hash of its
                // token prefix. Since disk_toks == toks[0:parent_hi], this reproduces the parent's own
                // full_hash, so the parent hash + token count resolves to exactly the parent's file
                // (the deterministic link U4's restore walk resolves). The parent cleared save_floor >=
                // block, so its prefix has at least one boundary; guard defensively regardless.
                const llama_tokens prefix(toks.begin(), toks.begin() + parent_size);
                std::vector<server_media_record> prefix_media;
                for (const auto & record : media) {
                    if ((size_t) record.start_idx + record.n_tokens <= parent_size) {
                        prefix_media.push_back(record);
                    }
                }
                const auto pbhs = auto_block_hashes(prefix, prefix_media, params_base.slot_save_block,
                                                     cur_fp.fp_model, cur_fp.fp_mmproj);
                if (pbhs.empty()) {
                    continue;
                }
                parent_hi   = (uint32_t) parent_size;
                parent_id   = pbhs.back();
                have_parent = true;
                break; // deepest (longest-first) strict-prefix parent
            }
        }

        const std::string fname = have_parent
            ? auto_delta_state_filename(full_hash, toks.size())
            : auto_state_filename(full_hash, toks.size());
        if (queue_background) {
            const llama_pos range_lo = have_parent ? slot.prompt.tokens.pos_next(parent_hi) : -1;
            const size_t state_size = have_parent
                ? llama_state_seq_get_size_range(ctx_tgt, slot.id, range_lo, -1)
                : llama_state_seq_get_size_ext(ctx_tgt, slot.id, 0);
            if (state_size == 0) {
                SLT_WRN(slot, "%s", "auto-save: failed to capture background snapshot size\n");
                return false;
            }

            auto_snapshot_job job;
            job.slot_id = slot.id;
            job.fname = fname;
            job.fp = cur_fp;
            job.toks = std::move(toks);
            job.media = std::move(media);
            job.block_hashes = bhs;
            job.prefix_hash = prefix_hash;
            job.have_parent = have_parent;
            job.parent_id = parent_id;
            job.parent_hi = parent_hi;
            job.state_data.resize(state_size);
            const size_t ncopy = have_parent
                ? llama_state_seq_get_data_range(ctx_tgt, job.state_data.data(), job.state_data.size(),
                                                 slot.id, range_lo, -1)
                : llama_state_seq_get_data_ext(ctx_tgt, job.state_data.data(), job.state_data.size(), slot.id, 0);
            if (ncopy != job.state_data.size()) {
                SLT_WRN(slot, "%s", "auto-save: failed to capture background snapshot data\n");
                return false;
            }
            if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                slot.logits_last_n_tokens == (int32_t) job.toks.size() && !slot.logits_last.empty()) {
                job.logits = slot.logits_last;
                job.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            }
            if (!auto_enqueue_snapshot(std::move(job))) {
                // A single active blob is deliberate: keep the prompt path moving and
                // never accumulate three additional full-state copies in host RAM.
                SLT_INF(slot, "%s", "auto-save: background writer busy; skipping checkpoint snapshot\n");
                return true;
            }
            SLT_INF(slot, "auto-save: checkpoint snapshot handed to background writer (tokens=%zu)\n",
                    prefix_tokens);
            return true;
        }
        // cross-process atomicity: the temp path MUST be unique per writer. The final
        // name (fname) is deterministic (fp + chain hash + tok count), so two processes sharing one
        // --slot-save-path would otherwise both stream a multi-GB state into the SAME "<fname>.tmp"
        // and interleave -> a corrupt temp gets renamed over a good final file. We disambiguate the
        // temp with pid + a per-process monotonic counter, so each writer owns its own complete temp
        // and the deterministic-name rename is the ONLY shared, atomic step (idempotent: identical
        // content). The sidecar temps derive from this same unique base so they are unique too.
        // (nonce is atomic so it stays correct if save I/O is later threaded.)
        static std::atomic<uint64_t> s_tmp_nonce{0};
        const uint64_t nonce = s_tmp_nonce.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp = fname + "." + std::to_string((long) getpid()) + "." +
                                std::to_string(nonce) + ".tmp";

        // 1) write the state to a per-writer-unique temp path (atomic via rename below). NOTE:
        //    llama_state_seq_save_file writes in place, so we write to the unique temp then rename — a
        //    crash mid-write never leaves a corrupt state file the index would trust.
        //    When a parent was found (incremental mode), write a delta covering only cells [parent_hi, N)
        //    via the range save; otherwise the exact whole-snapshot save (byte-identical v1 path).
        const size_t nwrite = have_parent
            ? llama_state_seq_save_file_range(ctx_tgt, tmp.c_str(), slot.id,
                                              slot.prompt.tokens.pos_next(parent_hi), -1, toks.data(), toks.size())
            : llama_state_seq_save_file(ctx_tgt, tmp.c_str(), slot.id, toks.data(), toks.size());
        if (nwrite == 0) {
            std::error_code ec; std::filesystem::remove(tmp, ec);
            return false; // invariant 4: disk full / IO error -> generation unaffected
        }
        // 2) regenerate logits sidecar on the temp path (FULL only, and only when the captured
        //    distribution provably belongs to this exact state — the same stamp check SLOT_SAVE uses).
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
            slot.logits_last_n_tokens == (int32_t) toks.size() && !slot.logits_last.empty()) {
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            slot_logits_write(tmp, slot.logits_last, nv, (uint32_t) toks.size());
        }
        // 3) meta sidecar on the temp path (tokens + fingerprint). Written but renamed LAST. In
        //    incremental mode this is a v3 text or v4 media delta-node meta carrying parent_id +
        //    [parent_hi, N); a whole save retains the v1/v2 formats.
        const bool meta_ok = have_parent
            ? slot_meta_write(tmp, cur_fp, toks, full_hash, /*is_node=*/true, parent_id, parent_hi,
                              (uint32_t) toks.size(), media)
            : slot_meta_write(tmp, cur_fp, toks, full_hash, false, 0, 0, 0, media);
        if (!meta_ok) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            std::filesystem::remove(slot_logits_sidecar_path(tmp), ec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), ec);
            return false; // invariant 4
        }
        // 4) atomic publish: rename state first, then sidecars to their final names. .meta is the
        //    last to appear, so the startup scan (which keys on .meta) never sees a half-written unit.
        std::error_code ec;
        std::filesystem::rename(tmp, fname, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            std::filesystem::remove(slot_logits_sidecar_path(tmp), ec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), ec);
            return false; // invariant 4
        }
        std::filesystem::rename(slot_logits_sidecar_path(tmp), slot_logits_sidecar_path(fname), ec);
        ec.clear();
        std::filesystem::rename(slot_meta_sidecar_path(tmp), slot_meta_sidecar_path(fname), ec);
        // the .meta is the scan key — a unit whose .meta never landed must NOT be
        // published. If the meta rename failed, the .bin is already in place but unindexable, so we
        // unlink the orphan .bin (and any leftover temps) and DO NOT insert into the in-memory index.
        // Leaving the .bin would waste disk and a restart scan would skip it anyway (no .meta).
        if (ec) {
            std::error_code rec;
            std::filesystem::remove(fname, rec);
            std::filesystem::remove(slot_logits_sidecar_path(fname), rec);
            std::filesystem::remove(slot_logits_sidecar_path(tmp), rec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), rec);
            return false; // invariant 4: don't index a unit whose .meta (the scan key) never published
        }

        SLT_INF(slot, "auto-save: snapshot saved (%s, tokens=%zu, range=[%u,%zu)) to %s\n",
                have_parent ? (has_media ? "media-delta" : "delta") : (has_media ? "media-whole" : "whole"),
                toks.size(), have_parent ? parent_hi : 0, toks.size(), fname.c_str());

        // index insert (every boundary -> this snapshot), then bounded-LRU + reconcile.
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            auto_cache_entry e{ fname, (uint32_t) toks.size(), cur_fp };
            for (uint64_t bh : bhs) {
                auto_index_insert_locked(bh, e);
            }
            auto_index_insert_prefix_locked(prefix_hash, e);
            auto_idx.indexed_files.insert(fname); // remember our own write so a refresh won't re-open it
        }
        // Eviction is opt-in and scoped to the auto cache. This hook already runs only under
        // auto_cache_enabled(), but the gate is stated at the call site too so the invariant
        // (a bounded, self-reaping store belongs to --slot-save-auto, never plain --slot-save-path)
        // is local to every enforce_limits caller.
        bool oversized = false;
        if (auto_cache_enabled() &&
            (params_base.slot_save_max_count > 0 || params_base.slot_save_max_bytes > 0)) {
            slot_save_enforce_limits(params_base.slot_save_path,
                                     params_base.slot_save_max_count,
                                     params_base.slot_save_max_bytes,
                                     fname, oversized);
        }
        // Reconcile index with what the LRU kept (ours or a peer's) AND adopt the post-write dir
        // mtime as our scan baseline — both under ONE lock. Re-baselining here means OUR OWN
        // save+evict does not make the next lookup think a PEER changed the dir (which would force a
        // redundant full re-scan); a real peer write afterwards bumps the mtime again -> still
        // detected. CALLER holds no lock here.
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            auto_index_drop_missing_locked();
            std::error_code mec;
            const auto dmt = std::filesystem::last_write_time(params_base.slot_save_path, mec);
            if (!mec) {
                auto_idx.dir_mtime = dmt;
            }
        }
        return !oversized;
    }

    // AUTO-SAVE (shutdown): persist every slot's warm KV on graceful terminate — the third
    // call site of auto_save_slot_if_useful, symmetric with the idle-flush and
    // get_available_slot sites. Called exactly once, from server_context::start_loop()
    // after the queue loop has exited: same (main) thread that owns all slot mutation,
    // update_slots quiescent, strictly before llama_backend_free() in the caller's
    // clean_up(). Invariant 1: gate first.
    //
    // Processing slots ARE saved (deliberately, unlike invariant 5's release-site caveat): the
    // queue loop has fully exited, so we sit on an update_slots() boundary where prompt.tokens ==
    // KV length for both prefill and generation (handle_last_sampled_token pushes the sampled
    // token and llama_decode writes its KV within one update_slots; the next, unprocessed token
    // is staged in slot.sampled, outside both prompt.tokens and the KV). A mid-prefill snapshot of
    // a long prompt is thus coherent AND the highest-value thing to keep — a re-run extends it and
    // skips the reprefill (both attention and recurrent). auto_save_slot_if_useful's own dedup +
    // LRU bound the only residual (a recurrent mid-generation snapshot a shorter re-request can't
    // rewind into — a safe, evictable write).
    void auto_save_slots_at_shutdown() {
        if (!auto_cache_enabled()) {
            return; // off by default
        }
        if (sleeping) {
            return; // sleep entry destroy()'d ctx_tgt; the warm KV is already gone
        }
        for (auto & slot : slots) {
            auto_save_slot_if_useful(slot);
        }
    }

    // AUTO-SAVE (idle-delay): the two other save sites (get_available_slot reclaim, shutdown) only
    // fire on next-task-arrival or terminate, so a lone request's warm KV stays crash-volatile and
    // invisible to peer instances until more traffic lands. This closes that window to <=N seconds:
    // once a slot has been idle for slot_save_idle_seconds it is flushed like any other site (v2 for
    // media), on the main-loop thread, off the request hot path. Driven by the queue's timed idle
    // wait (auto_idle_next_deadline bounds the wait; auto_idle_flush runs the due flushes), so there
    // is no busy poll and it works with sleeping disabled.
    bool auto_idle_flush_enabled() const {
        return auto_cache_enabled() && params_base.slot_save_idle_seconds >= 0;
    }

    // Absolute ggml_time_ms() deadline of the earliest slot due for an idle flush, or -1 if none is
    // pending. Called by the queue loop to bound its idle wait. A slot with no prior task (never ran)
    // or already flushed for its current idle period contributes nothing.
    int64_t auto_idle_next_deadline() {
        if (!auto_idle_flush_enabled()) {
            return -1;
        }
        const int64_t idle_ms = (int64_t) params_base.slot_save_idle_seconds * 1000;
        int64_t earliest = -1;
        for (const auto & slot : slots) {
            if (slot.is_processing() || slot.auto_idle_flushed || !slot.task_prev || slot.t_last_used < 0) {
                continue;
            }
            const int64_t deadline = slot.t_last_used / 1000 + idle_ms; // t_last_used is microseconds
            if (earliest < 0 || deadline < earliest) {
                earliest = deadline;
            }
        }
        return earliest;
    }

    // Flush ONE idle slot whose idle deadline has passed, then return. Runs on the main-loop thread
    // from the queue's idle wait (no task in flight, so all slots are quiescent). Flushing a single
    // slot per wakeup keeps a request that lands mid-flush from stalling behind more than one
    // (potentially multi-GB) write: the queue loop re-checks for queued tasks between wakeups, and
    // any remaining due slots are flushed on immediately-following wakeups (their deadline has already
    // passed, so the wait returns at once). auto_save_slot_if_useful carries every correctness gate
    // and its dedup makes a repeat flush free.
    void auto_idle_flush() {
        if (!auto_idle_flush_enabled()) {
            return;
        }
        const int64_t now_ms  = ggml_time_ms();
        const int64_t idle_ms = (int64_t) params_base.slot_save_idle_seconds * 1000;
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.auto_idle_flushed || !slot.task_prev || slot.t_last_used < 0) {
                continue;
            }
            if (now_ms - slot.t_last_used / 1000 < idle_ms) {
                continue; // not idle long enough yet
            }
            auto_save_slot_if_useful(slot);
            slot.auto_idle_flushed = true; // one attempt per idle period; a reclaim/next task re-arms it
            return;                        // at most one flush per wakeup, then back to service tasks
        }
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

#if defined(_WIN32)
        server_wddm_logged_first_target_pp.store(false, std::memory_order_release);
        server_wddm_logged_first_spec_pp.store(false, std::memory_order_release);
        server_wddm_logged_first_target_tg.store(false, std::memory_order_release);
        server_wddm_logged_first_spec_tg.store(false, std::memory_order_release);
        server_wddm_logged_first_draft_gen.store(false, std::memory_order_release);
        server_known_device.store(0, std::memory_order_release);
        server_cuda_host_compute.store(0, std::memory_order_release);
        if (!is_resume) {
            server_log_wddm_process_memory("pre-target", 0, 0);
        }
#endif

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;
        size_t projected_extra_gpu_required  = 0;
        size_t projected_extra_host_required = 0;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool spec_eagle3 = std::find(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) != params_base.speculative.types.end();
        const bool spec_dflash = std::find(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end();
        const bool spec_dspark = std::find(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage, also read by --moe-cache-fit as its margin
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && (params_base.fit_params || params_base.moe_cache_fit) && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;

                    if (dev == nullptr) {
                        continue;
                    }

                    const auto dev_type = ggml_backend_dev_type(dev);
                    const bool is_gpu_dev = dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU;
                    if (is_gpu_dev) {
                        projected_extra_gpu_required += size;
                    } else {
                        projected_extra_host_required += size;
                    }
                }
                SRV_INF("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                if (params_base.fit_params) {
                    GGML_ASSERT(!params_base.fit_params_target.empty());
                    for (auto & [dev, size] : mmproj_mem) {
                        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                            if (ggml_backend_dev_get(i) == dev) {
                                if (i < params_base.fit_params_target.size()) {
                                    SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                    params_base.fit_params_target[i] += size;
                                }
                                break;
                            }
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;
        // optionally reserve / estimate memory for the draft or MTP context.
        // Keep the estimate active even with --fit off so the server still reports
        // the projected full memory footprint, while only the fit target update
        // remains conditional on fit_params.
        if (has_spec) {
                bool measure_model_bytes = has_draft;

                common_params params_dft = common_base_params_to_speculative(params_base);

                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }

                cparams_dft.n_rs_seq = 0;

                std::vector<ggml_backend_dev_t> devs;
                uint32_t hp_ngl = 0;
                uint32_t hp_nsk = 0;
                uint32_t hp_nct = 0;
                uint32_t hp_nex = 0;
                try {
                    std::map<ggml_backend_dev_t, size_t> probe_gpu_baseline_bytes;

                    auto measure_draft_memory = [&](const llama_context_params & cparams_probe) {
                        return common_get_device_memory_data(
                            { params_dft.model.path }, &mparams_dft, &cparams_probe,
                            devs, hp_ngl, hp_nsk, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);
                    };

                    common_device_memory_data_vec dmd;
                    bool fitted_by_primary_probe = true;
                    try {
                        dmd = measure_draft_memory(cparams_dft);
                    } catch (const std::exception &) {
                        const bool needs_ctx_other_retry =
                            has_draft &&
                            (spec_mtp || spec_eagle3 || spec_dflash || spec_dspark) &&
                            cparams_dft.ctx_other == nullptr;

                        if (!needs_ctx_other_retry) {
                            throw;
                        }

                        // Some sidecar draft models need a valid target context to share
                        // tensors even during the temporary VRAM probe. Build a transient
                        // target context so their memory requirement remains accounted for.
                        SRV_INF("%s\n", "[spec] retrying draft model memory measurement with temporary ctx_other");

                        auto mparams_tgt_probe = common_model_params_to_llama(params_base);
                        mparams_tgt_probe.no_alloc  = true;
                        mparams_tgt_probe.load_mode = LLAMA_LOAD_MODE_NONE;

                        auto cparams_tgt_probe = common_context_params_to_llama(params_base);
                        cparams_tgt_probe.n_rs_seq = 0;

                        auto capture_gpu_free = []() {
                            std::map<ggml_backend_dev_t, size_t> ret;
                            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                                const auto dev_type = ggml_backend_dev_type(dev);
                                if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                                    continue;
                                }

                                size_t free = 0;
                                size_t total = 0;
                                ggml_backend_dev_memory(dev, &free, &total);
                                ret[dev] = free;
                            }
                            return ret;
                        };

                        const auto gpu_free_before_tgt_probe = capture_gpu_free();
                        llama_model_ptr model_tgt_probe;
                        llama_context_ptr ctx_tgt_probe;
                        {
                            // This temporary target exists only to satisfy ctx_other while
                            // sizing Gemma assistant drafts. Keep probe-only loader chatter
                            // out of the server log, but still allow real errors through.
                            scoped_llama_log_filter quiet_probe_logs;

                            model_tgt_probe.reset(llama_model_load_from_file(
                                params_base.model.path.c_str(), mparams_tgt_probe));
                            if (model_tgt_probe == nullptr) {
                                throw std::runtime_error("failed to load temporary target model for draft fit probe");
                            }

                            ctx_tgt_probe.reset(llama_init_from_model(
                                model_tgt_probe.get(), cparams_tgt_probe));
                            if (ctx_tgt_probe == nullptr) {
                                throw std::runtime_error("failed to create temporary target context for draft fit probe");
                            }

                            const auto gpu_free_after_tgt_probe = capture_gpu_free();
                            for (const auto & [dev, free_before] : gpu_free_before_tgt_probe) {
                                auto it_after = gpu_free_after_tgt_probe.find(dev);
                                if (it_after == gpu_free_after_tgt_probe.end()) {
                                    continue;
                                }

                                if (free_before > it_after->second) {
                                    probe_gpu_baseline_bytes[dev] = free_before - it_after->second;
                                }
                            }
                        }

                        auto cparams_dft_retry = cparams_dft;
                        cparams_dft_retry.ctx_other = ctx_tgt_probe.get();
                        fitted_by_primary_probe = false;
                        dmd = measure_draft_memory(cparams_dft_retry);
                    }

                    size_t total_accounted = 0;
                    size_t total_gpu_used  = 0;
                    size_t total_host_used = (measure_model_bytes ? dmd.back().model : 0) + dmd.back().context + dmd.back().compute;

                    std::vector<ggml_backend_dev_t> tgt_devices = params.devices;

                    if (tgt_devices.empty()) {
                        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                            tgt_devices.push_back(ggml_backend_dev_get(i));
                        }
                    }

                    for (size_t j = 0; j < devs.size(); ++j) {
                        const size_t accounted_bytes = (measure_model_bytes ? dmd[j].model : 0) + dmd[j].context + dmd[j].compute;
                        size_t gpu_used_bytes = dmd[j].total >= dmd[j].free ? dmd[j].total - dmd[j].free : accounted_bytes;

                        auto it_probe = probe_gpu_baseline_bytes.find(devs[j]);
                        if (it_probe != probe_gpu_baseline_bytes.end()) {
                            gpu_used_bytes = gpu_used_bytes > it_probe->second ? gpu_used_bytes - it_probe->second : 0;
                        }

                        total_accounted += accounted_bytes;
                        total_gpu_used  += gpu_used_bytes;

                        if (params_base.fit_params && !is_resume) {
                            GGML_ASSERT(!params_base.fit_params_target.empty());
                            for (size_t i = 0; i < tgt_devices.size(); i++) {
                                if (tgt_devices[i] == devs[j]) {
                                    // Reserve the full device footprint seen by the backend,
                                    // not just the accounted model/context/compute buckets.
                                    // This keeps --fit aligned with real VRAM pressure when
                                    // CUDA/WDDM overhead lands outside the tracked buckets.
                                    SRV_DBG("[spec] measured %.2f MiB GPU use on %s (accounted %.2f MiB), reserving unaccounted margin\n",
                                            gpu_used_bytes / (1024.0 * 1024.0),
                                            ggml_backend_dev_name(devs[j]),
                                            accounted_bytes / (1024.0 * 1024.0));
                                    const size_t reserved = fitted_by_primary_probe ? accounted_bytes : 0;
                                    params_base.fit_params_target[i] += gpu_used_bytes > reserved ? gpu_used_bytes - reserved : 0;
                                    break;
                                }
                            }
                        }
                    }
                    projected_extra_gpu_required  += total_gpu_used;
                    projected_extra_host_required += total_host_used;

                    SRV_INF("[spec] estimated accounted memory usage of %s is %.2f MiB\n",
                            has_draft ? "draft model" : "MTP context",
                            total_accounted / (1024.0 * 1024.0));
                    SRV_INF("[spec] estimated total GPU memory usage of %s is %.2f MiB (host excluded)\n",
                            has_draft ? "draft model" : "MTP context",
                            total_gpu_used / (1024.0 * 1024.0));
                } catch (const std::exception & e) {
                    SRV_WRN("[spec] failed to measure %s memory: %s\n",
                            has_draft ? "draft model" : "MTP context", e.what());
                }
        }

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        {
            try {
                auto mparams_probe = common_model_params_to_llama(params_base);
                auto cparams_probe = common_context_params_to_llama(params_base);

                std::vector<ggml_backend_dev_t> devs_probe;
                uint32_t hp_ngl_probe = 0;
                uint32_t hp_nsk_probe = 0;
                uint32_t hp_nct_probe = 0;
                uint32_t hp_nex_probe = 0;

                const auto dmd_probe = common_get_device_memory_data(
                    { params_base.model.path },
                    &mparams_probe,
                    &cparams_probe,
                    devs_probe,
                    hp_ngl_probe,
                    hp_nsk_probe,
                    hp_nct_probe,
                    hp_nex_probe,
                    GGML_LOG_LEVEL_ERROR);

                SRV_INF("%s", "memory breakdown [MiB] | total    free    self   model   context   compute    unaccounted |\n");

                size_t total_gpu_required  = 0;
                size_t total_host_required = 0;
                for (size_t i = 0; i < devs_probe.size(); ++i) {
                    const auto & dmd = dmd_probe[i];
                    const size_t self = dmd.model + dmd.context + dmd.compute;
                    const int64_t unaccounted = dmd.total - dmd.free - static_cast<int64_t>(self);

                    total_gpu_required += self;

                    SRV_INF("  - %s | %6" PRId64 " = %6" PRId64 " + (%6zu = %6zu + %7zu + %7zu) + %11" PRId64 "\n",
                            ggml_backend_dev_name(devs_probe[i]),
                            dmd.total / (1024 * 1024),
                            dmd.free / (1024 * 1024),
                            self / (1024 * 1024),
                            dmd.model / (1024 * 1024),
                            dmd.context / (1024 * 1024),
                            dmd.compute / (1024 * 1024),
                            unaccounted / (1024 * 1024));
                }

                {
                    const auto & dmd_host = dmd_probe.back();
                    const size_t self = dmd_host.model + dmd_host.context + dmd_host.compute;
                    total_host_required += self;

                    SRV_INF("  - Host  |                  %6zu = %6zu + %7zu + %7zu\n",
                            self / (1024 * 1024),
                            dmd_host.model / (1024 * 1024),
                            dmd_host.context / (1024 * 1024),
                            dmd_host.compute / (1024 * 1024));
                }

                total_gpu_required  += projected_extra_gpu_required;
                total_host_required += projected_extra_host_required;

                // Match Task Manager's K (KiB) unit while retaining MiB for CLI readability.
                SRV_INF("estimated known llama buffers use %.0f K (%.2f MiB) of device memory (excludes CUDA/WDDM overhead)\n",
                        total_gpu_required / 1024.0,
                        total_gpu_required / (1024.0 * 1024.0));
                SRV_INF("estimated known llama buffers use %.0f K (%.2f MiB) of host memory\n",
                        total_host_required / 1024.0,
                        total_host_required / (1024.0 * 1024.0));
            } catch (const std::exception & e) {
                SRV_WRN("failed to estimate loaded server state memory requirement: %s\n", e.what());
            }
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

#if defined(_WIN32)
        server_log_runtime_memory_usage("after-target", ctx_tgt, nullptr);
#endif

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());
            if (!mmproj_header_fingerprint(mmproj_path, fp_mmproj)) {
                SRV_ERR("failed to fingerprint multimodal projector, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("multimodal projector fingerprint: %016" PRIx64 "\n", fp_mmproj);

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;
        slot_cache_key_similarity = params_base.slot_cache_key_similarity;
        slot_cache_key_min_prefix = std::max<int32_t>(0, params_base.slot_cache_key_min_prefix);

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
        }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

#if defined(_WIN32)
        server_log_runtime_memory_usage("after-draft-init", ctx_tgt, ctx_dft);
        if (ggml_moe_cache.set_memory_report_callback) {
            ggml_moe_cache.set_memory_report_callback(server_log_wddm_memory_report);
        }
#endif

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            // TODO: test the memory with a bounded rollback (RS), then enable it
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                queue_tasks.pop_deferred_tasks(id_slot);
#if defined(_WIN32)
                const auto now = std::chrono::steady_clock::now();
                if (!params_base.embedding || last_embedding_memory_log == std::chrono::steady_clock::time_point{} ||
                        now - last_embedding_memory_log >= std::chrono::seconds(1)) {
                    server_log_runtime_memory_usage("after-request", ctx_tgt, ctx_dft);
                    last_embedding_memory_log = now;
                }
#endif
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);

            if (!params_base.cache_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_disk_max_size_mib < 0 ? 0 : params_base.cache_disk_max_size_mib);

                SRV_WRN("%s", "--cache-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_disk_path.empty()) {
                SRV_WRN("%s", "--cache-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        // AUTO disk prompt/KV cache (invariant 1): compute the model fingerprint and build the
        // longest-prefix index ONCE, header-only — but ONLY when the feature is enabled. When OFF
        // this is a single boolean test and nothing else (no fingerprint, no scan, no allocation).
        if (auto_cache_enabled()) {
            cur_fp = auto_compute_fingerprint();
            auto_index_scan();
            if (params_base.slot_save_incremental && !llama_state_seq_can_restore_range(ctx_tgt)) {
                SRV_INF("%s\n", "auto disk prompt cache: memory backend does not support incremental KV snapshots; saving whole states");
            }
            SRV_INF("auto disk prompt cache enabled: indexed %zu exact prefixes and %zu block boundaries from %s (block=%d)\n",
                    auto_idx.by_prefix.size(), auto_idx.by_boundary.size(),
                    params_base.slot_save_path.c_str(), params_base.slot_save_block);
        }

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });
        queue_tasks.on_idle_flush(
            [this]() { return auto_idle_next_deadline(); },
            [this]() { auto_idle_flush(); });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // reasoning effort metadata must reflect the template (never the model
            // name): resolve the published default here, once per load, so it stays
            // stable across sleeping/resuming. An explicit default must be a level the
            // template actually branches on; without one, "high" wins when supported,
            // otherwise a random supported level. Empty template set: publish nothing.
            if (chat_templates) {
                const auto tpl_levels = common_reasoning_effort_from_template(
                    common_chat_templates_source(chat_templates.get(), ""));
                std::string def = params_base.reasoning_effort_default;
                if (!def.empty()) {
                    if (std::find(tpl_levels.begin(), tpl_levels.end(), def) == tpl_levels.end()) {
                        std::string have;
                        for (const auto & t : tpl_levels) {
                            have += have.empty() ? t : ", " + t;
                        }
                        SRV_ERR("reasoning effort default '%s' is not supported by the chat template (template supports: %s)\n",
                            def.c_str(), have.empty() ? "<none>" : have.c_str());
                        return false;
                    }
                } else if (!tpl_levels.empty()) {
                    if (std::find(tpl_levels.begin(), tpl_levels.end(), "high") != tpl_levels.end()) {
                        def = "high";
                    } else {
                        static std::mt19937 rng{ std::random_device{}() };
                        def = tpl_levels[rng() % tpl_levels.size()];
                    }
                    SRV_INF("reasoning effort default not set, using '%s'\n", def.c_str());
                }
                params_base.reasoning_effort_default = def;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cache_key(const std::string & cache_key) {
        if (cache_key.empty()) {
            return nullptr;
        }

        auto it = cache_key_slots.find(cache_key);
        if (it == cache_key_slots.end()) {
            return nullptr;
        }

        server_slot * slot = get_slot_by_id(it->second);
        if (slot == nullptr) {
            cache_key_slots.erase(it);
            return nullptr;
        }

        if (slot->prompt.tokens.empty()) {
            SLT_INF(*slot, "ignoring cache_key slot with empty prompt, key = %s\n", cache_key.c_str());
            cache_key_slots.erase(it);
            return nullptr;
        }

        if (slot->is_processing()) {
            SLT_INF(*slot, "ignoring busy cache_key slot, key = %s\n", cache_key.c_str());
            return nullptr;
        }

        return slot;
    }

    bool cache_key_slot_has_enough_similarity(const server_slot & slot, const server_task & task) const {
        if (slot.prompt.tokens.empty() || task.tokens.empty()) {
            SLT_INF(slot, "ignoring cache_key slot with empty prompt or task, key = %s\n", task.cache_key.c_str());
            return false;
        }

        const size_t n_common = slot.prompt.tokens.get_common_prefix(task.tokens);
        const float  sim_cur  = float(n_common) / task.tokens.size();
        const bool enough_prefix = n_common >= slot_cache_key_min_prefix;
        const bool enough_similarity = slot_cache_key_similarity <= 0.0f || sim_cur >= slot_cache_key_similarity;
        if (enough_prefix && enough_similarity) {
            SLT_INF(slot, "selected slot by cache_key, sim = %.3f (>= %.3f thold), common = %zu (>= %zu), key = %s\n",
                    sim_cur, slot_cache_key_similarity, n_common, slot_cache_key_min_prefix, task.cache_key.c_str());
            return true;
        }

        SLT_INF(slot, "ignoring cache_key slot, sim = %.3f (< %.3f thold) or common = %zu (< %zu), key = %s\n",
                sim_cur, slot_cache_key_similarity, n_common, slot_cache_key_min_prefix, task.cache_key.c_str());
        return false;
    }

    void clear_cache_keys_for_slot(int id_slot) {
        for (auto it = cache_key_slots.begin(); it != cache_key_slots.end(); ) {
            if (it->second == id_slot) {
                it = cache_key_slots.erase(it);
            } else {
                ++it;
            }
        }
    }

    void bind_cache_key_to_slot(const std::string & cache_key, int id_slot) {
        clear_cache_keys_for_slot(id_slot);

        if (!cache_key.empty()) {
            cache_key_slots[cache_key] = id_slot;
        }
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

            res.push_back(info);
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                if (auto_cache_enabled()) {
                    auto_save_slot_if_useful(slot);
                }
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const auto lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        slot.logits_last.clear();
        slot.logits_last_n_tokens = -1;

        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.auto_disk_checkpoint_published = false;
        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        bind_cache_key_to_slot(slot.task->cache_key, slot.id);

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();
        const std::string generated_output = slot.generated.text;

        // raw model output log, pairs with the --log-prompts-dir intake files
        if (!params_base.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params_base.path_prompts_log_dir) / string_format("%012" PRId64 "-gen.txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << generated_output;
            }
        }

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        debug_log_generated_output_console(params_base, slot, generated_output);
        debug_log_generated_output_jsonl(params_base, slot, generated_output);

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    bool create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        // Restoring a saved slot may arrive here even when retention is disabled.
        if (params_base.n_ctx_checkpoints <= 0) {
            return false;
        }

        // Manual SLOT_RESTORE runs on an idle slot, which has no active task.
        const int id_task = slot.task ? slot.task->id : -1;
        const int64_t n_tokens = slot.prompt.n_tokens() - n_tokens_cur;

        // A disk restore recreates a RAM checkpoint at its exact resume position. Do not retain a
        // second copy when the next scheduled checkpoint resolves to that same KV state.
        for (const auto & checkpoint : slot.prompt.checkpoints) {
            if (checkpoint->n_tokens == n_tokens &&
                checkpoint->pos_min == pos_min && checkpoint->pos_max == pos_max) {
                SLT_TRC(slot,
                        "skipping duplicate context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ")\n",
                        pos_min, pos_max, n_tokens);
                return false;
            }
        }

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // Make room using a retention policy instead of plain FIFO:
            // keep anchor checkpoints spread across the prompt and thin the
            // densest middle region first.
            auto it_rm = server_select_checkpoint_to_evict(slot, slot.prompt.checkpoints);
            GGML_ASSERT(it_rm != slot.prompt.checkpoints.end());

            const auto & cur = **it_rm;
            const std::string roles = server_checkpoint_roles(slot, slot.prompt.checkpoints, it_rm);

            SLT_WRN(slot,
                    "erasing context checkpoint due to --ctx-checkpoints=%d retention policy"
                    " (roles = %s, pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    params_base.n_ctx_checkpoints, roles.c_str(), cur.pos_min, cur.pos_max,
                    cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(it_rm);
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(n_tokens, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        const std::string text = slot.task
            ? checkpoint_text_preview(slot.task->tokens, (size_t) n_tokens)
            : "<no active task>";
        SLT_INF(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64
                ", size = %.3f MiB, text=\"%s\")\n",
                (int) slot.prompt.checkpoints.size() + 1, params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024, text.c_str());
        slot.prompt.checkpoints.push_back(std::move(ckpt));
        return true;
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    int key_slot = -1;
                    if (task.id_slot == -1 && !task.cache_key.empty()) {
                        const auto * keyed = get_slot_by_cache_key(task.cache_key);
                        if (keyed && cache_key_slot_has_enough_similarity(*keyed, task)) {
                            key_slot = keyed->id;
                        }
                    }
                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get(), key_slot);

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.replacing && auto_cache_enabled() && !params_base.cache_idle_slots) {
                        auto_save_slot_if_useful(*slot);
                    }
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    const size_t token_count = slot->prompt.tokens.size();
                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }
                    // persist this slot's last-token logits as a sidecar (FULL/recurrent
                    // only). Best-effort — a missing/failed sidecar simply disables the regenerate
                    // fast-path for this snapshot. NOT folded into res->n_bytes (that contract stays
                    // "state-file bytes only").
                    //
                    // CRITICAL consistency guard: only write the sidecar when the captured logits
                    // provably belong to the EXACT state being saved, i.e. logits_last_n_tokens ==
                    // token_count. This blocks every stale-logits path (restore-then-save with no
                    // intervening decode; a spec-decode step that skipped the capture; a distribution
                    // left over from a prior task on this slot object) from persisting a sidecar that
                    // does not match the saved state — which would otherwise emit a wrong first token
                    // on a later regenerate with nothing to catch it.
                    if (nwrite > 0 && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
                        if (slot->logits_last_n_tokens == (int32_t) token_count && !slot->logits_last.empty()) {
                            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                            const size_t nwrite_logits =
                                slot_logits_write(filepath, slot->logits_last, nv, (uint32_t) token_count);
                            if (nwrite_logits == 0) {
                                SLT_WRN(*slot, "%s", "failed to write logits sidecar; regenerate fast-path disabled for this snapshot\n");
                            }
                        } else {
                            SLT_DBG(*slot, "no matching captured logits for this state (stamp=%d, token_count=%zu); sidecar omitted\n",
                                    slot->logits_last_n_tokens, token_count);
                        }
                    }

                    // enforce the bounded slot-save store (LRU by mtime). If this single
                    // snapshot exceeds the byte cap, reject the save instead of evicting everything.
                    // Eviction is opt-in: it runs ONLY when --slot-save-auto owns this directory as a
                    // server-managed cache. A plain manual --slot-save-path save never deletes files.
                    if (nwrite > 0 && auto_cache_enabled() &&
                        (params_base.slot_save_max_count > 0 || params_base.slot_save_max_bytes > 0)) {
                        bool oversized = false;
                        slot_save_enforce_limits(params_base.slot_save_path,
                                                 params_base.slot_save_max_count,
                                                 params_base.slot_save_max_bytes,
                                                 filepath, oversized);
                        if (oversized) {
                            send_error(task,
                                       "slot snapshot exceeds --slot-save-max-mb; save rejected",
                                       ERROR_TYPE_INVALID_REQUEST);
                            break;
                    }
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    // Shared restore body (also used by the transparent auto-restore path): loads the
                    // state file into seq slot->id, sets just_restored + restored_logits, rebuilds the
                    // FULL-model checkpoint. On a load failure the slot seq is cleared and we error.
                    size_t token_count = 0;
                    size_t nread = 0;
                    if (!do_slot_restore(*slot, { filepath }, &token_count, &nread)) {
                        send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    // Called on the inference thread, outside any yielded compute. The
    // rendered view stays intact for post_decode (its result indices matter).
    // Only discard unsubmitted rows of a cancelled independent sequence.
    void cancel_decode_slots(int32_t first_unsubmitted) {
        if (spec) {
            // Unverified drafts and their indices have separate rollback rules.
            return;
        }

        const auto cancelled = queue_tasks.take_decode_cancellations([this](int id) {
            for (const auto & slot : slots) {
                if (!slot.is_processing() || slot.task->id != id || slot.task->is_parent() ||
                    slot.task->is_child() || slot.audio_stream || slot.rt || slot.task->n_tokens_shared != 0) {
                    continue;
                }
                switch (slot.task->type) {
                    case SERVER_TASK_TYPE_COMPLETION:
                    case SERVER_TASK_TYPE_EMBEDDING:
                    case SERVER_TASK_TYPE_RERANK:
                    case SERVER_TASK_TYPE_DECISION:
                        return true;
                    default:
                        return false;
                }
            }
            return false;
        });
        if (cancelled.empty()) {
            return;
        }

        // llama_process can return after queuing work, especially for a
        // prompt-only view. The KV must not be modified until that work ends.
        llama_synchronize(ctx_tgt);
        std::unordered_set<int32_t> dropped;
        for (auto & slot : slots) {
            if (!slot.is_processing() || !cancelled.count(slot.task->id)) {
                continue;
            }
            SLT_DBG(slot, "%s", "cancellation applied before output/next decode\n");
            dropped.insert(slot.id);
            // pre_decode may already have staged more prompt tokens than were
            // computed. Never retain their logical prompt or private logits.
            if (!slot.task->is_stateless()) {
                slot.prompt_clear();
            }
            slot.release();
        }

        if (first_unsubmitted == batch.size()) {
            return;
        }

        std::vector<int32_t> remap(batch.size() - first_unsubmitted, -1);
        int32_t write = first_unsubmitted;
        for (int32_t read = first_unsubmitted; read < batch.size(); ++read) {
            if (dropped.count(batch.tokens[read].id_slot)) {
                continue;
            }
            remap[read - first_unsubmitted] = write;
            if (write != read) {
                batch.tokens[write] = batch.tokens[read];
            }
            ++write;
        }
        // Embedded rows, if any, still refer to the unchanged backing vector.
        batch.tokens.resize(write);
        for (auto & slot : slots) {
            if (slot.is_processing() && slot.i_batch >= first_unsubmitted) {
                const auto old = size_t(slot.i_batch - first_unsubmitted);
                GGML_ASSERT(old < remap.size() && remap[old] >= 0);
                slot.i_batch = remap[old];
            }
        }
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            cancel_decode_slots(off);
            if (off >= batch.size()) {
                break;
            }
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                cancel_decode_slots(off_next);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
#if defined(_WIN32)
            if (!server_wddm_logged_first_draft_gen.load(std::memory_order_relaxed) &&
                   !server_wddm_logged_first_draft_gen.exchange(true, std::memory_order_acq_rel)) {
                server_log_runtime_memory_usage("after-first-draft-generate", ctx_tgt, ctx_dft);
            }
#endif
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();
            slot.n_draft_total       += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
        int32_t prompt_slots_batched = 0;
        int32_t prompt_tokens_batched = 0;

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // The preceding decode has completed, so the resident KV now represents exactly
                    // [0, ctx_save_pos). Publish the shared base before adding any suffix tokens.
                    if (slot.state == SLOT_STATE_PROCESSING_PROMPT &&
                        slot.ctx_save_pos > 0 && slot.prompt.n_tokens() == slot.ctx_save_pos) {
                        auto_save_slot_if_useful(slot);
                        slot.ctx_save_pos = -1;
                    }

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.t_start_process_prompt = ggml_time_us();
                        slot.t_start_generation     = 0;
                        slot.stats.update_prompt_start();

                        // Persist the shared-context boundary on the slot. Later checkpoint work must
                        // not depend on server_task still being alive after a request has completed.
                        slot.prompt.n_system = slot.task->params.message_spans.first_user_message_pos();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // ===== AUTO-RESTORE: cold/cross-process KV reuse from disk (opt-in) ===                                // If the in-memory match (n_past) is POOR and the disk index holds a snapshot
                                // whose persisted tokens are a verified, fingerprint-matching, longer prefix of
                                // this request, restore it INTO the slot and RECOMPUTE n_past so all downstream
                                // machinery runs unchanged — agnostic to HOW the tokens arrived. Gated on the
                                // PER-REQUEST has_media() (not the server-wide has_mtmd) so an --mmproj server
                                // still caches its text-only turns: a no-media prompt has no NULL placeholders,
                                // so get_text_tokens() equals the full token-id prefix and does not trip the
                                // get_tokens() GGML_ASSERT(!has_mtmd); a turn carrying an image (and every turn
                                // after it) is skipped. auto_restore_into_slot byte-verifies tokens + fingerprint
                                // and falls back to a normal prefill on any mismatch/failure (invariants 2/3/4).
                                if (auto_cache_enabled()
                                        && slot.task->need_sampling()        // generative only (not embed/rerank)
                                        && slot.alora_invocation_start <= 0      // aLoRA caching bound (mirror below)
                                        && are_lora_equal(slot.lora, params_base.lora_adapters)) { // fp captures global LoRA (invariant 3)
                                    std::vector<server_media_record> req_media;
                                    try {
                                        req_media = input_tokens.extract_media_records();
                                    } catch (const std::exception & e) {
                                        SLT_WRN(slot, "auto-restore: skipped request with unverifiable media, %s\n", e.what());
                                    }
                                    // Try candidates best-first (longest usable snapshot first). Each
                                    // rejected candidate costs only a small .meta read + byte-compare; the
                                    // multi-GB state loads only once a candidate passes its gates. This
                                    // fall-through lets a corrupt or colliding longer snapshot yield to the
                                    // next shorter exact prefix without opening unrelated cache files.
                                    int n_keep_ram = usable_ram_prefix_for_disk(slot, n_past);
                                    const auto disk_candidates = auto_index_lookup(input_tokens.get_cell_tokens(), req_media);
                                    SLT_INF(slot, "auto-restore: RAM raw prefix=%d, usable prefix=%d, disk candidates=%zu\n",
                                            n_past, n_keep_ram, disk_candidates.size());

                                    for (const auto & cand : disk_candidates) {
                                        // Keep an already-resident exact prefix instead of risking it on a disk probe.
                                        if (n_keep_ram > 0 && n_keep_ram >= (int) slot.prompt.tokens.size()) {
                                            SLT_INF(slot,
                                                    "auto-restore: disk candidate skipped (resident RAM prefix %d has no rollback checkpoint)\n",
                                                    n_keep_ram);
                                            break;
                                        }

                                        const auto result = auto_restore_into_slot(slot, cand, input_tokens, n_keep_ram);
                                        if (result == auto_restore_result::loaded) {
                                            n_past = slot.prompt.tokens.get_common_prefix(input_tokens);
                                            break;
                                        }
                                        if (result == auto_restore_result::slot_lost) {
                                            // PARTIAL_ONLY checkpoints assume the original global KV is still live.
                                            // It is gone. Try the next candidate from empty RAM, or prefill cold.
                                            n_past = 0;
                                            n_keep_ram = 0;
                                        }
                                    }
                                }
                                // ===== end AUTO-RESTORE =====================================================
                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !slot.shares_cells;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            // Prune by the actual divergence boundary, not the older checkpoint restored below.
                            const llama_pos pos_diverge = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // ===== restore-continue (regenerate fast-path) ==============================
                            // A just-restored FULL/recurrent slot receiving the EXACT restored tokens (no
                            // suffix) cannot rewind its memory: the normal path would re-decode into the
                            // already-occupied sequence and crash (the pure-recurrent gate at the relaxed
                            // checkpoint predicate below is FALSE for this case, so just_restored would never
                            // be consumed and [TAG_PROMPT_LOGITS] would decrement n_past and re-decode into
                            // the occupied sequence). Detect that case here, BEFORE the n_past>0 guard, and:
                            //   - if we have the saved next-token logits: emit the first token with NO decode,
                            //     keeping the full restored state, then continue normal autoregression;
                            //   - otherwise: fall back to a SAFE clear-then-reprefill (never crash).
                            // Gated so it is unreachable for non-recurrent models, with-suffix requests,
                            // non-generative slots, and multimodal (already excluded by check_no_mtmd at
                            // save/restore). With-suffix restore reuse is left entirely to the unchanged
                            // relaxed-predicate path below.
                            // NOTE: cache_prompt==false sets n_past=0 above, so this gate (which
                            // requires n_past == task->n_tokens()) is naturally not entered for a
                            // no-cache request; that case safely takes the normal full-clear +
                            // reprefill path (common_context_seq_rm at [p0,-1) empties the restored
                            // sequence first), so regenerate degrades to a cold reprefill, never a crash.
                            // No `n_past < n_ctx` clause: the fast path emits with NO decode so it
                            // needs no free context slot; a full-n_ctx no-suffix restore is handled
                            // here rather than falling through to a zero-token-added crash window.
                            if (slot.just_restored &&
                                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                                slot.task->need_sampling() &&
                                slot.alora_invocation_start <= 0 &&
                                n_past == slot.task->n_tokens() &&
                                n_past == (int) slot.prompt.n_tokens()) {

                                slot.just_restored = false; // one-shot consume (this path owns it)

                                // Pre-sampling probabilities come from raw target logits at a decode
                                // index. The saved sidecar cannot reproduce that contract, so use the
                                // normal reprefill path in that case.
                                const bool requires_prefill_for_probs =
                                    slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs;

                                if (!slot.restored_logits.empty() && !requires_prefill_for_probs) {
                                    // --- fast path: emit first token from saved logits, no decode ---
                                    slot.n_prompt_tokens_cache     = n_past; // entire prompt "reused"
                                    slot.n_prompt_tokens_processed = 0;      // prompt_n = 0 => observable reuse signal
                                    slot.stats.n_prompt_cached     = n_past;
                                    slot.stats.n_prompt_processed  = 0;
                                    metrics.add_prompt_cached(n_past);

                                    // prime the sampler over the full restored prompt (penalties/grammar
                                    // history), exactly as the normal DONE_PROMPT transition (init_sampler) would.
                                    slot.n_decoded = 0;
                                    slot.init_sampler();

                                    slot.state   = SLOT_STATE_GENERATING;
                                    slot.i_batch = -1;

                                    // rebuild the (cold, unsaved) draft context for the restored prompt,
                                    // mirroring the normal prompt-done transition.
                                    if (slot.can_speculate()) {
                                        common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                                    }

                                    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                                    const llama_token id = common_sampler_sample_from_logits(
                                            slot.smpl.get(), slot.restored_logits.data(), nv, /*grammar_first=*/false);
                                    slot.restored_logits.clear(); // consumed

                                    common_sampler_accept(slot.smpl.get(), id, true);

                                    // mirror the generation accounting from the normal sample path
                                    const int64_t t_current = ggml_time_us();
                                    slot.stats.n_gen += 1;
                                    slot.t_start_generation  = t_current;
                                    slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                                    metrics.on_prompt_eval(slot);
                                    slot.t_token_generation  = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

                                    if (slot.task->params.stream) {
                                        // mirror the normal prompt-start streaming signal exactly so a
                                        // return_progress client still gets its initial 0% progress event
                                        if (slot.task->params.return_progress) {
                                            send_partial_response(slot, {}, true);
                                        } else {
                                            // signal HTTP to send the headers (200 status)
                                            send_partial_response(slot, {}, false, true);
                                        }
                                    }

                                    completion_token_output result;
                                    result.tok  = id;
                                    // inline of the accept_special_token lambda (defined later in this method,
                                    // out of scope here): keep special tokens iff the server allows specials
                                    // or the request explicitly preserves this token.
                                    const bool keep_special =
                                        params_base.special ||
                                        slot.task->params.sampling.preserved_tokens.find(result.tok) !=
                                            slot.task->params.sampling.preserved_tokens.end();
                                    result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, keep_special);
                                    result.prob         = 1.0f;

                                    // First-token logprobs (n_probs>0): the post-sampling variant reads the
                                    // candidate set (cur_p), which common_sampler_sample_from_logits leaves
                                    // populated — so we can serve it exactly as the normal path does. The
                                    // pre-sampling variant reads raw ctx logits at a decode index we bypass
                                    // here; idx=-1 is passed but populate_token_probs() only uses idx in that
                                    // branch, so we restrict the call to post_sampling to stay correct.
                                    if (slot.task->params.sampling.n_probs > 0 && slot.task->params.post_sampling_probs) {
                                        populate_token_probs(slot, result, /*post_sampling=*/true, params_base.special, /*idx=*/-1);
                                    }

                                    if (!process_token(result, slot)) {
                                        slot.print_timings();
                                        send_final_response(slot);
                                        metrics.on_prediction(slot);
                                        slot.release();
                                    }

                                    SLT_INF(slot, "%s", "restore-continue: emitted first token from saved logits (prompt_n=0)\n");
                                    return; // skip the rest of prompt-batch building for this slot; iterate() proceeds to the next
                                }

                                // --- safe fallback: no usable sidecar -> clear restored seq, then reprefill ---
                                // FULL models support full-sequence removal; clearing first guarantees the
                                // subsequent reprefill writes into an EMPTY sequence instead of re-decoding
                                // into the already-occupied restored state (which is the crash being fixed).
                                SLT_WRN(slot, "%s", "restore-continue: saved logits cannot serve this request; clearing restored state and re-prefilling\n");
                                llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, -1, -1);
                                slot.prompt.tokens.clear();
                                slot.prompt.checkpoints.clear();
                                n_past   = 0;

                                // fall through to the normal guard below with an empty sequence (safe)
                            }
                            // ===== end restore-continue =================================================

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // A cache mismatch must be diagnosable without exposing prompt text.
                                // Report the rendered-message span that owns the first differing token,
                                // plus opaque token IDs, so template-driven history rewrites can be
                                // localized to a role and message range from an ordinary server log.
                                if (n_past < slot.prompt.tokens.size() && n_past < slot.task->tokens.size()) {
                                    const auto & spans = slot.task->params.message_spans.spans;
                                    const auto span_it = std::find_if(spans.begin(), spans.end(), [n_past](const auto & span) {
                                        return span.pos <= n_past && n_past < span.pos + span.len;
                                    });
                                    if (span_it != spans.end()) {
                                        const size_t span_idx = (size_t) std::distance(spans.begin(), span_it);
                                        SLT_WRN(slot,
                                                "prompt cache mismatch: token=%d, old_id=%d, new_id=%d, new_span=%zu role=%s range=[%zu,%zu) offset=%zu\n",
                                                n_past, slot.prompt.tokens[n_past], slot.task->tokens[n_past],
                                                span_idx, common_chat_role_to_string(span_it->role),
                                                span_it->pos, span_it->pos + span_it->len, n_past - span_it->pos);
                                    } else {
                                        SLT_WRN(slot,
                                                "prompt cache mismatch: token=%d, old_id=%d, new_id=%d, new_span=unclassified\n",
                                                n_past, slot.prompt.tokens[n_past], slot.task->tokens[n_past]);
                                    }
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                slot.just_restored = false;
                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                n_past   = reuse.n_past;
                            }

                            {
                                // Invalidate checkpoints using the real divergence boundary, not the
                                // restored position. This avoids over-aggressive erasure after
                                // restoring an older SWA checkpoint.
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_diverge || cur.n_tokens > n_prefix) {
                                        SLT_WRN(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, divergence_pos = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_diverge, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        const int n_resident = slot.prompt.n_tokens();
                        if (n_past == n_resident && n_past < slot.task->n_tokens()) {
                            SLT_INF(slot, "prompt reuse: strict extension from %d cached tokens; no rollback required\n",
                                    n_past);
                        } else if (n_past < n_resident) {
                            SLT_INF(slot, "prompt reuse: divergence at %d of %d cached tokens; selecting RAM/disk checkpoint or recomputing\n",
                                    n_past, n_resident);
                        }
                        if (n_past < slot.task->n_tokens()) {
                            SLT_INF(slot, "prompt reuse: recomputing suffix from token %d to %d\n",
                                    n_past, slot.task->n_tokens());
                        }

                        slot.prompt.tokens.keep_first(n_past);

                        // Arm a one-shot whole-state base save at the first user-message boundary.
                        // It is deliberately cold/text/generative only: a warm disk/RAM reuse already
                        // has the valuable prefix, and media has separate chunk-safe cache semantics.
                        slot.ctx_save_pos = -1;
                        if (auto_cache_enabled() && slot.task->need_sampling() &&
                            slot.alora_invocation_start <= 0 &&
                            are_lora_equal(slot.lora, params_base.lora_adapters) &&
                            !input_tokens.has_media()) {
                            // do_slot_restore() clears the prompt bookkeeping before replacing its
                            // token stream. Re-read the immutable task span here so a failed disk
                            // restore cannot accidentally suppress this cold-prefill base save.
                            const int32_t boundary = slot.task->params.message_spans.first_user_message_pos();
                            slot.prompt.n_system = boundary;
                            const int block = params_base.slot_save_block;
                            if (boundary > 0 && block > 0) {
                                const int32_t target = boundary - boundary % block;
                                const int floor = std::max(block, params_base.slot_save_context_min_tokens);
                                if (target >= floor && target < slot.task->n_tokens() && n_past < target) {
                                    slot.ctx_save_pos = target;
                                    SLT_INF(slot,
                                            "auto-save: shared-context checkpoint boundary armed at %d (first user message=%d)\n",
                                            target, boundary);
                                }
                            }
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();
                    const auto first_assistant_pos = spans.first_historical_assistant_message_pos();
                    const auto last_assistant_end  = last_historical_assistant_end(input_tokens, spans);
                    const auto fifth_last_assistant_pos = spans.nth_last_historical_assistant_message_pos(5);
                    const auto terminal_assistant_end = spans.last_assistant_message_end();
                    if (do_checkpoint && slot.prompt.n_tokens() == (size_t) slot.n_prompt_tokens_cache) {
                        const std::string first_text = first_assistant_pos >= 0
                            ? checkpoint_text_preview(input_tokens, first_assistant_pos) : "<none>";
                        const std::string last_text = last_assistant_end >= 0
                            ? checkpoint_text_preview(input_tokens, last_assistant_end) : "<none>";
                        const std::string fifth_text = fifth_last_assistant_pos >= 0
                            ? checkpoint_text_preview(input_tokens, fifth_last_assistant_pos) : "<none>";
                        const std::string terminal_text = terminal_assistant_end >= 0
                            ? checkpoint_text_preview(input_tokens, terminal_assistant_end) : "<none>";
                        SLT_INF(slot,
                                "checkpoint schedule: first=%d text=\"%s\"; last-historical-end=%d text=\"%s\"; "
                                "fifth-last=%d text=\"%s\"; terminal-assistant-end=%d text=\"%s\"\n",
                                first_assistant_pos, first_text.c_str(), last_assistant_end, last_text.c_str(),
                                fifth_last_assistant_pos, fifth_text.c_str(), terminal_assistant_end,
                                terminal_text.c_str());
                    }
                    if (do_checkpoint && slot.prompt.n_tokens() == (size_t) slot.n_prompt_tokens_cache &&
                        terminal_assistant_end >= 0 && terminal_assistant_end != last_assistant_end) {
                        SLT_INF(slot,
                                "checkpointing: ignoring terminal assistant span after the final user message "
                                "(end = %d, last historical assistant end = %d)\n",
                                terminal_assistant_end, last_assistant_end);
                    }
                    const char * chunk_stop_reason = "prompt_exhausted";
                    int64_t chunk_stop_target = -1;
                    int32_t batch_fill_limit = n_batch;

                    if (batch.size() == n_tokens_prev) {
                        const int32_t remaining_tokens = slot.task->n_tokens() - slot.prompt.n_tokens();
                        batch_fill_limit = server_prompt_tail_batch_limit(remaining_tokens, n_batch);
                    }

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < batch_fill_limit) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            chunk_stop_reason = "mtmd_boundary";
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            chunk_stop_reason = "alora_boundary";
                            chunk_stop_target = slot.alora_invocation_start - 1;
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        slot.n_prompt_tokens_processed++;

                        if (slot.ctx_save_pos > 0 && slot.prompt.n_tokens() == slot.ctx_save_pos) {
                            break; // decode exactly through the shared base, never beyond it
                        }

                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;
                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                    }

                    if (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() >= batch_fill_limit) {
                        chunk_stop_reason = "batch_full";
                        chunk_stop_target = batch_fill_limit;
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;
                    if (n_tokens_cur > 0) {
                        prompt_slots_batched++;
                        prompt_tokens_batched += n_tokens_cur;
                    }

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;
                    const auto n_tokens_end   = slot.prompt.n_tokens();
                    const bool is_last_prompt_batch = n_tokens_end == slot.task->n_tokens();
                    // entire prompt has been processed
                    if (is_last_prompt_batch) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // Create at most three checkpoints at existing batch boundaries before their
                    // selected message targets:
                    // - the batch containing the first assistant-message start;
                    // - the batch containing the terminator ending the last historical assistant reply;
                    // - the batch containing the fifth assistant-message start from the end.
                    const bool is_first_assistant_checkpoint =
                        first_assistant_pos >= n_tokens_start &&
                        first_assistant_pos <  n_tokens_end;
                    const bool is_last_assistant_checkpoint =
                        last_assistant_end >= n_tokens_start &&
                        (last_assistant_end < n_tokens_end ||
                         (is_last_prompt_batch && last_assistant_end == n_tokens_end));
                    const bool is_fifth_last_assistant_checkpoint =
                        fifth_last_assistant_pos >= n_tokens_start &&
                        fifth_last_assistant_pos <  n_tokens_end;

                    const bool upstream_disk_boundary = prompt_cache && prompt_cache->disk &&
                            (spans.is_user_start(n_tokens_start) || n_tokens_start == slot.prompt.n_system);
                    do_checkpoint = do_checkpoint && (
                        upstream_disk_boundary || is_first_assistant_checkpoint ||
                        is_last_assistant_checkpoint ||
                        is_fifth_last_assistant_checkpoint);
                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        SLT_INF(slot,
                                "checkpoint plan: batch=[%d,%d) first=%d last=%d fifth=%d selected=[first:%s last:%s fifth:%s] checkpoint_at=%d text=\"%s\"\n",
                                n_tokens_start, n_tokens_end, first_assistant_pos, last_assistant_end,
                                fifth_last_assistant_pos,
                                is_first_assistant_checkpoint ? "yes" : "no",
                                is_last_assistant_checkpoint ? "yes" : "no",
                                is_fifth_last_assistant_checkpoint ? "yes" : "no",
                                n_tokens_start,
                                checkpoint_text_preview(input_tokens, n_tokens_start).c_str());
                        if (is_first_assistant_checkpoint) {
                            SLT_INF(slot,
                                    "creating first-assistant context checkpoint at n_tokens = %d (target = %d)\n",
                                    n_tokens_start, first_assistant_pos);
                        }
                        if (is_last_assistant_checkpoint) {
                            SLT_INF(slot,
                                    "creating last-assistant-end context checkpoint at n_tokens = %d (target = %d)\n",
                                    n_tokens_start, last_assistant_end);
                        }
                        if (is_fifth_last_assistant_checkpoint) {
                            SLT_INF(slot,
                                    "creating fifth-last-assistant context checkpoint at n_tokens = %d (target = %d)\n",
                                    n_tokens_start, fifth_last_assistant_pos);
                        }
                        if (create_checkpoint(slot, n_tokens_cur, pos_min, pos_max)) {
                            // The RAM checkpoint captures the KV before this batch is decoded. Publish
                            // that same prefix now, while ctx_tgt still contains its exact state, rather
                            // than waiting for the final prompt token and saving only the tail state.
                            slot.auto_disk_checkpoint_published =
                                auto_save_slot_if_useful(slot, n_tokens_start, /*queue_background=*/true) ||
                                slot.auto_disk_checkpoint_published;
                        }
                    }

                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            const int32_t n_batch_before = batch.size();
            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        server_slot * victim = get_slot_by_id(id_victim);

        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_i_batch.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED) {
            victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
            victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
            victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
        }

        metrics.n_kv_preempted++;
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        victim->state         = SLOT_STATE_PREEMPTED;
        victim->preempt_epoch = n_slot_release;

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        bool has_prompt_tokens = false;
        bool has_generation_tokens = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
            has_prompt_tokens |= batch.tokens[i].is_prompt;
            has_generation_tokens |= !batch.tokens[i].is_prompt;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

#if defined(_WIN32)
        if (has_prompt_tokens &&
               !server_wddm_logged_first_target_pp.load(std::memory_order_relaxed) &&
               !server_wddm_logged_first_target_pp.exchange(true, std::memory_order_acq_rel)) {
            server_log_runtime_memory_usage("after-first-target-pp", ctx_tgt, ctx_dft);
        }
        if (has_generation_tokens &&
               !server_wddm_logged_first_target_tg.load(std::memory_order_relaxed) &&
               !server_wddm_logged_first_target_tg.exchange(true, std::memory_order_acq_rel)) {
            server_log_runtime_memory_usage("after-first-target-tg", ctx_tgt, ctx_dft);
        }
#endif

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }

#if defined(_WIN32)
            if (has_prompt_tokens &&
                   !server_wddm_logged_first_spec_pp.load(std::memory_order_relaxed) &&
                   !server_wddm_logged_first_spec_pp.exchange(true, std::memory_order_acq_rel)) {
                server_log_runtime_memory_usage("after-first-spec-pp", ctx_tgt, ctx_dft);
            }
            if (has_generation_tokens &&
                   !server_wddm_logged_first_spec_tg.load(std::memory_order_relaxed) &&
                   !server_wddm_logged_first_spec_tg.exchange(true, std::memory_order_acq_rel)) {
                server_log_runtime_memory_usage("after-first-spec-tg", ctx_tgt, ctx_dft);
            }
#endif
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL && !params_base.slot_save_path.empty()) {
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, tok_idx);
                if (logits) {
                    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
                    slot.logits_last.assign(logits, logits + n_vocab);
                    slot.logits_last_n_tokens = (int32_t) slot.prompt.tokens.size();
                } else {
                    slot.logits_last.clear();
                    slot.logits_last_n_tokens = -1;
                }
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_decoded_last = 0;
                slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                // The last prompt batch transitions to DONE_PROMPT before decode,
                // so it cannot emit the periodic prefill report while batching.
                // Report it now, after that batch has actually completed.
                slot.print_timings_pp();
                metrics.on_prompt_eval(slot);
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            const int64_t t_now = ggml_time_us();
            slot.t_token_generation = std::max<int64_t>(1, t_now - slot.t_start_generation) / 1e3;

            // update how many tokens out of those tested were accepted
            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.n_draft_accepted += n_accepted;
            slot.n_draft_verif_steps += 1;
            slot.stats.n_draft_accepted    += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < slot.n_accepted_per_pos.size(); ++i) {
                slot.n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (slot.stats.n_gen == 1) {
                    slot.stats.update_prompt_last();
                    slot.t_print_last = t_now;
                    slot.n_decoded_last = 0;
                    slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                    slot.print_timings_pp();
                    metrics.on_prompt_eval(slot);
                }

                slot.stats.update_gen_last();

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
    // graceful shutdown: the queue loop has exited (no update_slots running) but the
    // backend is still alive — llama_backend_free() runs later, in the caller's
    // clean_up(). Last safe point to persist slots' warm KV to the auto disk cache.
    impl->auto_save_slots_at_shutdown();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    // reasoning effort levels come straight from the loaded template; the default
    // was resolved and validated at load and stored in params_base (stable across
    // sleeping/resuming). Defensive membership check: never publish a stale default.
    std::vector<std::string> effort_levels;
    if (impl->chat_params.tmpls) {
        effort_levels = common_reasoning_effort_from_template(
            common_chat_templates_source(impl->chat_params.tmpls.get(), ""));
    }
    std::string effort_def = impl->params_base.reasoning_effort_default;
    if (!effort_def.empty() &&
        std::find(effort_levels.begin(), effort_levels.end(), effort_def) == effort_levels.end()) {
        effort_def.clear();
    }

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params         */ llama_model_n_params(impl->model_tgt),
        /* model_size             */ llama_model_size(impl->model_tgt),
        /* model_ftype            */ ftype_name,
        /* reasoning_effort_levels */ effort_levels,
        /* reasoning_effort_default */ effort_def,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        const std::string request_id_for_debug = debug_extract_request_id(req, completion_id);

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        // Message delimiters for checkpointing. Chat endpoints provide these after
        // rendering their request. Native /completion clients often submit an
        // already-rendered prompt, so recover the equivalent delimiters from the
        // loaded template when the request did not provide any.
        auto delimiters = common_chat_msg_delimiters_parse(json_value(data, "message_delimiters", json::array()));
        if (delimiters.delimiters.empty() && meta->chat_params.tmpls) {
            try {
                common_chat_templates_inputs inputs;
                inputs.messages = {
                    { "user",      "" },
                    { "assistant", "" },
                };
                inputs.use_jinja           = meta->chat_params.use_jinja;
                inputs.reasoning_format    = meta->chat_params.reasoning_format;
                inputs.enable_thinking     = meta->chat_params.enable_thinking;
                inputs.chat_template_kwargs = meta->chat_params.chat_template_kwargs;
                inputs.force_pure_content  = meta->chat_params.force_pure_content;

                delimiters = common_chat_templates_apply(meta->chat_params.tmpls.get(), inputs).message_delimiters;
            } catch (const std::exception & e) {
                SRV_WRN("failed to derive checkpoint message delimiters from chat template: %s\n", e.what());
            }
        }
        delimiters.tokenize(ctx_server.vocab);

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.debug_request_id = request_id_for_debug;
            task.debug_endpoint   = req.path;
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;
            task.cache_key = json_value(data, "cache_key", json_value(data, "session_id", std::string()));

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    json info = {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
    // reasoning effort levels declared by server configuration (metadata only,
    // generation behavior is unchanged)
    if (!meta.reasoning_effort_levels.empty()) {
        info["reasoning_effort_levels"] = meta.reasoning_effort_levels;
        if (!meta.reasoning_effort_default.empty()) {
            info["reasoning_effort_default"] = meta.reasoning_effort_default;
        }
    }
    return info;
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
