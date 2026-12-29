// Private implementation included by server-context.cpp.
#pragma once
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
    if (!std::all_of(name.begin()+pfx_len, name.begin()+pfx_len+hex_len, [](char c){
        return (c>='0'&&c<='9')||(c>='a'&&c<='f')||(c>='A'&&c<='F'); })) { return false; }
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
    if (name.substr(k) != "-whole.bin" && name.substr(k) != "-delta-v2.bin") { return false; }
    node_id  = id;
    n_tokens = (uint32_t) nt;
    return true;
}

#include "server-auto-cache-reserve.h"

// State file plus the sidecar (both repeat the token list), with conservative
// fixed-header allowance. The state-size API reports the serialized payload,
// not the token list in its file header. Overflow must deny the reservation.
static uintmax_t slot_save_estimate_unit_bytes(size_t state_size, size_t n_tokens,
        const std::vector<server_media_record> & media, bool /*delta*/, uintmax_t extra_bytes = 0) {
    uintmax_t result = state_size;
    auto add = [&](uintmax_t n) {
        if (n > UINTMAX_MAX - result) { result = UINTMAX_MAX; }
        else { result += n; }
    };
    add(extra_bytes); // speculative draft/aux trailer, when present
    add(256); // state + metadata fixed headers, including optional delta link
    if (n_tokens > UINTMAX_MAX / 8) { return UINTMAX_MAX; }
    add((uintmax_t) n_tokens * 8);
    for (const auto & m : media) {
        add(32);
        add(m.id.size());
    }
    return result;
}

// One planner serves both pre-write reservation and post-write quota check.
// During reservation the future unit contributes its projected count/bytes,
// but an existing destination contributes no *additional* quota bytes/count.
// Physical free space must still cover the entire temporary unit. Parent chains
// (including a future delta's not-yet-referenced ancestors) and pinned units are
// protected. Simulate all evictions first: impossible writes must not wipe the
// useful cache. Only strictly recognized auto units, never Studio/manual files,
// may be removed. Caller holds slot_save_store_lock for the entire transaction.
static void slot_save_enforce_limits(const std::string & dir,
        int32_t max_count, int64_t max_bytes, const std::string & just_written,
        bool & oversized, uintmax_t pending_bytes = 0,
        uint64_t pending_parent_id = 0, uint32_t pending_parent_hi = 0, bool allow_eviction = true) {
    oversized = false;
    const bool preflight = pending_bytes != 0;
    if (!preflight && max_count <= 0 && max_bytes <= 0) { return; }
    auto refuse = [&]() { oversized = true; };
    if (preflight && (pending_bytes == UINTMAX_MAX ||
            (max_bytes > 0 && pending_bytes > (uintmax_t) max_bytes))) {
        refuse(); return;
    }
    const auto target_name = std::filesystem::path(just_written).filename().string();
    uint64_t target_id = 0;
    uint32_t target_nt = 0;
    if (!slot_save_parse_node_id(target_name, target_id, target_nt)) { refuse(); return; }

    // Group an auto state and its sidecars; an orphan sidecar can also be
    // reclaimed, but cannot count as a parent or a valid saved checkpoint.
    struct owned_unit {
        slot_save_unit file;
        std::string name;
        bool state_exists = false;
        bool meta_valid = false;
        bool pinned = false;
    };
    std::map<std::string, owned_unit> grouped;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto st = it->symlink_status(ec);
        if (ec) { refuse(); return; }
        if (!std::filesystem::is_regular_file(st)) { continue; } // no symlinks, directories or devices
        const auto path = it->path();
        std::string name = path.filename().string();
        std::string suffix;
        for (const std::string & ext : { std::string(".logits"), std::string(".meta") }) {
            if (name.size() > ext.size() && name.compare(name.size() - ext.size(), ext.size(), ext) == 0) {
                suffix = ext;
                name.resize(name.size() - ext.size());
                break;
            }
        }
        uint64_t id = 0;
        uint32_t nt = 0;
        if (!slot_save_parse_node_id(name, id, nt)) { continue; }
        const auto size = it->file_size(ec);
        if (ec) { refuse(); return; }
        const auto mtime = it->last_write_time(ec);
        if (ec) { refuse(); return; }
        auto & u = grouped[name];
        u.name = name;
        auto & f = u.file;
        f.node_id = id;
        f.n_tokens = nt;
        f.state_path = (std::filesystem::path(dir) / name).string();
        if (size > UINTMAX_MAX - f.bytes) { refuse(); return; }
        f.bytes += size;
        if (suffix == ".meta") { f.meta_path = path.string(); }
        else if (suffix == ".logits") { f.sidecar_path = path.string(); }
        else { u.state_exists = true; }
        f.mtime = u.state_exists && !suffix.empty() ? f.mtime : mtime;
    }
    if (ec) { refuse(); return; }

    std::vector<owned_unit> units;
    units.reserve(grouped.size());
    for (auto & pair : grouped) {
        auto & u = pair.second;
        auto & f = u.file;
        u.pinned = std::filesystem::exists(f.state_path + ".pin", ec);
        if (ec) { refuse(); return; }
        if (u.state_exists && !f.meta_path.empty()) {
            u.meta_valid = slot_node_meta_probe(f.state_path, f.parent_id, f.range_lo, f.range_hi);
            f.is_node = f.parent_id != 0;
        }
        units.push_back(std::move(u));
    }

    // Include the model namespace in every tree key. Parent resolution prefers
    // a delta file over a whole file at the same prefix just like restore does.
    using node_key = std::pair<std::string, std::pair<uint64_t, uint32_t>>;
    auto key = [](const std::string & name, uint64_t id, uint32_t nt) -> node_key {
        return { name.substr(0, 21), { id, nt } };
    };
    auto self_key = [&](size_t i) { return key(units[i].name, units[i].file.node_id, units[i].file.n_tokens); };
    auto parent_key = [&](size_t i) { return key(units[i].name, units[i].file.parent_id, units[i].file.range_lo); };
    std::map<node_key, size_t> by_key;
    const size_t absent = units.size();
    size_t replaced = absent;
    std::vector<bool> alive(units.size(), true), protected_node(units.size(), false);
    for (size_t i = 0; i < units.size(); ++i) {
        const auto & u = units[i];
        if (u.name == target_name) { replaced = i; protected_node[i] = true; }
        // A rolling upgrade, rollback or different model can have its own namespace
        // in this directory. Count it toward the shared cap, but do not delete it.
        if (u.pinned || u.name.compare(0, 21, target_name, 0, 21) != 0) {
            protected_node[i] = true;
        }
        if (!u.state_exists) { continue; }
        const auto k = self_key(i);
        if (!by_key.count(k) || u.name.find("-delta-v2.bin") != std::string::npos) { by_key[k] = i; }
    }
    std::vector<size_t> parent(units.size(), absent);
    std::vector<size_t> children(units.size(), 0);
    for (size_t i = 0; i < units.size(); ++i) {
        if (!units[i].file.parent_id) { continue; }
        const auto it = by_key.find(parent_key(i));
        if (it != by_key.end() && it->second != i) { parent[i] = it->second; ++children[it->second]; }
    }
    // Reject a disappeared, corrupt or cyclic pending parent chain before any deletion.
    if (preflight && pending_parent_id) {
        const auto it = by_key.find(key(target_name, pending_parent_id, pending_parent_hi));
        if (it == by_key.end() || pending_parent_hi >= target_nt) { refuse(); return; }
        size_t cur = it->second;
        for (size_t hops = 0; ; ++hops) {
            if (hops >= units.size()) { refuse(); return; }
            auto & u = units[cur];
            auto & f = u.file;
            if (!u.meta_valid || f.range_hi != f.n_tokens ||
                    (f.parent_id && (!f.range_lo || f.range_lo >= f.range_hi || parent[cur] == absent)) ||
                    (!f.parent_id && f.range_lo != 0)) { refuse(); return; }
            protected_node[cur] = true;
            if (!f.parent_id) { break; }
            cur = parent[cur];
        }
    }
    // Propagate protection to ancestors (current destination, pins and pending parent).
    for (size_t i = 0; i < units.size(); ++i) {
        if (!protected_node[i]) { continue; }
        size_t cur = i;
        for (size_t hops = 0; hops < units.size() && parent[cur] != absent; ++hops) {
            cur = parent[cur];
            protected_node[cur] = true;
        }
    }

    // Donor's tree-LRU order: drain the coldest lineage, oldest leaf first.
    std::vector<size_t> root(units.size());
    std::map<size_t, std::filesystem::file_time_type> tree_recency;
    for (size_t i = 0; i < units.size(); ++i) {
        size_t cur = i;
        for (size_t hops = 0; hops < units.size() && parent[cur] != absent; ++hops) { cur = parent[cur]; }
        root[i] = cur;
        const auto t = units[i].file.mtime;
        auto it = tree_recency.find(cur);
        if (it == tree_recency.end() || it->second < t) { tree_recency[cur] = t; }
    }
    size_t count = units.size();
    uintmax_t total = 0;
    for (const auto & u : units) {
        if (u.file.bytes > UINTMAX_MAX - total) { refuse(); return; }
        total += u.file.bytes;
    }
    if (preflight) {
        if (replaced != absent) { total -= units[replaced].file.bytes; }
        else { ++count; }
        if (pending_bytes > UINTMAX_MAX - total) { refuse(); return; }
        total += pending_bytes;
    }
    // Reserve physical space independent of configured caps. The old destination
    // must coexist with its temporary replacement until atomic publication.
    const auto space = preflight ? std::filesystem::space(dir, ec) : std::filesystem::space_info{};
    if (preflight && (ec || space.available == UINTMAX_MAX)) { refuse(); return; }
    uintmax_t available = preflight ? space.available : 0;
    // Filesystem allocation rounding for the two files, independent of logical quota.
    const uintmax_t need_physical = !preflight ? 0 :
        (pending_bytes > UINTMAX_MAX - 131072 ? UINTMAX_MAX : pending_bytes + 131072);
    auto over = [&]() {
        return (max_count > 0 && count > (size_t) max_count) ||
               (max_bytes > 0 && total > (uintmax_t) max_bytes) ||
               (preflight && available < need_physical);
    };
    if (!allow_eviction && over()) { refuse(); return; }
    std::vector<size_t> plan;
    while (over()) {
        size_t best = absent;
        for (size_t i = 0; i < units.size(); ++i) {
            if (!alive[i] || protected_node[i] || children[i]) { continue; }
            if (best == absent || tree_recency[root[i]] < tree_recency[root[best]] ||
                    (tree_recency[root[i]] == tree_recency[root[best]] && units[i].file.mtime < units[best].file.mtime)) {
                best = i;
            }
        }
        if (best == absent) {
            // No destructive partial plan on refusal. A post-write failure can
            // only arise from an external disk mutation/IO error or size drift.
            refuse(); return;
        }
        plan.push_back(best);
        alive[best] = false;
        total -= units[best].file.bytes;
        --count;
        available += std::min(UINTMAX_MAX - available, units[best].file.bytes);
        if (parent[best] != absent) { --children[parent[best]]; }
    }
    for (const size_t i : plan) {
        auto & u = units[i];
        auto remove = [&](const std::string & p) {
            if (p.empty()) { return true; }
            std::filesystem::remove(p, ec);
            return !ec;
        };
        if ((u.state_exists && !remove(u.file.state_path)) ||
                !remove(u.file.sidecar_path) || !remove(u.file.meta_path)) { refuse(); return; }
        SRV_INF("auto-cache: evicted %s snapshot %s\n", u.file.is_node ? "leaf delta" : "whole", u.file.state_path.c_str());
    }
    // Logical file sizes can overestimate freed physical space (sparse/hardlinked
    // files). Never proceed to a write unless a fresh filesystem check confirms.
    if (preflight) {
        const auto actual = std::filesystem::space(dir, ec);
        if (ec || actual.available < need_physical || actual.available == UINTMAX_MAX) { refuse(); }
    }
}

static bool slot_save_reserve(const std::string & dir, int32_t max_count, int64_t max_bytes,
        const std::string & fname, uintmax_t pending_bytes, uint64_t parent_id, uint32_t parent_hi, bool allow_eviction = true) {
    if (!pending_bytes) { return false; }
    bool denied = false;
    slot_save_enforce_limits(dir, max_count, max_bytes, fname, denied, pending_bytes, parent_id, parent_hi, allow_eviction);
    return !denied;
}

// ---------------------------------------------------------------------------
// --- Auto disk prompt/KV cache (opt-in: --slot-save-auto) ---
//
// Persists per-slot KV snapshots to disk (state file + '.meta' tokens/fingerprint) and indexes them by a chained hash over token IDs, so a cold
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
static constexpr uint32_t AUTO_SNAPSHOT_STATE_ABI = 4u;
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
                shape = auto_hash_mix(shape, (int32_t) record.nx);
                shape = auto_hash_mix(shape, (int32_t) record.ny);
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
                shape = auto_hash_mix(shape, (int32_t) record.nx);
                shape = auto_hash_mix(shape, (int32_t) record.ny);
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

// A snapshot indexed by the hash of its entire, exact token prefix.
struct auto_cache_entry {
    std::string state_path; // full state file path (sidecars derived via *_path helpers)
    uint32_t    n_tokens = 0;
    model_fp    fp;         // snapshot's fingerprint (must equal the live one to be used)
};

// Model-local index, guarded by mtx for calls from the server loop and writer.
// A peer's creation/rename changes dir_mtime, enabling the next refresh without
// restarting this server. Each model load rebuilds the index from its own fingerprint.
struct auto_cache_index {
    std::mutex mtx;
    std::unordered_map<uint64_t, std::vector<auto_cache_entry>> by_prefix;
    std::unordered_set<std::string> indexed_files;
    std::filesystem::file_time_type dir_mtime{};
    std::chrono::steady_clock::time_point last_refresh{};
};

// Cross-process refresh throttle; a lookup miss can force a scan immediately.
static constexpr int AUTO_REFRESH_MIN_MS = 1000;

// Limit pathological hash-collision buckets and expensive candidate restores.
// Parent selection may request all candidates (SIZE_MAX) in longest-prefix order.
static constexpr size_t AUTO_MAX_CANDIDATES_PER_PREFIX = 32;
static constexpr size_t AUTO_MAX_RESTORE_ATTEMPTS      = 4;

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
    // A torn size field in a tiny sidecar must not allocate its claimed count.
    if (!tok_count || tok_count > (1u << 28) || tok_count > fp.fp_n_ctx) { return false; }
    const std::streamsize want = (std::streamsize) tok_count * sizeof(int32_t);
    const auto start = f.tellg();
    if (start < 0 || !f.seekg(0, std::ios::end) || f.tellg() - start < want || !f.seekg(start)) {
        return false;
    }
    toks_out.resize(tok_count);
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
