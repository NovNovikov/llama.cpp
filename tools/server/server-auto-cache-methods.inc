// Private methods of server_context_impl; do not include elsewhere.
    // --- auto disk prompt/KV cache (opt-in: --slot-save-auto) ---
    // Default-constructed: empty and untouched when the feature is OFF (invariant 1).
    // `cur_fp` is the live model fingerprint, computed once at load (only when enabled).
    uint64_t fp_model_files = 0;
    uint64_t auto_spec_layout = 0; // zero keeps the exact stage-one storage format and namespace
    bool auto_identity_valid = false; // set from the actual loaded files
    bool auto_lora_valid = true;     // changed by the server loop, never queried by the writer
    auto_cache_index auto_idx;
    model_fp         cur_fp;

    // Remember only the failed generation of an automatic payload. A peer can
    // atomically replace it at the same deterministic filename; never unlink it
    // from a reader, and do not quarantine the replacement. Protected by auto_idx.mtx.
    struct auto_payload_identity {
        uintmax_t bytes;
        std::filesystem::file_time_type mtime;
        bool operator==(const auto_payload_identity & other) const {
            return bytes == other.bytes && mtime == other.mtime;
        }
    };
    std::unordered_map<std::string, auto_payload_identity> auto_rejected_payloads;

    static std::optional<auto_payload_identity> auto_payload_stat(const std::string & path) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec) { return std::nullopt; }
        const auto mtime = std::filesystem::last_write_time(path, ec);
        if (ec) { return std::nullopt; }
        return auto_payload_identity{size, mtime};
    }

    bool auto_payload_rejected_locked(const std::string & path) {
        auto it = auto_rejected_payloads.find(path);
        if (it == auto_rejected_payloads.end()) { return false; }
        const auto now = auto_payload_stat(path);
        if (now && *now == it->second) { return true; }
        auto_rejected_payloads.erase(it);
        return false;
    }

    bool auto_payload_rejected(const std::string & path) {
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        return auto_payload_rejected_locked(path);
    }

    void auto_payload_reject(const std::string & path, const std::optional<auto_payload_identity> & before) {
        if (!before) { return; }
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        const auto now = auto_payload_stat(path);
        if (now && *now == *before) {
            auto_rejected_payloads.insert_or_assign(path, *before);
            SRV_WRN("auto-restore: quarantined rejected payload %s until replaced\n", path.c_str());
        }
    }

    // The worker owns at most one captured host-state blob. A second checkpoint
    // waits for the previous write rather than allocating another multi-GiB copy.
    struct auto_snapshot_job {
        int slot_id = -1;
        std::string fname;
        model_fp fp;
        llama_tokens toks;
        std::vector<server_media_record> media;
        uint64_t prefix_hash = 0;
        std::vector<uint8_t> state_data;
        auto_spec_file_identity spec_id{};
        std::vector<uint8_t> draft_state, spec_aux;
        std::shared_ptr<std::atomic_bool> historical_published;
        bool prospective = false;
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

    static bool auto_has_active_alora(const std::vector<common_adapter_lora_info> & loras) {
        return std::any_of(loras.begin(), loras.end(), [](const common_adapter_lora_info & lora) {
            return lora.scale != 0 && lora.ptr && llama_adapter_get_alora_n_invocation_tokens(lora.ptr) != 0;
        });
    }

    // The ONE gate for the entire auto disk cache. When false, NO hook below does
    // any work (no scan, no hash, no alloc). This is invariant 1 — the first
    // statement of every auto_* hook is `if (!auto_cache_enabled()) return;`.
    bool auto_cache_enabled() const {
        // Speculative snapshots are admitted only with a registered, restorable runtime and a matched paired identity.
        return params_base.slot_save_auto && !params_base.slot_save_path.empty() && ctx_tgt && model_tgt &&
               auto_identity_valid && auto_lora_valid && ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO && llama_get_causal_attn(ctx_tgt) &&
               ((!spec && !ctx_dft) || auto_spec_layout != 0) && !llama_model_has_encoder(model_tgt) && (mctx == nullptr || fp_mmproj != 0);
    }

    bool auto_publish_snapshot(auto_snapshot_job && job) {
        slot_save_store_lock store_lock(params_base.slot_save_path);
        const bool paired = job.spec_id.mode != 0;
        const uintmax_t bytes = slot_save_estimate_unit_bytes(job.state_data.size(), job.toks.size(), job.media, job.have_parent,
                paired ? auto_spec_file_extra_bytes(job.draft_state.size(), job.spec_aux.size()) : 0);
        if (!store_lock.ok() || !slot_save_reserve(params_base.slot_save_path, params_base.slot_save_max_count,
                params_base.slot_save_max_bytes, job.fname, bytes, job.parent_id, job.parent_hi, !job.prospective)) {
            SRV_WRN("auto-save: no safe disk reservation for %zu tokens; continuing without this checkpoint\n", job.toks.size());
            return false;
        }
        static std::atomic<uint64_t> s_tmp_nonce{0};
        const uint64_t nonce = s_tmp_nonce.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp = job.fname + "." + std::to_string((long) getpid()) + "." +
                                std::to_string(nonce) + ".tmp";

        const size_t nwrite = llama_state_seq_save_file_data(
            tmp.c_str(), job.state_data.data(), job.state_data.size(), job.toks.data(), job.toks.size());
        uint64_t target_hash = 0;
        size_t native_bytes = 0;
        if (nwrite == 0 || (paired && (!auto_spec_file_target_digest(job.state_data, job.toks, target_hash, native_bytes) ||
                native_bytes != nwrite || !auto_spec_file_append(tmp, native_bytes, job.spec_id, job.draft_state,
                        job.spec_aux, target_hash)))) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            SRV_WRN("auto-save: background snapshot write failed for slot %d\n", job.slot_id);
            return false;
        }
        const bool meta_ok = job.have_parent
            ? slot_meta_write(tmp, job.fp, job.toks, job.prefix_hash, /*is_node=*/true,
                              job.parent_id, job.parent_hi, (uint32_t) job.toks.size(), job.media)
            : slot_meta_write(tmp, job.fp, job.toks, job.prefix_hash, false, 0, 0, 0, job.media);
        if (!meta_ok) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), ec);
            return false;
        }

        std::error_code ec;
        std::filesystem::rename(tmp, job.fname, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            std::filesystem::remove(slot_meta_sidecar_path(tmp), ec);
            return false;
        }
        std::filesystem::rename(slot_meta_sidecar_path(tmp), slot_meta_sidecar_path(job.fname), ec);
        if (ec) {
            std::error_code rec;
            std::filesystem::remove(job.fname, rec);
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
            auto_index_insert_prefix_locked(job.prefix_hash, e);
            auto_idx.indexed_files.insert(job.fname);
            auto_rejected_payloads.erase(job.fname);
        }
        bool oversized = false;
        if (params_base.slot_save_max_count > 0 || params_base.slot_save_max_bytes > 0) {
            slot_save_enforce_limits(params_base.slot_save_path,
                                     params_base.slot_save_max_count,
                                     params_base.slot_save_max_bytes,
                                     job.fname, oversized, 0, 0, 0, !job.prospective);
            if (oversized && job.prospective) {
                // Optional lookahead must not evict mandatory marks even if
                // size drift/external writes consumed its reservation.
                std::error_code ec;
                std::filesystem::remove(job.fname, ec);
                std::filesystem::remove(slot_meta_sidecar_path(job.fname), ec);
                SRV_WRN("%s", "auto-save: optional assistant-start snapshot exceeded quota; discarded\n");
            }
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
        if (!oversized && job.historical_published) { job.historical_published->store(true); }
        return !oversized;
    }

    void auto_writer_start() {
        if (auto_writer_thread.joinable()) {
            return;
        }
        auto_writer_stop = false;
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
                try { auto_publish_snapshot(std::move(job)); }
                catch (const std::exception & exc) { SRV_WRN("auto-cache writer: %s\n", exc.what()); }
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
    static uint64_t auto_mmproj_runtime_hash(const mtmd_context_params & mp, const common_params & params) {
        uint32_t fps_bits = 0;
        static_assert(sizeof(fps_bits) == sizeof(params.video_fps), "video_fps layout changed");
        std::memcpy(&fps_bits, &params.video_fps, sizeof(fps_bits));
        uint64_t h = auto_hash_mix64(UINT64_C(0x4d4d52554e54494d), fps_bits);
        h = auto_hash_mix64(h, (uint64_t) params.video_timestamp_interval_ms);
        h = auto_hash_mix64(h, (uint64_t) mp.image_min_tokens);
        h = auto_hash_mix64(h, (uint64_t) mp.image_max_tokens);
        h = auto_hash_mix64(h, (uint64_t) mp.flash_attn_type);
        h = auto_hash_mix64(h, mp.use_gpu);
        if (mp.device) {
            for (const char * name = ggml_backend_dev_name(mp.device); name && *name; ++name) {
                h = auto_hash_mix64(h, (unsigned char) *name);
            }
        }
        return h;
    }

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
        h = auto_hash_mix64(h, fp_model_files);
        h = auto_hash_mix64(h, fp_mmproj);
        if (mctx) { h = auto_hash_mix64(h, fp_mmproj_runtime); }
        h = auto_hash_mix64(h, auto_control_vector_hash(
                params_base.control_vectors,
                params_base.control_vector_layer_start,
                params_base.control_vector_layer_end,
                llama_model_n_layer(model_tgt)));
        h = auto_hash_mix64(h, auto_kv_overrides_hash(params_base.kv_overrides));
        fp.fp_state_abi = AUTO_SNAPSHOT_STATE_ABI;
        h = auto_hash_mix64(h, fp.fp_state_abi);
        h = auto_hash_mix64(h, llama_state_seq_compat_id(ctx_tgt));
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
        // Each effective configuration owns a distinct filename namespace as well as a metadata gate.
        h = auto_hash_mix64(h,fp.fp_lora); h = auto_hash_mix64(h,fp.fp_cache_k); h = auto_hash_mix64(h,fp.fp_cache_v);
        h = auto_hash_mix64(h,fp.fp_rope_scale); h = auto_hash_mix64(h,fp.fp_rope_base);
        h = auto_hash_mix64(h,fp.fp_n_ctx); h=auto_hash_mix64(h,fp.fp_block);
        h = auto_hash_mix64(h,fp.fp_yarn_ext); h=auto_hash_mix64(h,fp.fp_yarn_attn);
        h = auto_hash_mix64(h,fp.fp_yarn_beta_fast); h=auto_hash_mix64(h,fp.fp_yarn_beta_slow);
        h = auto_hash_mix64(h,fp.fp_yarn_orig_ctx);
        if (auto_spec_layout) { h = auto_hash_mix64(auto_hash_mix64(h, 0x5350454350414952ull), auto_spec_layout); }
        fp.fp_model=h;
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

    bool auto_pair_shape_ok(const std::string & path, uint64_t id, uint32_t count) const {
        if (!auto_spec_layout) { return true; }
        auto_spec_file_info info{};
        return auto_spec_file_probe(path, auto_spec_id(count, id), auto_draft_limit(), auto_aux_limit, info);
    }

    bool auto_parent_chain_usable(const std::string & tip, uint64_t id, uint32_t count) {
        std::string path = auto_parent_state_filename(id, count);
        if (path != tip) { return false; } // the same link must resolve identically at restore time
        for (size_t depth = 0; depth < 4096; ++depth) {
            if (auto_payload_rejected(path) || !auto_pair_shape_ok(path, id, count)) { return false; }
            model_fp fp; llama_tokens toks;
            uint64_t parent = 0; uint32_t lo = 0, hi = 0, version = 0;
            if (!auto_payload_stat(path) || !slot_meta_read(path, fp, toks, &parent, &lo, &hi, nullptr, &version) ||
                !(fp == cur_fp) || hi != count || toks.size() != count) { return false; }
            if (!parent && !lo) { return true; }
            if (!parent || !lo || lo >= count || !auto_can_restore_delta(version)) { return false; }
            count = lo;
            id = parent;
            path = auto_parent_state_filename(parent, lo);
        }
        return false;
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
                return;
            }
        }
        const auto pos = std::lower_bound(v.begin(), v.end(), e,
            [](const auto_cache_entry & a, const auto_cache_entry & b) { return a.n_tokens > b.n_tokens; });
        v.insert(pos, e);
        if (v.size() > AUTO_MAX_CANDIDATES_PER_PREFIX) {
            v.pop_back();
        }
    }

    // Scan the slot-save dir and (re)build index entries from .meta sidecars: header-only reads
    // (never the multi-GB state). Each bad/foreign file is skipped individually (invariant 4);
    // foreign-model files are left on disk (a sibling model may own them). Idempotent: re-running it
    // inserts the same/new full-prefix entries, so it is safe to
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
            auto_cache_entry e{ p, (uint32_t) toks.size(), fp };
            auto_index_insert_prefix_locked(prefix_hash, e);
            auto_idx.indexed_files.insert(p);
        }
    }

    // Rebuild on every requested auto-cache model load, including wake from sleep.
    // The previous writer has been joined by destroy(); stale model-local fingerprints,
    // paths and failed-payload observations must not survive the new load.
    void auto_index_scan() {
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        auto_idx.by_prefix.clear();
        auto_idx.indexed_files.clear();
        auto_rejected_payloads.clear();
        auto_idx.dir_mtime = {};
        auto_idx.last_refresh = {};
        if (auto_cache_enabled()) {
            auto_idx.last_refresh = std::chrono::steady_clock::now();
            auto_index_scan_locked();
        }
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

    // Longest exact full-prefix lookup for all memory backends. Divergent snapshots
    // sharing only a block boundary never reach the expensive .meta byte-compare.
    std::vector<auto_cache_entry> auto_index_lookup(const llama_tokens & req,
                                                    const std::vector<server_media_record> & media = {},
                                                    size_t max_attempts = AUTO_MAX_RESTORE_ATTEMPTS) {
        std::vector<auto_cache_entry> out;
        if (!auto_cache_enabled()) {
            return out; // off by default
        }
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
                        if (auto_payload_rejected_locked(c.state_path)) { continue; }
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

    // Metadata-only proof that a desired text checkpoint is already in the
    // store. The actual restore still verifies the full native/paired payload.
    // Touch the current plan's extant nodes so bounded LRU evicts obsolete
    // conversation marks before replacing a checkpoint we still need.
    bool auto_semantic_mark_present(const std::vector<auto_cache_entry> & candidates,
                                    const server_tokens & req, int32_t count) {
        const auto & cells = req.get_cell_tokens();
        for (const auto & cand : candidates) {
            if (cand.n_tokens != (uint32_t)count) { continue; }
            uint64_t id = 0;
            uint32_t file_count = 0;
            model_fp fp;
            llama_tokens toks;
            std::vector<server_media_record> media;
            if (!slot_save_parse_node_id(cand.state_path, id, file_count) || file_count != (uint32_t)count ||
                    !slot_meta_read(cand.state_path, fp, toks, nullptr, nullptr, nullptr, &media) ||
                    !(fp == cur_fp) || !media.empty() || toks.size() != (size_t)count ||
                    toks.size() > cells.size() || !std::equal(toks.begin(), toks.end(), cells.begin()) ||
                    !auto_parent_chain_usable(cand.state_path, id, file_count)) {
                continue;
            }
            auto_touch_unit(cand.state_path);
            return true;
        }
        return false;
    }

    // Reconcile missing full-prefix paths after eviction; forget them so a peer can
    // recreate and re-index the deterministic filename. Caller holds auto_idx.mtx.
    void auto_index_drop_missing_locked() {
        auto & index = auto_idx.by_prefix;
        for (auto it = index.begin(); it != index.end(); ) {
            auto & vec = it->second;
            for (auto vit = vec.begin(); vit != vec.end(); ) {
                std::error_code ec;
                if (!std::filesystem::exists(vit->state_path, ec) || ec) {
                    auto_idx.indexed_files.erase(vit->state_path);
                    auto_rejected_payloads.erase(vit->state_path);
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

    void auto_index_drop_missing() {
        std::lock_guard<std::mutex> lk(auto_idx.mtx);
        auto_index_drop_missing_locked();
    }

    static constexpr size_t auto_aux_limit = 64u << 20;

    size_t auto_draft_limit() const {
        if (common_speculative_disk_shared_kv(spec.get())) { return 0; }
        // Native serialization adds layout + cell position/sequence tables to the KV buffers.
        const uint64_t kv = llama_memory_size_bytes(llama_get_memory(ctx_dft));
        const uint64_t metadata = (uint64_t)llama_n_ctx(ctx_dft)*128 + (8u << 20);
        return (size_t) (kv > SIZE_MAX - std::min<uint64_t>(metadata, SIZE_MAX) ? SIZE_MAX : kv + metadata);
    }

    auto_spec_file_identity auto_spec_id(size_t count, uint64_t prefix_hash) const {
        return {(uint32_t) common_speculative_disk_mode(spec.get()), (uint32_t)count, auto_spec_layout, prefix_hash,
                common_speculative_disk_shared_kv(spec.get()) ? AUTO_SPEC_FILE_SHARED_DRAFT : 0u};
    }

    void auto_spec_sync() {
        common_speculative_sync(spec.get());
        llama_synchronize(ctx_tgt);
        if (ctx_dft != ctx_tgt) { llama_synchronize(ctx_dft); }
    }

    static bool auto_read_seq_bytes(llama_context * ctx, int id, size_t limit, std::vector<uint8_t> & buf) {
        const size_t size = llama_state_seq_get_size_ext(ctx, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (!size || size > limit) { return false; }
        buf.resize(size);
        return llama_state_seq_get_data_ext(ctx, buf.data(), size, id, LLAMA_STATE_SEQ_FLAGS_NONE) == size;
    }

    static bool auto_install_seq_bytes(llama_context * ctx, int id, const std::vector<uint8_t> & buf) {
        return !buf.empty() && llama_state_seq_set_data_ext(ctx, buf.data(), buf.size(), id, LLAMA_STATE_SEQ_FLAGS_NONE) == buf.size();
    }

    // Borrowed KV belongs to the target, not to two independently restorable sequences.
    void auto_spec_clear(server_slot & slot) {
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, -1, -1);
        if (!common_speculative_disk_shared_kv(spec.get())) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        common_speculative_disk_clear(spec.get(), slot.id);
        slot.prompt.clear();
    }

    // Prevalidation covers intact RAM regardless of size. In addition keep a *small* reversible
    // copy for the remaining failure mode (native loader refuses a structurally valid stream).
    // No disk spill or multi-GiB backup on every hit; above this cap backend failure re-prefills cold.
    struct auto_hot_rollback {
        server_prompt prompt;
        std::vector<uint8_t> target, draft, aux;
        llama_pos pos = -1;
        bool valid = false;
    };
    void auto_maybe_backup(const server_slot & slot, int n_keep_mem, auto_hot_rollback & rb) {
        if (n_keep_mem <= 0 || slot.prompt.tokens.empty()) { return; }
        const bool shared = common_speculative_disk_shared_kv(spec.get());
        const size_t t = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t d = shared ? 0 : llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (!auto_small_rollback(t, d)) { return; }
        rb.pos = slot.prompt.tokens.pos_next() - 1;
        if (!common_speculative_disk_capture(spec.get(), slot.id, rb.pos, rb.aux) ||
                rb.aux.size() > auto_rollback_max_bytes - t - d ||
                !auto_read_seq_bytes(ctx_tgt, slot.id, t, rb.target) ||
                (!shared && !auto_read_seq_bytes(ctx_dft, slot.id, d, rb.draft))) { return; }
        rb.prompt = slot.prompt.clone();
        rb.valid = true;
    }

    // Compose the root and its delta chain, checking each file's embedded token IDs
    // against the same live prefix as the sidecar. A bad mid-chain read invalidates
    // resident KV; callers fall back to another candidate or a cold prefill.
    bool do_slot_restore(server_slot & slot, const std::vector<std::string> & paths,
                         const server_tokens & request, size_t count, const std::vector<auto_spec_file_info> * infos = nullptr) {
        try {
            if (paths.empty() || !count || count > (size_t)slot.n_ctx || count >= request.size()) {
                return false;
            }
            const auto & ids = request.get_cell_tokens();
            llama_tokens header(count);
            size_t prev = 0;
            for (size_t i = 0; i < paths.size(); ++i) {
                size_t n = 0;
                uint64_t node = 0; uint32_t expected = 0;
                if (!slot_save_parse_node_id(paths[i], node, expected) || expected <= prev || expected > count ||
                    auto_payload_rejected(paths[i])) {
                    if (!infos) { slot.prompt_clear(); }
                    return false;
                }
                const auto before = auto_payload_stat(paths[i]);
                // The exact rejected link is invalid, not necessarily its child or other branches.
                const size_t nread = llama_state_seq_load_file_ext(ctx_tgt, paths[i].c_str(), slot.id,
                        i ? LLAMA_STATE_SEQ_FLAGS_NO_CLEAR : 0, header.data(), header.size(), &n);
                if (!nread || (infos && nread != (*infos)[i].target_bytes) || n != expected || !std::equal(header.begin(),header.begin()+n,ids.begin()) ||
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != request.pos_next(n) - 1) {
                    auto_payload_reject(paths[i], before);
                    if (!infos) { slot.prompt_clear(); }
                    return false;
                }
                prev = n;
            }
            if (prev != count || llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != request.pos_next(count) - 1) {
                if (!infos) { slot.prompt_clear(); }
                return false;
            }
            // Metadata only: prompt_clear() also erases KV and would undo the restore.
            slot.prompt.clear();
            slot.prompt.tokens = request.clone();
            slot.prompt.tokens.keep_first(count);
            slot.prompt.lora = slot.lora;
            return true;
        } catch (const std::exception & exc) {
            SLT_WRN(slot, "auto-restore: discarded inconsistent state: %s\n", exc.what());
            if (!infos) { slot.prompt_clear(); }
            return false;
        }
    }

    enum class auto_restore_result { rejected, loaded, slot_lost };

    // Verify persisted tokens, media identity and fingerprint before touching the slot.
    // Rejection preserves RAM; a failed load after clearing the resident KV does not.
    auto_restore_result auto_restore_into_slot(server_slot & slot, const auto_cache_entry & cand,
                               const server_tokens & req, int n_keep_mem, bool unpaired, int repair_last = -1) {
        if ((slot.can_speculate() && !auto_spec_layout) || (auto_spec_layout && req.has_media())) { return auto_restore_result::rejected; }
        // Hold the writer lock across all opens for this paired transaction. A peer replacing
        // the deterministic name between byte verification and native load must not mix two states.
        std::unique_ptr<slot_save_store_lock> read_lock;
        if (auto_spec_layout) {
            read_lock = std::make_unique<slot_save_store_lock>(params_base.slot_save_path);
            if (!read_lock->ok()) { return auto_restore_result::rejected; }
        }
        if (auto_payload_rejected(cand.state_path)) { return auto_restore_result::rejected; }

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
        // The target recomputes at least one token for logits. On exact-prompt regenerate,
        // select the preceding disk checkpoint instead of rewinding an unrewindable recurrent state.
        if (disk_toks.empty() || disk_toks.size() >= req.size() ||
            (slot.task->n_tokens_shared > 0 && disk_toks.size() > (size_t)slot.task->n_tokens_shared)) { return auto_restore_result::rejected; }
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
        const bool semantic_pair = repair_last > 0 && unpaired && n_keep_mem > 0 &&
            n_keep_disk <= repair_last && (int64_t)n_keep_disk >= (int64_t)n_keep_mem - 64;
        if (!semantic_pair && !auto_disk_wins(n_keep_disk, n_keep_mem, B, unpaired)) {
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
                if (auto_payload_rejected(parent_path)) { return auto_restore_result::rejected; }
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
        if (auto_spec_layout) {
            auto_hot_rollback rollback;
            bool mutated = false;
            try {
                std::vector<uint8_t> draft, aux;
                std::vector<auto_spec_file_info> infos(chain.size());
                const size_t lim = auto_draft_limit();
                for (size_t i = 0; i < chain.size(); ++i) {
                    const auto generation = auto_payload_stat(chain[i]);
                    uint64_t hash = 0;
                    uint32_t count = 0;
                    if (!slot_save_parse_node_id(chain[i], hash, count)) { return auto_restore_result::rejected; }
                    const auto id = auto_spec_id(count, hash);
                    const bool ok = i+1 == chain.size()
                            ? auto_spec_file_read(chain[i], id, lim, auto_aux_limit, infos[i], draft, aux)
                            : auto_spec_file_verify(chain[i], id, lim, auto_aux_limit, infos[i]);
                    if (!ok) {
                        auto_payload_reject(chain[i], generation);
                        return auto_restore_result::rejected;
                    }
                }
                const auto pos = req.pos_next(disk_toks.size()) - 1;
                if (!common_speculative_disk_validate(spec.get(), slot.id, pos, aux)) {
                    auto_payload_reject(cand.state_path, auto_payload_stat(cand.state_path));
                    return auto_restore_result::rejected;
                }
                auto_spec_sync();
                auto_maybe_backup(slot, n_keep_mem, rollback);
                mutated = true;
                auto_spec_clear(slot);
                if (!do_slot_restore(slot, chain, req, disk_toks.size(), &infos)) {
                    throw std::runtime_error("native target/draft/carry restore refused");
                }
                if ((!common_speculative_disk_shared_kv(spec.get()) && !auto_install_seq_bytes(ctx_dft, slot.id, draft)) ||
                        !common_speculative_disk_restore(spec.get(), slot.id, pos, aux)) {
                    auto_payload_reject(cand.state_path, auto_payload_stat(cand.state_path));
                    throw std::runtime_error("native target/draft/carry restore refused");
                }
                SLT_INF(slot, "auto-restore: accepted paired speculative state mode=%u, draft=%zu, aux=%zu, pos=%d\n",
                        (unsigned)common_speculative_disk_mode(spec.get()), draft.size(), aux.size(), (int)pos);
            } catch (const std::exception & exc) {
                if (!mutated) { return auto_restore_result::rejected; }
                auto_spec_clear(slot);
                if (rollback.valid && auto_install_seq_bytes(ctx_tgt, slot.id, rollback.target) &&
                        (common_speculative_disk_shared_kv(spec.get()) || auto_install_seq_bytes(ctx_dft, slot.id, rollback.draft)) &&
                        common_speculative_disk_restore(spec.get(), slot.id, rollback.pos, rollback.aux)) {
                    slot.prompt = std::move(rollback.prompt);
                    SLT_WRN(slot, "auto-restore: %s; restored original live sequence\n", exc.what());
                    return auto_restore_result::rejected;
                }
                auto_spec_clear(slot);
                SLT_WRN(slot, "auto-restore: %s; cleared target, draft and carry; retry or prefill cold\n", exc.what());
                return auto_restore_result::slot_lost;
            }
        } else {
            slot.prompt_clear();
            if (!do_slot_restore(slot, chain, req, disk_toks.size())) {
                SLT_WRN(slot, "auto-restore: disk load failed after clearing resident KV, file=%s\n", cand.state_path.c_str());
                return auto_restore_result::slot_lost;
            }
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
    bool auto_save_slot_if_useful(server_slot & slot, size_t prefix_tokens = SIZE_MAX, bool queue_background = false, bool historical = false, bool prospective = false) {
        try {
            return auto_save_slot_impl(slot, prefix_tokens, queue_background, historical, prospective);
        } catch (const std::exception & exc) {
            SLT_WRN(slot, "auto-save skipped: %s\n", exc.what());
            return false;
        }
    }

    bool auto_save_slot_impl(server_slot & slot, size_t prefix_tokens, bool queue_background, bool historical, bool prospective) {
        if (!auto_cache_enabled() || !slot.prompt.disk_prefix_valid || (auto_spec_layout && slot.prompt.tokens.has_media())) { return false; }
        // A persisted state describes precisely the same live KV prefix as its token list.
        // Never relabel a partially cancelled prefill or a final, not-yet-decoded sample.
        if (slot.prompt.tokens.empty() ||
                (prefix_tokens != SIZE_MAX && prefix_tokens != slot.prompt.tokens.size()) ||
                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) != slot.prompt.tokens.pos_next() - 1) {
            return false;
        }
        if (prefix_tokens == SIZE_MAX && slot.auto_disk_checkpoint_published) {
            // A queued write is not a published checkpoint; a quota / IO failure
            // must not suppress the ordinary final save. Synchronize only this path.
            std::unique_lock<std::mutex> lk(auto_writer_mtx);
            auto_writer_cv.wait(lk, [this]{ return !auto_writer_busy; });
            if (slot.auto_disk_checkpoint_published->load()) { return false; }
        }
        // exclusions reuse the existing guards. NOTE: an idle slot has already been reset(), so
        // `slot.task` is null here — the just-finished task survives as `slot.task_prev`. Use it for
        // the generative check (COMPLETION/INFILL only). Media identity is extracted per request;
        // an identity-less placeholder can never be verified later and is therefore not persisted.
        const auto & wtask = slot.task ? slot.task : slot.task_prev;
        if (!wtask || (auto_spec_layout && wtask->tokens.has_media()) || !wtask->need_sampling() || wtask->is_stateless() || slot.preempt_is_out() || slot.preempt_reprefill || !wtask->params.cache_prompt) {
            return false;
        }
        // The fingerprint captures the GLOBAL LoRA set; refuse to persist a snapshot taken under a
        // per-request adapter override that differs from it (invariant 3). (Conservative: a future version
        // could fold the slot's adapters into the snapshot fingerprint instead.)
        if (auto_has_active_alora(slot.lora) || auto_has_active_alora(slot.prompt.lora) ||
                !are_lora_equal(slot.lora, params_base.lora_adapters) ||
                !are_lora_equal(slot.prompt.lora, params_base.lora_adapters)) {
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
        // Finish the previous mark before snapshot capture. Never drop a semantic mark merely
        // because its predecessor is still being written; at most one copy is retained.
        {
            std::unique_lock<std::mutex> lk(auto_writer_mtx);
            auto_writer_cv.wait(lk, [this]{ return !auto_writer_busy; });
        }
        uint64_t prefix_hash = 0;
        const auto bhs = auto_block_hashes(toks, media, params_base.slot_save_block,
                                           cur_fp.fp_model, cur_fp.fp_mmproj, &prefix_hash);
        if (bhs.empty()) {
            return false;
        }
        // A block hash omits the final partial block. The filename, parent link and
        // duplicate check must identify the entire prefix or two branches can collide.
        const uint64_t full_hash = prefix_hash;
        {
            std::lock_guard<std::mutex> lk(auto_idx.mtx);
            const auto it = auto_idx.by_prefix.find(prefix_hash);
            if (it != auto_idx.by_prefix.end()) {
                for (const auto & c : it->second) {
                    model_fp fp; llama_tokens disk_tokens; std::vector<server_media_record> disk_media;
                    uint64_t parent = 0; uint32_t lo = 0;
                    std::error_code ec;
                    if (c.n_tokens != toks.size() || !auto_pair_shape_ok(c.state_path, prefix_hash, c.n_tokens) || auto_payload_rejected_locked(c.state_path) || !std::filesystem::is_regular_file(c.state_path, ec) ||
                        !slot_meta_read(c.state_path, fp, disk_tokens, &parent, &lo, nullptr, &disk_media) ||
                        !(fp == cur_fp) || parent || lo || disk_tokens != toks || disk_media.size() != media.size()) { continue; }
                    bool match = true;
                    for (size_t i=0; i<media.size(); ++i) {
                        const auto & a=media[i], & b=disk_media[i];
                        if (a.start_idx!=b.start_idx || a.n_tokens!=b.n_tokens || a.n_pos!=b.n_pos ||
                            a.nx!=b.nx || a.ny!=b.ny || a.is_audio!=b.is_audio || a.id!=b.id) { match=false; break; }
                    }
                    if (match) {
                        if (historical && slot.auto_disk_checkpoint_published) { slot.auto_disk_checkpoint_published->store(true); }
                        return true;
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
                // Resolve the exact, byte-verified parent by its full-prefix file identity.
                if (!slot_save_parse_node_id(cand.state_path, parent_id, parent_hi) || parent_hi != parent_size || !parent_id) { continue; }
                if (!auto_parent_chain_usable(cand.state_path, parent_id, parent_hi)) { continue; }
                have_parent = true;
                break; // deepest (longest-first) strict-prefix parent
            }
        }

        const std::string fname = have_parent
            ? auto_delta_state_filename(full_hash, toks.size())
            : auto_state_filename(full_hash, toks.size());
        {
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
            job.prospective = prospective;
            if (historical) { job.historical_published = slot.auto_disk_checkpoint_published; }
            job.fp = cur_fp;
            job.toks = std::move(toks);
            job.media = std::move(media);
            job.prefix_hash = prefix_hash;
            job.have_parent = have_parent;
            job.parent_id = parent_id;
            job.parent_hi = parent_hi;
            size_t draft_size = 0;
            if (auto_spec_layout) {
                auto_spec_sync();
                const auto pos = slot.prompt.tokens.pos_next() - 1;
                job.spec_id = auto_spec_id(job.toks.size(), prefix_hash);
                if (!common_speculative_disk_capture(spec.get(), slot.id, pos, job.spec_aux) ||
                        job.spec_aux.size() > auto_aux_limit) {
                    SLT_WRN(slot, "auto-save: no complete speculative state at pos=%d; skipped\n", (int)pos);
                    return false;
                }
                if (!common_speculative_disk_shared_kv(spec.get())) {
                    draft_size = llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                    if (!draft_size || draft_size > auto_draft_limit()) { return false; }
                }
            }
            // Avoid copying multi-GB KV merely to discover an optional future
            // F mark cannot fit. Writer rechecks the exact actual bytes under
            // the same store lock; the preflight cannot evict anything.
            if (prospective) {
                const auto bytes = slot_save_estimate_unit_bytes(state_size, job.toks.size(), job.media, job.have_parent,
                    auto_spec_layout ? auto_spec_file_extra_bytes(draft_size, job.spec_aux.size()) : 0);
                slot_save_store_lock lock(params_base.slot_save_path);
                if (!lock.ok() || !slot_save_reserve(params_base.slot_save_path, params_base.slot_save_max_count,
                        params_base.slot_save_max_bytes, fname, bytes, job.parent_id, job.parent_hi, /*allow_eviction=*/false)) {
                    SLT_INF(slot, "auto-save: optional assistant-start checkpoint %zu skipped (no free quota)\n", job.toks.size());
                    return false;
                }
            }
            if (draft_size && !auto_read_seq_bytes(ctx_dft, slot.id, auto_draft_limit(), job.draft_state)) {
                SLT_WRN(slot, "auto-save: failed to capture draft state at %zu tokens\n", job.toks.size());
                return false;
            }
            job.state_data.resize(state_size);
            const size_t ncopy = have_parent
                ? llama_state_seq_get_data_range(ctx_tgt, job.state_data.data(), job.state_data.size(),
                                                 slot.id, range_lo, -1)
                : llama_state_seq_get_data_ext(ctx_tgt, job.state_data.data(), job.state_data.size(), slot.id, 0);
            if (ncopy != job.state_data.size()) {
                SLT_WRN(slot, "%s", "auto-save: failed to capture background snapshot data\n");
                return false;
            }
            if (!queue_background) { return auto_publish_snapshot(std::move(job)); }
            if (!auto_enqueue_snapshot(std::move(job))) {
                // A single active blob is deliberate: keep the prompt path moving and
                // never accumulate three additional full-state copies in host RAM.
                SLT_WRN(slot, "%s", "auto-save: background writer unavailable\n");
                return false;
            }
            SLT_INF(slot, "auto-save: checkpoint snapshot handed to background writer (tokens=%zu)\n",
                    prefix_tokens);
            return true;
        }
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
