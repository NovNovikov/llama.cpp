// Private identity extension for automatic disk snapshots carrying a live draft.
// The caller mixes the returned value into the existing target fingerprint only
// when a supported initialized speculative implementation is present. Non-spec
// checkpoints keep their old namespace and format.
#pragma once

#include "server-auto-model-files.h"
#include "common.h"
#include "llama.h"
#include "../../src/llama-ext.h"

#include <cstdlib>
#include <cstring>

// actual_mode describes the initialized implementation, not just the CLI alias:
// "draft-dflash" can create DFlash2, DSpark (including Inkling2), or LiliCorr.
// Mode capability/host-state serialization is a separate gate; a fingerprint
// alone is not evidence that the implementation is safe to restore.
static bool auto_spec_identity_hash(const common_params & params,
        llama_context * ctx_tgt, llama_context * ctx_dft,
        common_speculative_type actual_mode, uint64_t & out) {
    out = 0;
    try {
        if (!ctx_tgt || !ctx_dft || ctx_tgt == ctx_dft ||
            !llama_get_model(ctx_tgt) || !llama_get_model(ctx_dft) ||
            actual_mode <= COMMON_SPECULATIVE_TYPE_NONE || actual_mode >= COMMON_SPECULATIVE_TYPE_COUNT) {
            return false;
        }
        const auto & spec = params.speculative;
        const auto & draft = spec.draft;
        // Check the contexts that actually feed common_speculative's process hook.
        if (draft.ctx_tgt != ctx_tgt || draft.ctx_dft != ctx_dft || spec.types.empty()) {
            return false;
        }
        const auto * tgt = llama_get_model(ctx_tgt);
        const auto * dft = llama_get_model(ctx_dft);
        const auto variant = llama_model_dflash_variant(dft);
        switch (actual_mode) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                if (variant != LLAMA_DFLASH_VARIANT_NONE) { return false; }
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                if (variant != LLAMA_DFLASH_VARIANT_DFLASH) { return false; }
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                if (variant != LLAMA_DFLASH_VARIANT_DFLASH2) { return false; }
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                if (variant != LLAMA_DFLASH_VARIANT_DSPARK) { return false; }
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                if (variant != LLAMA_DFLASH_VARIANT_LILICORR) { return false; }
                break;
            default:
                return false;
        }

        uint64_t target_files = 0;
        uint64_t draft_files = 0;
        if (!auto_model_files_identity_hash(params, target_files)) { return false; }
        const bool external = spec.has_dft();
        if (external) {
            // The real draft loader takes the same KV metadata overrides as the
            // main model (common_base_params_to_speculative inherits them).
            common_params draft_file_params;
            draft_file_params.model = draft.mparams;
            draft_file_params.kv_overrides = params.kv_overrides;
            if (tgt == dft || !auto_model_files_identity_hash(draft_file_params, draft_files)) {
                return false;
            }
        } else {
            // Embedded NextN/MTP: same loaded model object, different context /
            // layer filtering. Borrowing weights from a separate model is not
            // equivalent to this case, even if its path has the same basename.
            if (actual_mode != COMMON_SPECULATIVE_TYPE_DRAFT_MTP || tgt != dft) { return false; }
            draft_files = target_files;
        }

        uint64_t hash = UINT64_C(0xcbf29ce484222325);
        const auto mix = [&](uint64_t x) {
            for (int i = 0; i < 8; ++i) {
                hash ^= (uint8_t) (x >> (i * 8));
                hash *= UINT64_C(0x100000001b3);
            }
        };
        const auto mix_str = [&](const char * value) {
            if (!value) {
                mix(UINT64_MAX); // distinguish an absent environment variable
                return;
            }
            const size_t n = std::strlen(value);
            mix(n);
            for (size_t i = 0; i < n; ++i) {
                hash ^= (uint8_t) value[i];
                hash *= UINT64_C(0x100000001b3);
            }
        };
        const auto mix_f32 = [&](float f) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            mix(bits);
        };
        const auto mix_f64 = [&](double f) {
            uint64_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            mix(bits);
        };

        // Bump when the speculative persistence contract changes independently
        // of the ordinary state format.
        mix_str("llama-auto-spec-id-v1");
        mix(actual_mode);
        mix((uint64_t) (int64_t) variant);
        mix(external);
        mix(target_files);
        mix(draft_files);
        // ctx_other is set for DFlash feature/device transfer too. Only MTP
        // with this pairing uses the Gemma4 shared KV; never use pointer equality
        // alone to classify all modes as shared.
        const bool paired = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        mix(paired);
        mix(actual_mode == COMMON_SPECULATIVE_TYPE_DRAFT_MTP && paired);

        for (const auto * model : { tgt, dft }) {
            char desc[256] = {};
            llama_model_desc(model, desc, sizeof(desc));
            mix_str(desc);
            mix(llama_model_size(model));
            mix(llama_model_n_params(model));
            mix(llama_model_n_layer(model));
            mix(llama_model_n_layer_nextn(model));
            mix(llama_model_n_embd(model));
            mix(llama_model_n_embd_inp(model));
            mix(llama_model_n_embd_out(model));
            mix(llama_vocab_n_tokens(llama_model_get_vocab(model)));
            mix(llama_model_n_swa(model));
            const uint32_t n_taps = llama_model_target_layer_ids_n(model);
            const auto * taps = llama_model_target_layer_ids(model);
            if (n_taps && !taps) { return false; }
            mix(n_taps);
            for (uint32_t i = 0; i < n_taps; ++i) {
                mix((uint32_t) taps[i]);
            }
        }
        // Model metadata controls architecture, block/selector shape and SWA.
        // Actual memory layouts and resolved rope settings, not just CLI flags,
        // are independently constrained on BOTH contexts.
        for (const auto * ctx : { ctx_tgt, ctx_dft }) {
            mix(llama_state_seq_compat_id(ctx));
            mix(llama_n_ctx(ctx));
            mix(llama_n_ctx_seq(ctx));
            mix(llama_n_batch(ctx));
            mix(llama_n_ubatch(ctx));
            mix(llama_n_seq_max(ctx));
            mix(llama_n_rs_seq(ctx));
            mix(llama_get_causal_attn(ctx));
            llama_context_rope_params rope = {};
            llama_context_get_rope_params(ctx, &rope);
            mix((uint64_t) (int64_t) rope.rope_scaling_type);
            mix_f32(rope.rope_freq_base);
            mix_f32(rope.rope_freq_scale);
            mix_f32(rope.yarn_ext_factor);
            mix_f32(rope.yarn_attn_factor);
            mix_f32(rope.yarn_beta_fast);
            mix_f32(rope.yarn_beta_slow);
            mix(rope.yarn_orig_ctx);
        }

        mix(params.cache_type_k);
        mix(params.cache_type_v);
        mix(draft.cache_type_k);
        mix(draft.cache_type_v);
        mix(params.swa_full);
        mix(params.kv_unified);
        mix(params.ctx_shift);
        mix(params.load_mtp);
        mix(params.flash_attn_type);
        mix(draft.n_max);
        mix(draft.n_min);
        mix_f32(draft.p_min);
        mix_f32(draft.p_split);
        mix(draft.backend_sampling);
        mix(draft.probabilistic);
        mix(draft.adaptive);
        mix_f64(spec.synth_len);
        mix(spec.synth_rates.size());
        for (const double rate : spec.synth_rates) { mix_f64(rate); }

        // Hash configured mode list, preserving order even when current
        // initialization internally sorts by priority. A separate capability
        // gate must reject unsupported combinations / host data.
        mix(spec.types.size());
        for (const auto mode : spec.types) { mix(mode); }
        mix(common_params_speculative::extend_rows());
        for (const char * name : {
                "LLAMA_SPEC_EXTEND", "LLAMA_SPEC_EXTEND_MATCH", "LLAMA_SPEC_EXTEND_WINDOW",
                "LLAMA_MTP_ASYNC_HROWS", "LLAMA_MTP_OVERLAP_TARGET", "LLAMA_MTP_DRAFT_FALLBACK",
                "LLAMA_MTP_DRAFT_VOCAB", "LLAMA_MTP_DRAFT_HEAD_VIEW", "LLAMA_MTP_DRAFT_HEAD_PARTIAL",
                "LLAMA_MTP_DRAFT_HEAD_MIN_FREE_MIB", "LLAMA_MTP_IDX_DENSE", "LLAMA_MTP_KV_ONLY",
                "LLAMA_MTP_VERIFY_KV", "LLAMA_MTP_PROMPT_TAIL", "LLAMA_MTP_KV_WINDOW_FIRST", "LLAMA_MOE_LAYER_MAJOR_NEXTN", "LLAMA_MOE_LAYER_MAJOR_NODRAFT",
                "LLAMA_MOE_CACHE_SKIP_MTP", "LLAMA_MOE_CACHE_AUTO_DRAFT_RESIDENT",
                "LLAMA_DFLASH_DEV", "LLAMA_DFLASH_NO_GAP_FILL", "LLAMA_DFLASH_PROMPT_TAIL", "LLAMA_DFLASH2_ADAPT",
                "LLAMA_DFLASH2_ADAPT_COST", "LLAMA_DFLASH2_ADAPT_DWELL", "LLAMA_DFLASH2_CONV_FUSE",
                "LLAMA_DFLASH2_HC_MEAN", "LLAMA_DFLASH2_HEAD_VIEW",
                "LLAMA_DSPARK_ANCHOR_CONT", "LLAMA_DSPARK_GREEDY_ARGMAX" }) {
            mix_str(name);
            mix_str(std::getenv(name));
        }
        // Target adapter identities, metadata overrides, control vectors, and
        // build ID are already part of the caller's existing target hash.
        // Do not replace that fingerprint by this value.
        out = hash ? hash : UINT64_C(1);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}
