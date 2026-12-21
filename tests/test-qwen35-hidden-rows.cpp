#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
enum class outputs { none, last, all };

constexpr int n_tokens = 72;
constexpr int n_ubatch = 64;

bool wants_output(outputs mode, int i) {
    return mode == outputs::all || (mode == outputs::last && i == n_tokens - 1);
}

bool decode(llama_context * ctx, int n_vocab, int n_embd, bool mtp, outputs mode) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    std::vector<float> state(mtp ? size_t(n_tokens)*n_embd : 0);
    for (llama_pos pos = 0; pos < n_tokens; ++pos) {
        const auto token = (3 + 17*pos) % n_vocab;
        const auto idx = llama_batch_ext_add_token(batch.get(), 0, token);
        if (idx != pos || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, wants_output(mode, pos))) {
            return false;
        }
        if (mtp) {
            float * row = state.data() + pos*n_embd;
            for (int j = 0; j < n_embd; ++j) {
                row[j] = std::sin(0.13f*(pos + 1) + 0.23f*j);
            }
            if (!llama_batch_ext_set_embd_state(batch.get(), idx, {row, 1, size_t(n_embd)})) {
                return false;
            }
        }
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    llama_synchronize(ctx);
    if (rc != 0) {
        std::fprintf(stderr, "decode failed: %d\n", rc);
    }
    return rc == 0;
}

bool equal_row(const char * kind, const float * values, const float * reference, int width, int row) {
    if (!values || !reference) {
        std::fprintf(stderr, "%s[%d]: missing row\n", kind, row);
        return false;
    }
    bool nonzero = false;
    for (int j = 0; j < width; ++j) {
        const float ref = reference[j];
        const float v = values[j];
        nonzero |= ref != 0.f;
        if (!std::isfinite(ref) || !std::isfinite(v) || std::abs(v - ref) > 5.e-4f + 2.e-4f*std::abs(ref)) {
            std::fprintf(stderr, "%s[%d,%d]: got %.8g, expected %.8g\n", kind, row, j, v, ref);
            return false;
        }
    }
    if (!nonzero) {
        std::fprintf(stderr, "%s[%d]: degenerate reference row\n", kind, row);
    }
    return nonzero;
}

bool run(llama_model * model, bool mtp, bool pre, bool nextn, bool masked) {
    auto params = llama_context_default_params();
    params.n_ctx           = 256;
    params.n_batch         = 128;
    params.n_ubatch        = n_ubatch;
    params.n_threads       = 2;
    params.n_threads_batch = 2;
    params.ctx_type        = mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.pooling_type    = LLAMA_POOLING_TYPE_NONE;

    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx || llama_n_ubatch(ctx.get()) != n_ubatch) {
        return false;
    }
    llama_set_embeddings_pre_norm(ctx.get(), pre);
    llama_set_embeddings_nextn(ctx.get(), nextn, masked);

    const int n_embd  = llama_model_n_embd(model);
    const int n_nextn = llama_model_n_embd_nextn(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (!decode(ctx.get(), n_vocab, n_embd, mtp, outputs::all)) {
        return false;
    }

    auto snapshot = [](const float * start, int width) {
        return start ? std::vector<float>(start, start + size_t(n_tokens)*width) : std::vector<float>{};
    };
    const auto ref_logits = snapshot(llama_get_logits(ctx.get()), n_vocab);
    const auto ref_pre    = pre   ? snapshot(llama_get_embeddings_pre_norm(ctx.get()), n_embd) : std::vector<float>{};
    const auto ref_nextn  = nextn ? snapshot(llama_get_embeddings_nextn(ctx.get()), n_nextn)   : std::vector<float>{};
    if (ref_logits.empty() || (pre && ref_pre.empty()) || (nextn && ref_nextn.empty())) {
        return false;
    }
    if (mtp && pre && !nextn) {
        // Enabling pre-norm alone must work on the very first graph compute without
        // a reserve. In the control context, enabling NextN forces a fresh reserve.
        llama_context_ptr control(llama_init_from_model(model, params));
        if (!control) {
            return false;
        }
        llama_set_embeddings_pre_norm(control.get(), true);
        llama_set_embeddings_nextn(control.get(), true, false);
        if (!decode(control.get(), n_vocab, n_embd, mtp, outputs::all)) {
            return false;
        }
        for (int i = 0; i < n_tokens; ++i) {
            if (!equal_row("cold MTP pre-norm", ref_pre.data() + i*n_embd,
                           llama_get_embeddings_pre_norm_ith(control.get(), i), n_embd, i)) {
                return false;
            }
        }
        std::puts("cold pre-norm-only MTP matches a freshly reserved control PASS");
    }
    for (auto mode : {outputs::none, outputs::last, outputs::all}) {
        // Reserve can reuse its host buffer; poison it so missing writes cannot pass by
        // returning the previous decode's hidden rows.
        if (nextn && !masked) {
            auto * data = llama_get_embeddings_nextn(ctx.get());
            if (!data) {
                return false;
            }
            std::fill_n(data, size_t(n_tokens)*n_nextn, 12345.f);
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        if (!decode(ctx.get(), n_vocab, n_embd, mtp, mode)) {
            return false;
        }

        for (int i = 0; i < n_tokens; ++i) {
            if (pre && !equal_row("pre-norm", llama_get_embeddings_pre_norm_ith(ctx.get(), i), ref_pre.data() + i*n_embd, n_embd, i)) {
                return false;
            }
            if (nextn && (!masked || wants_output(mode, i)) &&
                    !equal_row("NextN", llama_get_embeddings_nextn_ith(ctx.get(), i), ref_nextn.data() + i*n_nextn, n_nextn, i)) {
                return false;
            }
            if (wants_output(mode, i) &&
                    !equal_row("logits", llama_get_logits_ith(ctx.get(), i), ref_logits.data() + i*n_vocab, n_vocab, i)) {
                return false;
            }
        }
        std::printf("mtp=%d pre=%d nextn=%d masked=%d outputs=%s PASS\n",
                    mtp, pre, nextn, masked, mode == outputs::none ? "none" : mode == outputs::last ? "last" : "all");
    }
    if (mtp && pre) {
        // Mirror MTP drafting/prompt sync: keep the NextN flags and logits shape
        // fixed, toggling only pre-norm without asking the scheduler to reserve.
        for (bool enabled : {false, true}) {
            llama_set_embeddings_pre_norm(ctx.get(), enabled);
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            if (!decode(ctx.get(), n_vocab, n_embd, mtp, outputs::all) ||
                    (!enabled && llama_get_embeddings_pre_norm(ctx.get()))) {
                return false;
            }
            for (int i = 0; i < n_tokens; ++i) {
                if (enabled && !equal_row("MTP pre-norm after toggling", llama_get_embeddings_pre_norm_ith(ctx.get(), i),
                                          ref_pre.data() + i*n_embd, n_embd, i)) {
                    return false;
                }
                if (nextn && !equal_row("MTP NextN after pre-norm toggle", llama_get_embeddings_nextn_ith(ctx.get(), i),
                                        ref_nextn.data() + i*n_nextn, n_nextn, i)) {
                    return false;
                }
            }
        }
        std::printf("MTP pre-norm off/on across identical graph shape, nextn=%d masked=%d PASS\n", nextn, masked);
    }
    return true;
}
// Two sequence-major blocks are split across physical ubatches and reinterleaved by
// the recurrent scheduler. The first per-row getter must restore input order itself.
bool check_sequence_order(llama_model * model, bool masked) {
    constexpr int n_seq_tokens = 32;
    auto params = llama_context_default_params();
    params.n_ctx           = 512;
    params.n_batch         = 128;
    params.n_ubatch        = 32;
    params.n_seq_max       = 2;
    params.n_threads       = 2;
    params.n_threads_batch = 2;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx) {
        return false;
    }
    llama_set_embeddings_pre_norm(ctx.get(), true);
    llama_set_embeddings_nextn(ctx.get(), true, masked);
    const int d_pre   = llama_model_n_embd(model);
    const int d_nextn = llama_model_n_embd_nextn(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto decode_seqs = [&](int first, int end) {
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        for (int seq = first; seq < end; ++seq) {
            for (llama_pos pos = 0; pos < n_seq_tokens; ++pos) {
                const auto token = (20 + 60*seq + pos) % n_vocab;
                const auto idx = llama_batch_ext_add_token(batch.get(), seq, token);
                if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                        !llama_batch_ext_set_output_logits(batch.get(), idx, pos == n_seq_tokens - 1)) {
                    return false;
                }
            }
        }
        return llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };

    if (!decode_seqs(0, 2)) {
        return false;
    }
    std::vector<float> batched_pre(2*n_seq_tokens*d_pre), batched_nextn(2*n_seq_tokens*d_nextn);
    for (int i = 0; i < 2*n_seq_tokens; ++i) {
        // Deliberately do not fetch bulk rows or logits before this getter.
        const auto * h = llama_get_embeddings_pre_norm_ith(ctx.get(), i);
        if (!h) {
            return false;
        }
        std::copy_n(h, d_pre, batched_pre.data() + i*d_pre);
        if (!masked || i % n_seq_tokens == n_seq_tokens - 1) {
            const auto * n = llama_get_embeddings_nextn_ith(ctx.get(), i);
            if (!n) {
                return false;
            }
            std::copy_n(n, d_nextn, batched_nextn.data() + i*d_nextn);
        }
    }

    for (int seq = 0; seq < 2; ++seq) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        if (!decode_seqs(seq, seq + 1)) {
            return false;
        }
        for (int pos = 0; pos < n_seq_tokens; ++pos) {
            const int row = seq*n_seq_tokens + pos;
            if (!equal_row("split sequence pre-norm", llama_get_embeddings_pre_norm_ith(ctx.get(), pos),
                           batched_pre.data() + row*d_pre, d_pre, row)) {
                return false;
            }
            if ((!masked || pos == n_seq_tokens - 1) &&
                    !equal_row("split sequence NextN", llama_get_embeddings_nextn_ith(ctx.get(), pos),
                               batched_nextn.data() + row*d_nextn, d_nextn, row)) {
                return false;
            }
        }
    }
    std::printf("split sequence-major order, masked=%d PASS\n", masked);
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2 && !(argc == 3 && std::strcmp(argv[2], "mtp") == 0)) {
        std::fprintf(stderr, "usage: %s QWEN35_OR_QWEN35MOE.gguf [mtp]\n", argv[0]);
        return 2;
    }
    const bool mtp = argc == 3;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mtp = mtp;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    if (!model || (mtp && llama_model_n_layer_nextn(model.get()) < 1)) {
        return 1;
    }
    bool ok = true;
    for (bool pre : {false, true}) {
        ok &= run(model.get(), mtp, pre, false, false);
        ok &= run(model.get(), mtp, pre, true,  false);
        ok &= run(model.get(), mtp, pre, true,  true);
    }
    if (!mtp) {
        ok &= check_sequence_order(model.get(), false);
        ok &= check_sequence_order(model.get(), true);
    }
    model.reset();
    llama_backend_free();
    return ok ? 0 : 1;
}
