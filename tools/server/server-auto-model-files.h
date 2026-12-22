// Private helper for the automatic KV cache. Resolve the same ordered set of
// target-weight files as common_model_load() / llama_model_loader. Hashing only
// the first GGUF misses changes to later shards (including external PLE weights).
#pragma once

#include "common.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

// The bool is authoritative: any unresolved model identity must disable automatic
// disk reuse (and writing) for this model. Never substitute a best-effort
// fingerprint for an incomplete path set. This reads the first GGUF header and
// file metadata only, not the large model tensors.
static bool auto_model_files_identity_hash(const common_params & params, uint64_t & out) {
    out = 0;
    try {
        const auto & model = params.model;
        if (model.path.empty()) {
            return false;
        }
        // Split overrides can change the loader's actual split discovery.
        for (const auto & item : params.kv_overrides) {
            if (std::strcmp(item.key, "split.no") == 0 || std::strcmp(item.key, "split.count") == 0) {
                return false;
            }
        }

        auto paths = model.get_paths(); // main file followed by distinct explicit shards
        const gguf_init_params gguf_params = { true, nullptr };
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
                gguf_init_from_file(model.path.c_str(), gguf_params), gguf_free);
        if (!gguf) {
            return false;
        }

        const int64_t count_key = gguf_find_key(gguf.get(), "split.count");
        uint16_t n_split = 0;
        if (count_key != -1) {
            if (gguf_get_kv_type(gguf.get(), count_key) != GGUF_TYPE_UINT16) {
                return false;
            }
            n_split = gguf_get_val_u16(gguf.get(), count_key);
        }

        if (n_split > 1) {
            const int64_t no_key = gguf_find_key(gguf.get(), "split.no");
            if (no_key == -1 || gguf_get_kv_type(gguf.get(), no_key) != GGUF_TYPE_UINT16 ||
                gguf_get_val_u16(gguf.get(), no_key) != 0) {
                return false;
            }

            std::vector<char> buf(model.path.size() + 1, '\0');
            const int32_t prefix_len = llama_split_prefix(buf.data(), buf.size(), model.path.c_str(), 0, n_split);
            if (prefix_len > 0) {
                // Standard filenames: discover the backbone by filename, then let
                // explicit alternate-directory paths replace matching backbone
                // entries, and append explicit extras, as the loader does.
                const std::string prefix(buf.data(), prefix_len);
                std::vector<std::string> backbone;
                backbone.reserve(n_split);
                for (uint16_t i = 0; i < n_split; ++i) {
                    const int32_t len = llama_split_path(buf.data(), buf.size(), prefix.c_str(), i, n_split);
                    if (len <= 0 || (size_t) len >= buf.size()) {
                        return false;
                    }
                    backbone.emplace_back(buf.data(), len);
                }
                std::vector<std::string> extras;
                auto basename = [](const std::string & p) { return p.substr(p.find_last_of("/\\") + 1); };
                for (const auto & p : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return basename(b) == basename(p);
                    });
                    if (it != backbone.end()) {
                        *it = p;
                    } else {
                        extras.push_back(p);
                    }
                }
                // The loader initially opens the main path, even if a duplicate
                // basename is later supplied as an alternate. Fail closed here.
                if (backbone.front() != model.path) {
                    return false;
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                // Non-standard filenames require the ordered full shard list.
                return false;
            }
        }

        if (paths.empty() || paths.size() > UINT16_MAX) {
            return false;
        }
        uint64_t hash = UINT64_C(0xcbf29ce484222325);
        auto mix = [&](uint64_t x) {
            for (int i = 0; i < 8; ++i) {
                hash ^= (uint8_t) (x >> (i * 8));
                hash *= UINT64_C(0x100000001b3);
            }
        };
        mix(paths.size());
        for (const auto & path : paths) {
            std::error_code ec;
            const auto resolved = std::filesystem::canonical(path, ec);
            if (ec || !std::filesystem::is_regular_file(resolved, ec) || ec) {
                // Target's PLE loader may legitimately skip an absent backbone
                // shard when an external PLE table is supplied. Fail closed
                // instead of guessing which file was skipped.
                return false;
            }
            const auto size = std::filesystem::file_size(resolved, ec);
            if (ec) {
                return false;
            }
            const auto mtime = std::filesystem::last_write_time(resolved, ec);
            if (ec) {
                return false;
            }
            const std::string canonical_path = resolved.generic_u8string();
            mix(canonical_path.size());
            for (const unsigned char c : canonical_path) {
                hash ^= c;
                hash *= UINT64_C(0x100000001b3);
            }
            mix(size);
            mix((uint64_t) mtime.time_since_epoch().count());
        }
        out = hash;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}
