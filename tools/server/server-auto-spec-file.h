// Private envelope for an automatic speculative checkpoint. Not used by manual
// slot files or ordinary (non-speculative) auto snapshots.
#pragma once

#include "llama.h"
#include "hash/xxhash/xxhash.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// Layout: [native target sequence file][full draft state][spec auxiliary state][96-byte footer].
// Native llama_state_seq_load_file_ext returns the number of bytes consumed;
// the caller checks that exact offset against target_bytes before installing the
// draft and auxiliary data. The footer is explicitly LE; native state payloads
// retain llama.cpp's native representation. XXH64 is an accidental-corruption
// checksum, not a cryptographic signature or an untrusted-files security sandbox.
static constexpr uint32_t AUTO_SPEC_FILE_SHARED_DRAFT = 1u;
static constexpr size_t AUTO_SPEC_FILE_FOOTER_BYTES = 96;
static constexpr uint32_t AUTO_SPEC_FILE_VERSION = 1;

struct auto_spec_file_identity {
    uint32_t mode = 0;
    uint32_t n_tokens = 0;
    uint64_t layout = 0;      // caller's effective speculative model/config/ABI identity
    uint64_t prefix_hash = 0; // caller's exact-prefix identity, not a block boundary hash
    uint32_t flags = 0;      // shared-target-KV MTP stores no independent draft state

    bool operator==(const auto_spec_file_identity & other) const {
        return mode == other.mode && n_tokens == other.n_tokens && layout == other.layout &&
               prefix_hash == other.prefix_hash && flags == other.flags;
    }
};

struct auto_spec_file_info {
    auto_spec_file_identity identity;
    uint64_t target_bytes = 0;
    uint64_t draft_bytes = 0;
    uint64_t aux_bytes = 0;
    uint64_t target_hash = 0;
    uint64_t draft_hash = 0;
    uint64_t aux_hash = 0;
};

using auto_spec_hash_state = std::unique_ptr<XXH64_state_t, decltype(&XXH64_freeState)>;

static auto_spec_hash_state auto_spec_new_hash() {
    auto_spec_hash_state h(XXH64_createState(), &XXH64_freeState);
    if (h && XXH64_reset(h.get(), 0) != XXH_OK) { h.reset(); }
    return h;
}

static bool auto_spec_hash_update(XXH64_state_t * h, const void * p, size_t n) {
    return n == 0 || (h && XXH64_update(h, p, n) == XXH_OK);
}

static uint64_t auto_spec_hash_buffer(const void * p, size_t n) {
    static constexpr uint8_t zero = 0;
    return XXH64(n ? p : &zero, n, 0);
}

// Exact additional file size for quota reservation; saturate on overflow.
static uintmax_t auto_spec_file_extra_bytes(size_t draft_size, size_t aux_size) {
    constexpr auto max = std::numeric_limits<uintmax_t>::max();
    if (draft_size > max - AUTO_SPEC_FILE_FOOTER_BYTES ||
            aux_size > max - AUTO_SPEC_FILE_FOOTER_BYTES - draft_size) { return max; }
    return AUTO_SPEC_FILE_FOOTER_BYTES + (uintmax_t) draft_size + aux_size;
}

// Hash the exact bytes that llama_state_seq_save_file_data is about to write.
// That function replaces the raw state-data magic+seq-id header with the native
// file header and embedded token list. Avoid rereading multi-GiB target files
// after writing them; the reader still verifies the actual native bytes.
static bool auto_spec_file_target_digest(const std::vector<uint8_t> & state,
        const std::vector<llama_token> & toks, uint64_t & digest, size_t & native_bytes) {
    digest = 0;
    native_bytes = 0;
    constexpr size_t state_header = sizeof(uint32_t) + sizeof(llama_seq_id);
    constexpr size_t file_header = 3 * sizeof(uint32_t);
    if (state.size() < state_header || toks.empty() || toks.size() > UINT32_MAX ||
            toks.size() > (SIZE_MAX - file_header) / sizeof(llama_token)) { return false; }
    uint32_t header[] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, (uint32_t) toks.size() };
    const size_t token_bytes = toks.size() * sizeof(llama_token);
    const size_t data_bytes = state.size() - state_header;
    if (data_bytes > SIZE_MAX - file_header - token_bytes) { return false; }
    auto h = auto_spec_new_hash();
    if (!h || !auto_spec_hash_update(h.get(), header, sizeof(header)) ||
            !auto_spec_hash_update(h.get(), toks.data(), token_bytes) ||
            !auto_spec_hash_update(h.get(), state.data() + state_header, data_bytes)) { return false; }
    native_bytes = file_header + token_bytes + data_bytes;
    digest = XXH64_digest(h.get());
    return true;
}

static bool auto_spec_identity_valid(const auto_spec_file_identity & id, uint64_t draft_bytes) {
    return id.mode != 0 && id.n_tokens != 0 && id.layout != 0 && id.prefix_hash != 0 &&
        (id.flags == 0 ? draft_bytes != 0 : id.flags == AUTO_SPEC_FILE_SHARED_DRAFT && draft_bytes == 0);
}

using auto_spec_footer = std::array<uint8_t, AUTO_SPEC_FILE_FOOTER_BYTES>;

// Read/write footer integers byte by byte, never serialize a padded C++ struct.
static auto_spec_footer auto_spec_encode(const auto_spec_file_info & info) {
    auto_spec_footer out{};
    constexpr char magic[] = "LLMSPKV1";
    std::copy(magic, magic + 8, out.begin());
    size_t i = 8;
    auto put = [&](uint64_t x, size_t n) {
        for (size_t j = 0; j < n; ++j) { out[i++] = (uint8_t) (x >> (j * 8)); }
    };
    put(AUTO_SPEC_FILE_VERSION, 4);
    put(info.identity.mode, 4);
    put(info.identity.layout, 8);
    put(info.identity.prefix_hash, 8);
    put(info.identity.n_tokens, 4);
    put(info.identity.flags, 4);
    put(info.target_bytes, 8);
    put(info.draft_bytes, 8);
    put(info.aux_bytes, 8);
    put(info.target_hash, 8);
    put(info.draft_hash, 8);
    put(info.aux_hash, 8);
    put(auto_spec_hash_buffer(out.data(), i), 8);
    return out;
}

static bool auto_spec_decode(const auto_spec_footer & raw, auto_spec_file_info & info) {
    info = {};
    constexpr char magic[] = "LLMSPKV1";
    if (!std::equal(magic, magic + 8, raw.begin())) { return false; }
    size_t i = 8;
    auto get = [&](size_t n) {
        uint64_t x = 0;
        for (size_t j = 0; j < n; ++j) { x |= (uint64_t) raw[i++] << (j * 8); }
        return x;
    };
    if (get(4) != AUTO_SPEC_FILE_VERSION) { return false; }
    info.identity.mode = (uint32_t) get(4);
    info.identity.layout = get(8);
    info.identity.prefix_hash = get(8);
    info.identity.n_tokens = (uint32_t) get(4);
    info.identity.flags = (uint32_t) get(4);
    info.target_bytes = get(8);
    info.draft_bytes = get(8);
    info.aux_bytes = get(8);
    info.target_hash = get(8);
    info.draft_hash = get(8);
    info.aux_hash = get(8);
    const uint64_t expected = auto_spec_hash_buffer(raw.data(), i);
    return get(8) == expected && auto_spec_identity_valid(info.identity, info.draft_bytes);
}

static bool auto_spec_native_header(std::ifstream & f, uint64_t target_bytes, uint32_t n_tokens) {
    if (target_bytes < 3 * sizeof(uint32_t) + (uint64_t) n_tokens * sizeof(llama_token)) { return false; }
    std::array<uint32_t, 3> header{};
    f.seekg(0);
    f.read((char *) header.data(), sizeof(header));
    return f && header[0] == LLAMA_STATE_SEQ_MAGIC && header[1] == LLAMA_STATE_SEQ_VERSION && header[2] == n_tokens;
}

// Append to an unpublished temporary state file only, while holding the store
// writer lock. On any failure the caller discards the temporary file.
static bool auto_spec_file_append(const std::string & path, size_t target_bytes,
        const auto_spec_file_identity & identity, const std::vector<uint8_t> & draft,
        const std::vector<uint8_t> & aux, uint64_t target_hash) {
    if (!auto_spec_identity_valid(identity, draft.size())) { return false; }
    const uintmax_t extra = auto_spec_file_extra_bytes(draft.size(), aux.size());
    if (extra == UINTMAX_MAX || target_bytes > (uintmax_t) std::numeric_limits<std::streamoff>::max() ||
            extra > (uintmax_t) std::numeric_limits<std::streamoff>::max() - target_bytes) { return false; }
    std::ifstream before(path, std::ios::binary | std::ios::ate);
    if (!before || before.tellg() != (std::streamoff) target_bytes ||
            !auto_spec_native_header(before, target_bytes, identity.n_tokens)) { return false; }
    before.close();
    auto_spec_file_info info{identity, target_bytes, draft.size(), aux.size(), target_hash,
        auto_spec_hash_buffer(draft.data(), draft.size()), auto_spec_hash_buffer(aux.data(), aux.size())};
    auto footer = auto_spec_encode(info);
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) { return false; }
    auto write = [&](const uint8_t * data, size_t n) {
        while (n && out) {
            size_t chunk = std::min(n, size_t(1024 * 1024));
            out.write((const char *) data, (std::streamsize) chunk);
            data += chunk;
            n -= chunk;
        }
        return out.good() && n == 0;
    };
    if (!write(draft.data(), draft.size()) || !write(aux.data(), aux.size()) ||
            !write(footer.data(), footer.size())) { return false; }
    out.flush();
    if (!out) { return false; }
    out.close();
    return !out.fail();
}

// Inspect fixed footer and native header before any payload allocation or decode.
// Caller supplies explicit allocation caps derived from the live draft/aux layout.
static bool auto_spec_probe_stream(std::ifstream & f, const auto_spec_file_identity & expected,
        size_t max_draft, size_t max_aux, auto_spec_file_info & info) {
    info = {};
    if (!f) { return false; }
    f.seekg(0, std::ios::end);
    const auto end = f.tellg();
    if (end < (std::streamoff) AUTO_SPEC_FILE_FOOTER_BYTES) { return false; }
    const uint64_t payload_bytes = (uint64_t) end - AUTO_SPEC_FILE_FOOTER_BYTES;
    f.seekg((std::streamoff) payload_bytes);
    auto_spec_footer footer{};
    f.read((char *) footer.data(), footer.size());
    auto_spec_file_info candidate;
    if (!f || !auto_spec_decode(footer, candidate) || !(candidate.identity == expected) ||
            candidate.target_bytes > payload_bytes ||
            candidate.draft_bytes > payload_bytes - candidate.target_bytes ||
            candidate.aux_bytes != payload_bytes - candidate.target_bytes - candidate.draft_bytes ||
            candidate.draft_bytes > max_draft || candidate.aux_bytes > max_aux ||
            !auto_spec_native_header(f, candidate.target_bytes, expected.n_tokens)) { return false; }
    info = candidate;
    return true;
}

static bool auto_spec_file_probe(const std::string & path, const auto_spec_file_identity & expected,
        size_t max_draft, size_t max_aux, auto_spec_file_info & info) {
    std::ifstream f(path, std::ios::binary);
    return auto_spec_probe_stream(f, expected, max_draft, max_aux, info);
}

// Verify each complete payload sequentially in chunks (one bounded scratch
// buffer for ancestors). For the selected tip only, fill already-limited vectors
// while hashing them, without a second file read. Do not retain partial results.
static bool auto_spec_verify_stream(std::ifstream & f, const auto_spec_file_info & info,
        std::vector<uint8_t> * draft, std::vector<uint8_t> * aux) {
    f.seekg(0);
    std::vector<uint8_t> scratch(1024 * 1024);
    auto region = [&](uint64_t count, uint64_t expected, std::vector<uint8_t> * dest) {
        auto h = auto_spec_new_hash();
        if (!h) { return false; }
        if (dest) { dest->resize((size_t) count); } // bounded by probe before calling
        size_t offset = 0;
        while (count != 0) {
            const size_t n = (size_t) std::min(count, (uint64_t) scratch.size());
            uint8_t * data = dest ? dest->data() + offset : scratch.data();
            f.read((char *) data, (std::streamsize) n);
            if (!f || !auto_spec_hash_update(h.get(), data, n)) { return false; }
            count -= n;
            if (dest) { offset += n; }
        }
        return XXH64_digest(h.get()) == expected;
    };
    return region(info.target_bytes, info.target_hash, nullptr) &&
           region(info.draft_bytes, info.draft_hash, draft) && region(info.aux_bytes, info.aux_hash, aux);
}

static bool auto_spec_file_verify(const std::string & path, const auto_spec_file_identity & expected,
        size_t max_draft, size_t max_aux, auto_spec_file_info & info) {
    info = {};
    try {
        std::ifstream f(path, std::ios::binary);
        auto_spec_file_info candidate;
        if (!auto_spec_probe_stream(f, expected, max_draft, max_aux, candidate) ||
                !auto_spec_verify_stream(f, candidate, nullptr, nullptr)) { return false; }
        info = candidate;
        return true;
    } catch (const std::exception &) { return false; }
}

static bool auto_spec_file_read(const std::string & path, const auto_spec_file_identity & expected,
        size_t max_draft, size_t max_aux, auto_spec_file_info & info,
        std::vector<uint8_t> & draft, std::vector<uint8_t> & aux) {
    info = {};
    draft.clear(); aux.clear();
    try {
        std::ifstream f(path, std::ios::binary);
        auto_spec_file_info candidate;
        std::vector<uint8_t> d, a;
        if (!auto_spec_probe_stream(f, expected, max_draft, max_aux, candidate) ||
                !auto_spec_verify_stream(f, candidate, &d, &a)) { return false; }
        info = candidate;
        draft.swap(d); aux.swap(a);
        return true;
    } catch (const std::exception &) { return false; }
}
