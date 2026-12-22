/* Offline envelope regression. From the repository root, after building llama:
   c++ -std=c++17 -O2 -Wall -Wextra -I include -I ggml/include -I vendor \
     tools/server/tests/manual/spec-envelope.cpp build/vendor/hash/libvendor-hash.a \
     -L build/bin -Wl,-rpath,"$PWD/build/bin" -lllama -o build/spec-envelope-test
   build/spec-envelope-test
   Uses the real native file writer, with synthetic opaque state (never loaded into
   a model). No model, network, GPU or external cache directory. Keep assertions enabled.
*/
#include "../../server-auto-spec-file.h"

#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>

int main() {
    namespace fs = std::filesystem;
    const auto temp = fs::temp_directory_path() /
        ("llama-spec-envelope-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(temp)) { return 1; }
    const auto p = (temp / "snapshot.bin").string();
    const auto copy = (temp / "copy.bin").string();
    const auto other = (temp / "other.bin").string();

    std::vector<uint8_t> state(3 * 1024 * 1024 + 777);
    for (size_t i = 0; i < state.size(); ++i) { state[i] = uint8_t(i * 17); }
    // Native engine's state-data magic; the following data is an opaque fixture.
    const uint32_t magic = 0xaf143cd8;
    std::memcpy(state.data(), &magic, sizeof(magic));
    const std::vector<llama_token> ids = {1, 2, 3, 4, 5, 6};
    const std::vector<uint8_t> d(1024 * 1024 + 333, 0x51), a(512, 0x1a);
    std::vector<uint8_t> rd, ra;
    auto_spec_file_identity id{1, (uint32_t) ids.size(), 0x1122, 0x3344, 0};
    auto_spec_file_info info;
    uint64_t digest = 0;
    size_t nb = 0;
    unsigned n = 0;

    // Exactly the same native header/bytes as the real file writer; ordinary
    // target-only files are not speculative envelopes and remain unchanged.
    assert(auto_spec_file_target_digest(state, ids, digest, nb));
    assert(nb == state.size() + 4 + ids.size() * sizeof(llama_token));
    assert(llama_state_seq_save_file_data(p.c_str(), state.data(), state.size(), ids.data(), ids.size()) == nb);
    assert(!auto_spec_file_probe(p, id, d.size(), a.size(), info));
    assert(fs::file_size(p) == nb);
    ++n;

    // Complete verified unit, exact file accounting and round trip.
    assert(auto_spec_file_append(p, nb, id, d, a, digest));
    assert(fs::file_size(p) == nb + auto_spec_file_extra_bytes(d.size(), a.size()));
    assert(auto_spec_file_probe(p, id, d.size(), a.size(), info));
    assert(info.target_bytes == nb && info.draft_bytes == d.size() && info.aux_bytes == a.size() && info.target_hash == digest);
    assert(auto_spec_file_verify(p, id, d.size(), a.size(), info));
    assert(auto_spec_file_read(p, id, d.size(), a.size(), info, rd, ra));
    assert(rd == d && ra == a);
    ++n;

    // Wrong mode, count, layout, prefix or shared-draft flag rejects before loading.
    for (const auto & wrong : {
            auto_spec_file_identity{2, id.n_tokens, id.layout, id.prefix_hash, 0},
            auto_spec_file_identity{id.mode, id.n_tokens + 1, id.layout, id.prefix_hash, 0},
            auto_spec_file_identity{id.mode, id.n_tokens, id.layout + 1, id.prefix_hash, 0},
            auto_spec_file_identity{id.mode, id.n_tokens, id.layout, id.prefix_hash + 1, 0},
            auto_spec_file_identity{id.mode, id.n_tokens, id.layout, id.prefix_hash, AUTO_SPEC_FILE_SHARED_DRAFT}}) {
        assert(!auto_spec_file_read(p, wrong, d.size(), a.size(), info, rd, ra));
        assert(rd.empty() && ra.empty());
    }
    ++n;
    assert(!auto_spec_file_read(p, id, d.size() - 1, a.size(), info, rd, ra));
    assert(!auto_spec_file_read(p, id, d.size(), a.size() - 1, info, rd, ra));
    ++n;

    auto reset = [&]() { fs::copy_file(p, copy, fs::copy_options::overwrite_existing); };
    auto flip = [&](uint64_t at) {
        std::fstream f(copy, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg((std::streamoff) at);
        char c = 0;
        f.read(&c, 1);
        c ^= 1;
        f.seekp((std::streamoff) at);
        f.write(&c, 1);
    };
    // Corruption of each payload and the footer; payloads cross the streaming chunk size.
    for (auto offset : std::vector<uint64_t>{ nb - 10, nb + d.size() - 10,
            nb + d.size() + a.size() - 10, fs::file_size(p) - 5 }) {
        reset();
        flip(offset);
        assert(!auto_spec_file_verify(copy, id, d.size(), a.size(), info));
        assert(!auto_spec_file_read(copy, id, d.size(), a.size(), info, rd, ra));
        assert(rd.empty() && ra.empty());
    }
    ++n;
    reset();
    fs::resize_file(copy, fs::file_size(copy) - 1);
    assert(!auto_spec_file_probe(copy, id, d.size(), a.size(), info));
    reset();
    { std::ofstream f(copy, std::ios::app | std::ios::binary); f << 'x'; }
    assert(!auto_spec_file_probe(copy, id, d.size(), a.size(), info));
    ++n;

    // A forged matching footer checksum is not enough to bypass the length bounds.
    reset();
    assert(auto_spec_file_probe(copy, id, d.size(), a.size(), info));
    info.draft_bytes = UINT64_MAX;
    const auto raw = auto_spec_encode(info);
    {
        std::fstream f(copy, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-((std::streamoff) raw.size()), std::ios::end);
        f.write((const char *) raw.data(), raw.size());
    }
    assert(!auto_spec_file_probe(copy, id, SIZE_MAX, SIZE_MAX, info));
    ++n;

    // Mix target bytes from a native save with the same embedded tokens and size.
    state[state.size() - 20] ^= 3;
    assert(llama_state_seq_save_file_data(other.c_str(), state.data(), state.size(), ids.data(), ids.size()) == nb);
    reset();
    {
        std::ifstream in(other, std::ios::binary);
        std::fstream out(copy, std::ios::in | std::ios::out | std::ios::binary);
        std::vector<char> native(nb);
        in.read(native.data(), native.size());
        out.write(native.data(), native.size());
    }
    assert(auto_spec_file_probe(copy, id, d.size(), a.size(), info));
    assert(!auto_spec_file_verify(copy, id, d.size(), a.size(), info));
    ++n;

    // Shared-target-KV mode has no separate draft blob, unlike ordinary MTP/DFlash.
    auto shared = id;
    shared.flags = AUTO_SPEC_FILE_SHARED_DRAFT;
    uint64_t other_hash = 0;
    size_t other_n = 0;
    assert(auto_spec_file_target_digest(state, ids, other_hash, other_n));
    assert(!auto_spec_file_append(other, other_n, id, {}, a, other_hash));
    assert(!auto_spec_file_append(other, other_n, shared, d, a, other_hash));
    assert(auto_spec_file_append(other, other_n, shared, {}, a, other_hash));
    assert(auto_spec_file_read(other, shared, 0, a.size(), info, rd, ra));
    assert(rd.empty() && ra == a);
    assert(!auto_spec_file_probe(other, id, 0, a.size(), info));
    ++n;
    assert(!auto_spec_file_append(other, other_n, shared, {}, a, other_hash)); // already appended
    ++n;
    assert(auto_spec_file_extra_bytes(SIZE_MAX, 1) == std::numeric_limits<uintmax_t>::max());
    ++n;

    fs::remove_all(temp);
    std::cout << n << '/' << n << " native-header + speculative envelope tests PASS\n";
}
