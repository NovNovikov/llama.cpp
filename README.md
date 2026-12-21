# llama.cpp Fork

Upstream-first fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) with a small set of local runtime, speculative decoding, model support, and server patches kept on top of fresh upstream syncs.

## Fork status

- Default branch: `feature/prefill-checkpoints`
- Archived TurboQuant branch: `archive/turboquant-prefill`
- Base: regularly synced with upstream `ggml-org/llama.cpp`
- Goal: stay close to upstream while keeping a few targeted fixes and experimental features that are useful in long-context server workloads

**Binary compatibility:** Install this fork in its own directory. Build clients and backend plugins against the headers and libraries from the same revision. The fork extends the by-value `llama_context_params` structure; matching filenames or SONAMEs do not make fork libraries interchangeable with stock llama.cpp. Do not mix their DLLs or shared libraries.

**Multi-GPU limitation:** The fork deliberately rejects `--split-mode tensor` for `glm5-next` (including legacy `glm5next`) and `qwen4exp`. Do not assume stock tensor-parallel support for these fork graph paths.

## What is different in this fork

This fork is not a general rewrite of llama.cpp. The intent is to keep the default branch close to upstream and only carry changes that are either:

- practical fixes for long-running server usage
- local speculative decoding work that is not fully available upstream yet
- model support that is useful locally but not in upstream `master`

Everything below this section remains the upstream llama.cpp README. The sections here document the fork-only behavior.

## Local patches and features

### 1. Server prefill and chat-template fixes

- Assistant prefill is preserved for chat completions when `enable_thinking` or similar chat-template flows would otherwise suppress it.
- The server keeps behavior closer to "final rendered prompt goes in, model sees it unchanged" instead of locally dropping assistant-prefill text during request assembly.
- This is mainly relevant for OpenAI-compatible `/v1/chat/completions` workloads using Jinja/chat templates.

### 2. Restored broad checkpoint scheduling for long contexts

This fork keeps a more aggressive and more practical checkpoint strategy for long prompts, especially for SWA / hybrid / recurrent-style models where tail-only checkpoints are often useless.

Local behavior includes:

- checkpoint spacing control via `--checkpoint-min-step`
- retention logic that prefers keeping useful anchor checkpoints instead of only the newest tail checkpoints
- safer checkpoint invalidation after restore, bounded by actual prompt divergence instead of blindly wiping everything after the restored point
- post-midpoint checkpoint spacing adjustments intended to reduce checkpoint churn during very long prefills

Relevant server options exposed by this fork:

- `-ctxcp, --ctx-checkpoints, --swa-checkpoints`
- `--checkpoint-min-step`

### 3. Draft-MTP / speculative stability fixes

The default branch keeps a set of local speculative-decoding fixes on top of upstream:

- speculative draft/MTP contexts do not export embeddings or pooling state unnecessarily
- `draft-mtp` avoids exporting target `nextn` state where that caused instability
- `draft-mtp` state is persisted across checkpoint restore
- local server/CLI fixes were kept to make current Qwen / Gemma speculative paths less brittle in checkpointed and resumed sessions

These changes are practical runtime fixes, not a promise that every upstream or third-party draft model format is supported.

### 4. DSpark speculative decoding support

This fork carries local DSpark support beyond upstream `master`.

Current state:

- `dspark` architecture is present in the runtime
- speculative decoding path for DSpark is implemented locally
- Qwen-side conversion support exists for standalone DSpark draft checkpoints
- DSpark block-size metadata handling from the upstream PR line is included

Important limitation:

- current DSpark support in this fork still follows the "separate draft model" design
- embedded DeepSeek-V4-Flash-DSpark packaged inside a single target model is not fully supported yet

In other words: DSpark is present here, but the "DeepSeek model with DSpark baked into the same checkpoint" path still needs dedicated work.

### 5. DeepSeek4 / DSV4 performance work

The fork carries a sizable set of local DeepSeek4-specific runtime changes aimed at reducing prompt-processing cost and making DSV4 paths actually usable.

Highlights:

- `GGML_OP_LIGHTNING_INDEXER` support in the runtime
- CUDA kernel for `LIGHTNING_INDEXER`
- local DeepSeek4 wiring for lightning indexer usage
- restored top-k mask shortcut path
- fused HC ops for DeepSeek4 CUDA path
- flash-attention mask trimming / cast cleanup and prompt-tail rebalancing
- several reserve / scheduling / graph-shape adjustments around DeepSeek4 prefill behavior

This area is the most experimental part of the default branch. It is useful, but it is also the place where local performance tuning and upstream churn most often meet.

### 6. Laguna model support

This fork adds local Laguna support that is not in plain upstream `master`:

- Laguna architecture runtime support
- Laguna converter support
- Laguna chat template support
- Laguna GGUF tensor mapping / metadata handling
- mixed-RoPE / SWA-related runtime pieces needed by that model family

Relevant files include:

- `src/models/laguna.cpp`
- `conversion/laguna.py`
- `models/templates/poolside-Laguna.jinja`

### 7. Extra server debug logging

This fork keeps a local generated-output logging feature in addition to upstream prompt logging:

- `--log-generated-output [PATH]`

Behavior:

- appends one JSONL record per chat/completion request
- defaults to `./output.log` when the path is omitted
- intended for debugging rendered-output issues without changing generation behavior

This exists alongside upstream `--log-prompts-dir`, not instead of it.

### 8. Additional low-level fixes carried by the fork

The branch also carries a few targeted runtime/backend fixes that were valuable locally when they were not yet available in the chosen base revision:

- CUDA `top_k` / `argsort` chunking to reduce temporary memory pressure
- KQ-mask stride overflow / truncation fixes in flash-attention-related CUDA code
- tensor-parallel plus `--n-cpu-moe` crash fix on MoE models
- universal CUDA launch bounds for MoE MMVQ kernels

Some of these may later disappear from the fork as they land upstream and the branch is rebased or merged forward.

## What is intentionally not on the default branch anymore

TurboQuant-specific KV and weight quantization support is no longer part of the default branch.

That work is kept in:

- `archive/turboquant-prefill`

Reason:

- it made the branch diverge too far from upstream
- it complicated merges and speculative/runtime work
- the current default branch is intentionally "upstream plus targeted fixes", not "everything ever experimented with"

## Stability notes

Not every local feature has the same maturity level.

Generally:

- checkpointing and prefill fixes are part of the expected default-branch behavior
- generated-output logging is debug-only
- Laguna support is functional model support
- DeepSeek4 and DSpark changes are the most actively tuned and therefore the most likely to change between syncs

If you need the most upstream-like behavior, use this branch with fork-specific options disabled where possible. If you need the historical TurboQuant line, use the archived branch instead of expecting it from the default branch.

## Why this fork exists

Upstream llama.cpp moves fast. Some locally important fixes are too niche, too experimental, or too timing-sensitive to wait for clean upstream landing.

This fork exists to keep:

- fresh upstream llama.cpp
- practical long-context server fixes
- local speculative-decoding work
- a few model families and runtime paths that are useful here but not fully covered upstream yet

without permanently turning the project into an unrelated downstream.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
