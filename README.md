# RDNA3 INT4 speed path for Qwen3.8-27B, ported to current llama.cpp

This branch, `qwen38-port`, brings **Sachin Mahesh's rotated GPTQ INT4 inference path for the AMD Radeon RX 7900 XT** onto a recent llama.cpp (commit [`f8caa5e`](https://github.com/ggml-org/llama.cpp/commit/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d), Nov 19, 2026). It is ready to build, and it comes with a step-by-step setup guide for making the model file and running it. The same change is also included as a single patch, [`docs/rdna3-int4/rdna3-int4-qwen27b.patch`](docs/rdna3-int4/rdna3-int4-qwen27b.patch), for applying to official llama.cpp.

> **Status: experimental and not yet run on a GPU.** The port compiles for gfx1100 in a syntax check and its Python tools pass their tests, but nobody has measured its speed or output on real hardware yet. Treat every number below as the original author's measurement on his own build, not a result of this port. [What was and was not tested](#what-was-tested).

## Why I explored this

Watching the development of powerful LLMs, from things that could only run on a server to the point where they can run locally, has been very interesting. I sought out a way to maximize what I had on hand. I run a single RX 7900 XT, and I wanted Qwen3.8-27B to be fast enough for everyday use on my own hardware.

I plan to use it for reading and researching hundreds of long documents. These documents range from European to Mediterranean to Middle Eastern languages, ancient to modern. That work needs long context and accurate quoting, so this port adds:

- a Q8 cache that keeps the speedups with long documents
- calibration on those languages instead of English only
- settings that favor accuracy over raw speed

I've only been working with local AI models for a few months. Hopefully someone can benefit from this specific speed increase, the long context and the reinforced language variety.

## Credit: the original work

All of the core ideas, kernels and measurements come from **Sachin Mahesh** ([SILVERTHRONE32](https://github.com/SILVERTHRONE32)):

- Fork: [SILVERTHRONE32/llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4), branch `rdna3-int4` (this port starts from its commit `5e851d6`, Nov 4, 2026). This repository is a GitHub fork of his, and his `rdna3-int4` branch is kept here unchanged.
- Report: Sachin Mahesh, *Rotated GPTQ-INT4 WMMA Inference on the Radeon RX 7900 XT in Llama.cpp*, November 3, 2026, published in the fork under [`docs/rdna3`](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4/blob/rdna3-int4/docs/rdna3/README.md)

His approach stores the weights Hadamard-rotated and GPTQ-quantized to 4 bits, and multiplies them with RDNA3's native INT4 matrix instructions (`v_wmma_i32_16x16x16_iu4`). Many small decode steps are fused into single kernel launches, and dedicated RDNA3 kernels handle the attention and gated-delta-net layers. On his build he reports about 2,000 tokens/s prompt processing and 48-50 tokens/s generation for Qwen3.8-27B on one RX 7900 XT.

The `qwen38-port` branch is an independent port. It is **not affiliated with or endorsed by Sachin Mahesh or the llama.cpp project**. Please report problems with this port in this repository's [issues](https://github.com/22Caught/llama.cpp-rdna3-int4/issues), not to them.

## What this branch contains

| Commit | What it is |
|---|---|
| `5e851d6` and earlier | Sachin Mahesh's fork, unchanged |
| Move to upstream llama.cpp f8caa5e | The source of official llama.cpp at `f8caa5e`, as a snapshot (upstream's history between August and November lives in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) |
| Port the RDNA3 INT4 speed path | The port itself (34 files, about 4,500 added lines) |
| Later commits | A Python type-check fix, the preflight and verification scripts, the translation-pair calibration tools, and removal of a CI workflow that upstream left with no jobs. The port plus these, 37 files and about 5,400 added lines, is byte-identical to the standalone patch |
| Add port README and setup guide | This section, [`docs/rdna3-int4/SETUP.md`](docs/rdna3-int4/SETUP.md) and the patch file |

The port contains:

- **From the fork, carried forward:** the INT4 WMMA kernels, RDNA3 flash-attention and gated-delta-net kernels, the decode fusions, the optional IQ4_XS output-head cache, the launch scripts (`examples/rdna3-int4/`) and the 27B quantization tools (`tools/rdna3-int4-quant/`). The fork's unrelated Ossicle audio work is left out.
- **Added in this port:**
  - Q8_0 KV-cache support in the RDNA3 prefill attention kernel and the decode cache-write fusion, so long contexts keep the speedups
  - multilingual GPTQ calibration (`mix_calib.py`), with translation pairs (`make_pairs.py`) and a bigger English share for translation work
  - optional `--act-order` and `--sequential` GPTQ, and long calibration samples kept in system RAM
  - an 8-bit output-layer option (`--embd q8_0`)
  - removal of hard-coded paths
  - launcher settings for cache type, context size, checkpoints and model name

Every change from the fork is listed in the guide's [change table](docs/rdna3-int4/SETUP.md#what-changed-versus-the-original-fork).

## Quick start

You need Linux, a recent ROCm (clang from LLVM 19 or newer), an RX 7900 XT, about 140 GB of disk and 32 GB of RAM. The full procedure is in [`docs/rdna3-int4/SETUP.md`](docs/rdna3-int4/SETUP.md). In outline:

```bash
git clone -b qwen38-port https://github.com/22Caught/llama.cpp-rdna3-int4 llama.cpp-int4 && cd llama.cpp-int4
examples/rdna3-int4/preflight.sh   # checks your machine and files; run it again any time to see your progress
# then: build for gfx1100 and make the rotated INT4 GGUF (SETUP.md steps 2-4)
examples/rdna3-int4/verify.sh      # when it's done: kernels, speed, quality, Q8 cache and a live server test
```

Qwen3.5-4B and Qwen3.5-9B, the fork's original models, work the same way and are much faster; see [Using the 4B or 9B](docs/rdna3-int4/SETUP.md#using-the-4b-or-9b).

The speedup only works with a specially prepared model file (Hadamard-rotated, GPTQ INT4). The guide's Step 3 makes it from the official Qwen3.8-27B weights. Expect an overnight run with the accuracy settings.

This branch is llama.cpp `f8caa5e`. A newer llama.cpp needs the port redone, and a new model generation needs the quantization redone.

## What was tested

The port was prepared without access to an AMD GPU:

- **Done:**
  - Every changed GPU source file type-checks for gfx1100 (host and device side) against stand-in ROCm headers. The check was confirmed to catch deliberately inserted mistakes.
  - The CPU build of ggml, llama and `test-backend-ops` succeeds.
  - The head-cache tool builds.
  - The GPTQ maths tests pass, and with default options the GPTQ script reproduces the original script's output bit for bit.
  - The patch applies cleanly to a fresh `f8caa5e` checkout, and this branch's source is byte-identical to the result.
- **A review pass (Dec 3, 2026)** found and fixed three bugs: one in the decode attention combine, one in a gated-delta-net guard, and one in the calibration mixer.
- **Not done:** any GPU run. Speed, output correctness, and whether each fused kernel still fires on upstream's newer model graph are unverified. `test-backend-ops` (SETUP.md step 2) and the benchmark and perplexity checks (step 5) are how to verify them. If you run them, results are welcome as an [issue](https://github.com/22Caught/llama.cpp-rdna3-int4/issues).

## How this was made

This port was produced with **AI assistance**. Claude (Anthropic's AI model) merged the fork's changes onto current llama.cpp, resolved the conflicts, wrote the additions and the guide, and reviewed the result. The repository owner ([22Caught](https://github.com/22Caught)) directed the work. The code has not been reviewed line by line by an experienced human GPU developer. Read it with that in mind.

llama.cpp's contribution rules do not accept AI-written pull requests, so this port will not be submitted upstream. Please don't submit it there on this project's behalf.

## License

MIT, see [`LICENSE`](LICENSE). The port modifies llama.cpp (Copyright (c) 2023-2026 The ggml authors) and includes code from Sachin Mahesh's fork, which is distributed under the same MIT license. Qwen3.8-27B is released by the Qwen team under its own license, and no model weights are included here.

---

*Everything below this line is llama.cpp's own README, unchanged from upstream commit `f8caa5e`.*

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

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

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
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
