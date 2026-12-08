# Covex Neuron

**Covex Neuron** is an open-source project for running and benchmarking model inference on AWS Trainium. We build serving integrations, optimize NKI kernels, and publish reproducible P90 measurements so you can choose a model and configuration for your workload.

**[Run a model](#run-a-model) · [See benchmark results](#benchmark-results) · [Contribute a result](benchmarks/README.md)**

![Where Covex contributes to the AWS Trainium inference stack](docs/assets/trainium-stack.svg)

*Where Covex contributes to the AWS Trainium inference stack. SDK layering adapted from the [AWS Neuron documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/what-is-neuron.html).*

---

## Benchmark Results

`Covex-Code/covex-neuron` is the central public index for Covex's Trainium inference benchmarks across both this `vllm-neuron` plugin and companion engines. Our default sweep grid is **`C1, C4, C8, C16, C24, C32`**, headlining **P90 interactivity (`tok/s/user` = `1000 / P90(request ITL in ms)`)** for streaming generation, **P90 request latency (`ms`)** for embeddings, and **P90 transcription latency (`ms`)** for ASR. Time to first token (TTFT), per-chip throughput, phase-split request/error counts, accuracy, and pricing live in each linked artifact ([reporting standard & full index](benchmarks/README.md)).

### GLM-5.3-Flash (`AgentX` on Trainium2)

Served on **8 Trainium2 chips** (`TP=32` logical NeuronCores at `LNC=2`, half a `trn2.48xlarge`) using [`covex-trnrt`](https://github.com/HolboxAI/covex-trnrt/tree/a7df0227), a fork of [RunAnywhere's `trnrt`](https://github.com/RunanywhereAI/trnrt) (Apache-2.0) on `zai-org/GLM-5.3-Flash` (`eb9eb208`, FP8 weights and FP8 KV cache, 1M context).

**Covex C32 Result (`2026-11-30`, shipped in [`covex-trnrt` @ `dc973a2`](https://github.com/HolboxAI/covex-trnrt/commit/dc973a2525804ea8aee3f80c661eb3188b89aaa4), real lossless acceptance):**

| Configuration (`C32`, same `trn2.48xlarge`) | P90 Interactivity (`tok/s/user`) | Profiling OK / Errors | Warmup OK / Errors | Prefix-Cache Hit | 5-Shot GSM8K | Artifact |
|---|---:|---:|---:|---:|---:|---|
| Same-box baseline (`throughput` preset) | `10.80` (`10.798`) | `1,306 / 0` | `129 / 225` | `91.51%` | `97.57%` | [`2026-11-30-glm-5.3-flash-agentx-c32.md`](benchmarks/results/2026-11-30-glm-5.3-flash-agentx-c32.md) |
| **Covex (`LPM` + `TLRU` + strided checkpoints)** | **`10.83` (`10.829`, `+0.29%`)** | **`1,375 / 0`** | `137 / 217` | **`92.22%`** | **`97.57%`** | [`2026-11-30-glm-5.3-flash-agentx-c32.md`](benchmarks/results/2026-11-30-glm-5.3-flash-agentx-c32.md) |

*At `C32`, preserving strided dominated checkpoints with LPM scheduling and TLRU eviction maintained P90 interactivity (`+0.29%`) while increasing total throughput and tokens per dollar by **+7.8%** on the same box (`39.54` vs. `36.88` output `tok/s/chip`, `5,498.8` vs. `5,102.3` total `tok/s/chip` including cached input). Zero errors occurred in the 1-hour scored `profiling` window (`217 / 354` Covex and `225 / 354` stock `InvalidInferenceResultError` records occurred during `warmup`, cause open). Measured on the `0.2.0`-based local campaign commit `0407396` prior to porting the `RadixCache` change cleanly to [`dc973a2`](https://github.com/HolboxAI/covex-trnrt/commit/dc973a2525804ea8aee3f80c661eb3188b89aaa4) (`main` [`a7df022`](https://github.com/HolboxAI/covex-trnrt/commit/a7df0227773701921cd2e070bd1aa4ae3b3c37a4)).*

**Historical C1–C32 Reference Series ([RunAnywhere `trnrt` 0.2.0, `2026-11-25`](https://github.com/HolboxAI/covex-trnrt/blob/a7df0227/docs/RESULTS.md#agentx-1), 8 Trainium2 chips):**

| Acceptance Regime | C1 | C4 | C8 | C16 | C24 | C32 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Real lossless model outputs** (`balanced` / `throughput`) | *Pending* | *Pending* | *Pending* | `14.2` | `11.5` | `10.7` | P90 `tok/s/user`; `97.42%–97.57%` 5-shot GSM8K |
| **Synthetic golden acceptance** (`latency-golden`, `--spec-synth-al 2.519`) | `66.3` | `51.3` | `27.6` | – | – | – | Benchmark-only: draft tokens (`k=2`) are **unverified** (returned text is not the model's) |

### Amazon Ergo (`Experimental`)

> **Experimental.** On one `trn2.48xlarge` at `TP=64` ([`covex-trnrt` PR #4 @ `587f3a6`](https://github.com/HolboxAI/covex-trnrt/pull/4)), the first four layers matched `48/48` reference greedy tokens on device, and the full 64-layer model (`Amazon-FMR/Ergo` @ `746d7568`, 1.1T total / 55B active MXFP4 MoE) answered three short prompts correctly through `LLMEngine`. Measured AgentX `C1–C32` P90 results are **pending**.

### Supported Models (`vllm-neuron` Plugin — Beta)

Models below are served in-tree by this repository (`Covex-Code/covex-neuron`, tracking upstream [vllm-project/vllm-neuron](https://github.com/vllm-project/vllm-neuron)). Only changes verified against stock `vllm-neuron` with matching accuracy are enabled by default ([`COVEX_CHANGES.md`](COVEX_CHANGES.md), [`CONTRIBUTING-COVEX.md`](CONTRIBUTING-COVEX.md)).

| Model | Modality | Current Covex Measurements & Status | Recipe / Evidence |
|---|---|---|---|
| **Qwen3-ASR-1.7B** | Audio | Two `TP=4` replicas vs. stock `TP=8` (`trn2.48xlarge`, 2 chips): **C8 E2E P90 `403.4 ms` vs. `565.9 ms` stock** (`184.08` vs. `136.50 audio-s/s`, **`+34.9%`**); C1 E2E P90 `186.5 ms` vs. `162.9 ms` (`51.71` vs. `57.61 audio-s/s`, **`−10.2%`**); `2.70%` WER (`300/300` ok). Full `C1–C32` sweep pending. | [recipe](examples/covex/qwen3_asr_two_replicas/serve.sh) · [results](benchmarks/results/2026-11-28-qwen3-asr-1.7b-two-tp4-replicas.md) |
| **Qwen3-32B** | Text | Stock `TP=8` BF16 smoke baseline (`16×128` tokens): `49.8 / 98.1 / 181.4 / 327.8` output `tok/s` at `C1 / C2 / C4 / C8` (ITL mean `19.8–22.9 ms`). Full `C1–C32` P90 sweep pending. | [recipe](docs/model-recipes/qwen3-32b.md) · [baseline](benchmarks/results/2026-11-26-qwen3-32b-baseline.md) |
| **Llama-3.1-8B-Instruct** | Text | Supported on `Trn2` & `Trn3`; `C1–C32` P90 sweep pending. | [examples](examples/vllm_neuron/models/llama3/) |
| **gpt-oss-20b** | Text (MoE) | Supported on `Trn2` & `Trn3`; `C1–C32` P90 sweep pending. | [examples](examples/vllm_neuron/models/gpt_oss/20b/) |
| **Qwen3-VL-32B-Instruct** | Multimodal | Supported on `Trn2` & `Trn3`; `C1–C32` P90 sweep pending. | [examples](examples/vllm_neuron/models/qwen3_vl/) |
| **Qwen3-Embedding-8B** | Embedding | Supported on `Trn2` & `Trn3`; `C1–C32` P90 latency sweep pending. | [recipe](docs/model-recipes/qwen3-embedding-8b.md) |

*Additional opt-in scheduler flags (`kv_cache_overcommit` and configurable linear prefill bucketing, evaluated on Qwen3-4B in [`2026-11-30-kv-overcommit-2c2d-qwen3-4b.md`](benchmarks/results/2026-11-30-kv-overcommit-2c2d-qwen3-4b.md)) are available in-tree.*

---

## Run a Model

### 1. Core & Multimodal Models (`Covex-Code/covex-neuron`)

> **Known issue on `dc3603e`:** Until the companion SDK/import fix PR merges, fresh installs hit an unpinned `nki` / `neuronx-cc` version mismatch and a missing `import nki` in `vllm_neuron/_kernels/mlp/qwen3_32b_bf16_mlp_tkg.py` (see PR #2).

```bash
git clone https://github.com/Covex-Code/covex-neuron.git
cd covex-neuron
pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .

# Serve an in-tree vLLM-Neuron model
vllm serve openai/gpt-oss-20b \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4

# Or run the Qwen3-ASR-1.7B two-TP4-replica throughput recipe
bash examples/covex/qwen3_asr_two_replicas/serve.sh
```

### 2. GLM-5.3-Flash (`covex-trnrt` @ `dc973a2`)

Follow the container build and compile-cache steps in [`covex-trnrt/benchmarks/README.md`](https://github.com/HolboxAI/covex-trnrt/blob/a7df0227/benchmarks/README.md) (`zai-org/GLM-5.3-Flash` @ `eb9eb208`), then launch the verified C32 configuration ([result details](benchmarks/results/2026-11-30-glm-5.3-flash-agentx-c32.md)):

```bash
TRNRT_PRESERVE_STRIDED_CKPTS=8192 \
trnrt serve --model /model --port 8000 --engines 1 \
  --preset throughput --host-cache-gb 24 --host-cache-save-once \
  --schedule-policy lpm --radix-eviction-policy tlru \
  --radix-eviction-policy-config '{"threshold":4096,"next_prompt_estimate":2048}'
```

### 3. Amazon Ergo — Experimental (`covex-trnrt` PR #4 @ `587f3a6`)

Requires one full `trn2.48xlarge` (64 logical NeuronCores) and `Amazon-FMR/Ergo` @ `746d7568` ([full setup & constraints](https://github.com/HolboxAI/covex-trnrt/pull/4)):

```bash
hf download Amazon-FMR/Ergo --revision 746d7568105afa62f08e88f7632cef007897e1be --local-dir /models/Ergo
sync && echo 1 | sudo tee /proc/sys/vm/drop_caches
docker run --rm --privileged --network host --ipc=host \
  -v /data/trnrt/cache:/cache -v /data/trnrt/nki:/var/tmp/nki-intermediate-cache -v /models/Ergo:/model:ro \
  -e NEURON_LIBTORCH_CACHE_ROOT=/cache -e NEURON_LIBTORCH_ASSERT_CACHE_HIT=0 \
  --entrypoint python trnrt tools/ergo_chat.py --model /model "What is the capital of France?"
```

---

# vLLM Neuron Plugin (Beta) — Upstream Reference

The vLLM Neuron plugin extends [vLLM](https://docs.vllm.ai/) with an AWS Neuron backend ([upstream repository](https://github.com/vllm-project/vllm-neuron)), providing standard vLLM APIs and configuration on Trainium.

> **If you are using vLLM with NxD Inference (0.5.x plugin version),** see the [release-0.5.3 branch](https://github.com/aws-neuron/private-vllm-neuron/tree/release-0.5.3) and the [NxD Inference + vLLM documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/index.html). To migrate to the plugin based on 0.21.0+, see the [migration guide](docs/getting-started/migration-nxdi-to-vllm-neuron.md).

## Upstream Release Installation

```bash
git clone -b release-0.29.0.1.2.0 https://github.com/vllm-project/vllm-neuron.git
cd vllm-neuron
pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .
```

This installs the upstream vLLM Neuron plugin release from source along with vLLM and the required Neuron SDK packages. See [Version](#version) for the compatibility matrix and the [Setup guide](docs/getting-started/setup-guide.md) for environment setup and instance selection.

## Upstream Supported Model Matrix

Models listed below are tested end-to-end on Neuron hardware in the upstream plugin:

| Family | Model | Type | Instance | Correctness | Perf Test | Perf Tuning |
|---|---|---|---|---|---|---|
| Llama 3 | 1B, 8B, 70B | Text | Trn2, Trn3 | ✅ | ✅ | In progress |
| GPT-OSS | 20B, 120B | Text | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3 | 32B (Dense) | Text | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3-VL | 32B (Dense) | Multimodal | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3-Embedding | 8B | Embedding | Trn2, Trn3 | ✅ | ✅ | In progress |
| Qwen3-ASR | 1.7B | Audio | Trn2, Trn3 | ✅ | ✅ | In progress |

- **Correctness** — Accuracy validation passing (logit comparison, dataset accuracy validation)
- **Perf Test** — Performance benchmark tests tracked across releases
- **Perf Tuning** — Active optimization work being done

> **Note:** This list includes only the models currently supported in the latest plugin version and does not include models under development or on roadmap.

For dense Qwen3-32B checkpoints, features, and deployment commands, see the
[model recipe](docs/model-recipes/qwen3-32b.md).

### Community Contributions

The [`contrib/`](contrib/) folder hosts community-contributed models. These are maintained by the community and may have limited testing compared to the officially-supported models above. To use one, or to contribute your own model, see [contrib/README.md](contrib/README.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Features

Feature support is at the framework level. See the model cards in [`docs/model-recipes/`](docs/model-recipes/) for per-model feature availability and the [features guide](docs/guides/features-guide.md) for configuration details.

| Category | Feature | Status |
|---|---|---|
| **Serving** | Continuous batching | ✅ |
| | OpenAI-compatible APIs | ✅ |
| | Embedding API (`/v1/embeddings`) | ✅ |
| | Streaming | ✅ |
| | Structured outputs (JSON, regex, grammar) | ✅ |
| | Tool calling | ✅ |
| | LoRA adapters | ❌ |
| | Weight reload API | ❌ |
| | Sleep mode (sleep/wake_up API) | ❌ |
| **Parallelism** | Tensor parallelism (TP) | ✅ |
| | Sequence parallelism (SP) | ✅ |
| | Data parallelism (DP) | ✅ |
| | Expert parallelism (EP) | ✅ |
| | Encoder parallelism | ✅ |
| | Pipeline parallelism (PP) | ❌ |
| | Context parallelism (CP) | ✅ |
| **Performance** | Paged KV cache | ✅ |
| | Prefix caching | ✅ |
| | Segmented prefill | ✅ |
| | Chunked prefill (mixed batching) | ❌ |
| | Disaggregated inference (1P1D, xPyD) | ✅ |
| | Async scheduling | ✅ |
| | On-device sampling (top-k, top-p, temperature) | ✅ |
| | KV cache offloading | ❌ |
| | Disaggregated encoder (EPD) | ✅ |
| **Compilation** | torch.compile (native PyTorch) | ✅ |
| | torch.compile (XLA backend) | ✅ |
| | Compile cache (local/remote) | ✅ |
| | CPU compilation | ✅ |
| **Runtime** | Model Runner V2 (dense models) | ✅ |
| **Speculative Decoding** | EAGLE3 | ✅ |
| | MTP | ❌ |
| **Quantization** | BF16 | ✅ |
| | FP8 | ✅ |
| | Quantized KV cache (FP8) | ✅ |
| | MXFP4 weights (Trn3) | ✅ |
| | MXFP8 weights (Trn3) | ✅ |
| **Multimodal Inputs** | Images + text | ✅ |
| | Videos + text | ✅ |
| | Audio | ✅ |
| **Observability** | Production metrics (`/metrics` endpoint) | ✅ |
| | Profiler API | ✅ |

**Status legend:**

- ✅ Supported — integrated and tested for at least one model
- ❌ Not supported — may be considered for future releases

## Documentation

Full documentation sources are found in [`docs/`](docs/). These docs are published to [awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html).

**Deploying supported models:**

| Folder | What's inside |
|---|---|
| [`docs/getting-started/`](docs/getting-started/) | Setup, quickstarts, migration from NxD Inference |
| [`docs/guides/`](docs/guides/) | Features guide, configuration reference, metrics, profiling |
| [`docs/model-recipes/`](docs/model-recipes/) | Per-model deployment recipes |
| [`docs/tutorials/`](docs/tutorials/) | End-to-end walkthroughs (DI, prefix caching, etc.) |

**Implementing new models & optimizing performance:**

| Folder | What's inside |
|---|---|
| [`docs/model-dev/`](docs/model-dev/) | Model onboarding, CPU development, etc. |
| [`docs/design/`](docs/design/) | Architecture deep dives (parallelism, DI, prefix caching, etc.) |

## Version

Starting with 0.21.0, the vLLM Neuron plugin version follows the format `<vLLM version>.<plugin version>` (e.g., `0.21.0.1.0.0` means vLLM 0.21.0, plugin version 1.0.0). Model implementations live directly in the plugin and NxD Inference is no longer a dependency. Customers on 0.5.x can migrate using the [migration guide](docs/getting-started/migration-nxdi-to-vllm-neuron.md).

| vLLM-Neuron Plugin | vLLM Version | Neuron SDK | NxD Inference | Instance Support | Status | Documentation |
|---|---|---|---|---|---|---|
| 0.29.0.1.2.0 (latest) | 0.29.0 | 2.33 | Not required | Trn2, Trn3 | Beta | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.24.0.1.1.0 | 0.24.0 | 2.32 | Not required | Trn2, Trn3 | Beta | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.21.0.1.0.0 | 0.21.0 | 2.31 | Not required | Trn2, Trn3 | Beta | [vLLM Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/index.html) |
| 0.5.3 | 0.16.0 | 2.31 | 0.10.x | Trn1, Trn2, Trn3, Inf2 | Maintenance | [NxDI + vLLM on Neuron docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/index.html) |

## Issues

Report bugs or request features in [Covex-Code/covex-neuron Issues](https://github.com/Covex-Code/covex-neuron/issues) (or [upstream vllm-neuron Issues](https://github.com/vllm-project/vllm-neuron/issues) for upstream plugin issues).

## Code of Conduct

This project follows the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct). For more information, see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact <opensource-codeofconduct@amazon.com>.

## License

Apache-2.0
