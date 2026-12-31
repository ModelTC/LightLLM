<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lightllm-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/lightllm-logo-light.svg">
    <img alt="LightLLM" src="assets/lightllm-logo-light.svg" width="480">
  </picture>

  <p><strong>A lightweight, scalable, and high-speed Python inference &amp; serving framework for LLMs and multimodal models.</strong></p>

  <p>
    <a href="https://lightllm-en.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-latest-blue" alt="Docs"></a>
    <a href="https://github.com/ModelTC/lightllm/actions/workflows/docker-publish.yml"><img src="https://github.com/ModelTC/lightllm/actions/workflows/docker-publish.yml/badge.svg" alt="Docker"></a>
    <a href="https://github.com/ModelTC/lightllm"><img src="https://img.shields.io/github/stars/ModelTC/lightllm?style=social" alt="GitHub Stars"></a>
    <img src="https://komarev.com/ghpvc/?username=lightllm&label=visitors" alt="Visitors">
    <a href="https://discord.gg/WzzfwVSguU"><img src="https://img.shields.io/discord/1139835312592392214?logo=discord&logoColor=white" alt="Discord"></a>
    <a href="https://github.com/ModelTC/lightllm/blob/main/LICENSE"><img src="https://img.shields.io/github/license/ModelTC/lightllm" alt="License"></a>
  </p>

  <p>
    <a href="https://lightllm-en.readthedocs.io/en/latest/">English Docs</a>
    &nbsp;|&nbsp;
    <a href="https://lightllm-cn.readthedocs.io/en/latest/">中文文档</a>
    &nbsp;|&nbsp;
    <a href="https://modeltc.github.io/lightllm-blog/">Tech Blogs</a>
    &nbsp;|&nbsp;
    <a href="https://discord.gg/WzzfwVSguU">Discord</a>
  </p>
</div>

---

LightLLM is a Python-based LLM inference and serving framework designed for **lightweight architecture**, **easy extensibility**, and **high-throughput serving**. Built with pure Python and Triton kernels, it draws on proven ideas across the open-source ecosystem—including FasterTransformer, TGI, vLLM, SGLang, and FlashAttention—while staying clean and hackable for both production deployment and systems research.

## Key Features

- **Lightweight & Hackable Architecture**: Pure-Python execution pipeline with Triton kernels makes adding new models, attention variants, or scheduling policies straightforward.
- **Token-Level & Multi-Level KV Cache**: Fine-grained [TokenAttention](https://lightllm-en.readthedocs.io/en/latest/framework/token_attention.html) memory management, multi-level prefix KV caching, and cross-DP prefix KV cache transfer.
- **Prefill-Decode (PD) Disaggregation**: Decoupled prefill and decode serving with multiprocess PD coordination for high-concurrency SLA-sensitive workloads.
- **High-Performance Decoding & Quantization**: Supports FP8/NVFP4 quantization, KV cache quantization, speculative decoding (MTP / EAGLE), and fast deterministic constrained decoding (Pre$^3$, ACL 2025 Outstanding Paper).
- **OpenAI & Anthropic Compatible APIs**: Drop-in OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/completions`) with tool/function calling and reasoning parsers, plus experimental Anthropic Messages API (`/v1/messages`).
- **Extensible Hardware Backends**: Modular platform backend layer supporting NVIDIA CUDA, Ascend, MUSA, and custom hardware plugins.

## News & Tech Blogs

- **[2025/11]** Prefix KV Cache Transfer between DP ranks is now supported — read the [technical deep dive](https://light-ai.top/lightllm-blog/2025/11/18/dp_kv_fetch.html).
- **[2025/09]** LightLLM [v1.1.0](https://www.light-ai.top/lightllm-blog/2025/09/03/lightllm.html) released.
- **[2025/08]** Pre$^3$ received an Outstanding Paper Award at [ACL 2025](https://2025.aclweb.org/program/awards/).
- **[2025/05]** Constrained decoding paper accepted by [ACL 2025](https://arxiv.org/pdf/2506.03887) (*Pre$^3$: Enabling Deterministic Pushdown Automata for Faster Structured LLM Generation*) — see our [blog post](https://www.light-ai.top/lightllm-blog/2025/06/15/pre3.html).
- **[2025/04]** Request scheduling paper published at [ASPLOS '25](https://dl.acm.org/doi/10.1145/3676641.3716011) (*Past-Future Scheduler for LLM Serving under SLA Guarantees*).
- **[2025/02]** LightLLM v1.0.0 released, achieving leading single-node H200 DeepSeek-R1 serving performance.

## Quick Start

### 1. Pull and Run via Docker (Recommended)

```bash
docker pull ghcr.io/modeltc/lightllm:main

docker run -it --gpus all -p 8000:8000 \
  --shm-size 16g \
  -v /path/to/models:/data/models \
  ghcr.io/modeltc/lightllm:main /bin/bash
```

### 2. Launch the API Server

```bash
python -m lightllm.server.api_server \
  --model_dir /data/models/Qwen3-8B \
  --port 8000
```

### 3. Send an OpenAI-Compatible Request

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-8B",
    "messages": [{"role": "user", "content": "What is LightLLM?"}],
    "max_tokens": 128
  }'
```

For full setup, multi-node serving, and deployment guides, see:
- [Installation Guide](https://lightllm-en.readthedocs.io/en/latest/getting_started/installation.html)
- [Quick Start](https://lightllm-en.readthedocs.io/en/latest/getting_started/quickstart.html)
- [DeepSeek Deployment Tutorial](https://lightllm-en.readthedocs.io/en/latest/tutorial/deepseek_deployment.html)
- [FAQ](https://lightllm-en.readthedocs.io/en/latest/faq.html)

## Supported Models

LightLLM supports mainstream open-source LLMs, multimodal models, and reward models:

| Category | Model Families |
| --- | --- |
| **LLMs & MoE** | DeepSeek (V2 / V3 / R1 / V3.2), Qwen (Qwen2 / Qwen3 / Qwen3-MoE), Llama / Llama 2 / Llama 3, Mixtral, Mistral, Gemma 3, Phi-3, InternLM / InternLM2, GLM-4 |
| **Multimodal & Audio** | Qwen-VL, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, InternVL, Gemma 3, Whisper |
| **Reward Models** | Qwen2 Reward, InternLM2 Reward |

See the full [Supported Models List](https://lightllm-en.readthedocs.io/en/latest/models/supported_models.html) and [Adding a New Model](https://lightllm-en.readthedocs.io/en/latest/models/add_new_model.html) guide.

## Performance

See the release benchmarks and analysis in the [v1.1.0 release blog](https://www.light-ai.top/lightllm-blog/2025/09/03/lightllm.html).

## Projects Using LightLLM

We welcome collaboration and contributions. If your project requires LightLLM support, please reach out or open a pull request.

**Open-source projects based on LightLLM or using LightLLM components:**
- [LoongServe, Peking University](https://github.com/LoongServe/LoongServe)
- [vLLM](https://github.com/vllm-project/vllm) (uses selected LightLLM kernels)
- [SGLang](https://github.com/sgl-project/sglang) (uses selected LightLLM kernels)
- [ParrotServe, Microsoft](https://github.com/microsoft/ParrotServe)
- [Aphrodite](https://github.com/aphrodite-engine/aphrodite-engine) (uses selected LightLLM kernels)
- [S-LoRA](https://github.com/S-LoRA/S-LoRA)
- [OmniKV, Ant Group](https://github.com/antgroup/OmniKV)
- [Lab4AI LightLLM + LlamaIndex](https://www.lab4ai.cn/project/detail?utm_source=LLM1&id=b417085ae8cd4dd0bef7161c3d583b15&type=project), [Lab4AI LightLLM + Qwen3-8B](https://www.lab4ai.cn/project/detail?utm_source=lightllmcapp&id=c98ff5d09528423d8dd6f5a063cb2a6&type=project)
- [LazyLLM](https://github.com/LazyAGI/LazyLLM)

**Academic works built on or referencing LightLLM:**
LightLLM's pure-Python design and token-level KV Cache management make it a convenient foundation for serving systems research:
- [ParrotServe (OSDI '24)](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan)
- [S-LoRA (MLSys '24)](https://proceedings.mlsys.org/paper_files/paper/2024/hash/906419cd502575b617cc489a1a696a67-Abstract-Conference.html)
- [LoongServe (SOSP '24)](https://dl.acm.org/doi/abs/10.1145/3694715.3695948)
- [ByteDance CXL (EuroSys '24)](https://dl.acm.org/doi/10.1145/3627703.3650061)
- [VTC (OSDI '24)](https://www.usenix.org/conference/osdi24/presentation/sheng)
- [OmniKV (ICLR '25)](https://openreview.net/forum?id=ulCAPXYXfa)
- [CaraServe](https://arxiv.org/abs/2401.11240), [LoRATEE](https://ieeexplore.ieee.org/abstract/document/10890445), [FastSwitch](https://arxiv.org/abs/2411.18424), and more.

## Community

Join our [Discord server](https://discord.gg/WzzfwVSguU) for discussions, questions, and updates. Contributions are always welcome!

## License

This repository is released under the [Apache-2.0](LICENSE) license.

## Acknowledgement

We learned a great deal from the following projects while building LightLLM:
- [FasterTransformer](https://github.com/NVIDIA/FasterTransformer)
- [Text Generation Inference (TGI)](https://github.com/huggingface/text-generation-inference)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://github.com/sgl-project/sglang)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/main)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [OpenAI Triton](https://github.com/openai/triton)

## Citation

If you use LightLLM or its research components in your work, please consider citing the relevant paper(s):

**Constrained Decoding** — [ACL 2025](https://arxiv.org/pdf/2506.03887) (Outstanding Paper Award):
```bibtex
@inproceedings{chen-etal-2025-pre3,
    title = "Pre$^3$: Enabling Deterministic Pushdown Automata for Faster Structured {LLM} Generation",
    author = "Chen, Junyi and Bai, Shihao and Wang, Zaijun and Wu, Siyu and Du, Chuheng and Yang, Hailong and Gong, Ruihao and Liu, Shengzhong and Wu, Fan and Chen, Guihai",
    editor = "Che, Wanxiang and Nabende, Joyce and Shutova, Ekaterina and Pilehvar, Mohammad Taher",
    booktitle = "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.acl-long.551/",
    doi = "10.18653/v1/2025.acl-long.551",
    pages = "11253--11267",
    ISBN = "979-8-89176-251-0",
}
```

**Request Scheduler** — [ASPLOS '25](https://dl.acm.org/doi/10.1145/3676641.3716011):
```bibtex
@inproceedings{gong2025past,
    title = {Past-Future Scheduler for LLM Serving under SLA Guarantees},
    author = {Gong, Ruihao and Bai, Shihao and Wu, Siyu and Fan, Yunqian and Wang, Zaijun and Li, Xiuhong and Yang, Hailong and Liu, Xianglong},
    booktitle = {Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2},
    pages = {798--813},
    year = {2025},
}
```
