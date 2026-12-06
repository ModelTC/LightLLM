Qwen4
=====

Supported configurations
------------------------

The released Qwen4-35B-A3B checkpoint uses ``qwen4_moe`` /
``Qwen4MoeForConditionalGeneration``; its text configuration uses
``qwen4_moe_text``. Its configuration keys and weight names are identical to
the earlier ``qwen4_exp`` / ``qwen4_exp_text`` configurations, so both names
map to the same implementation in ``lightllm/models/qwen4_exp``, as in vLLM.

The model combines gated residuals (hyper-connections), n-gram and per-layer
embeddings, QSA sparse attention, GDN linear attention, a vision encoder and an
MTP head. Reusable operations live in ``lightllm/common/gated_residual``,
``lightllm/common/ngram_embedding`` and ``lightllm/common/qsa``.

A typical launch::

    python -m lightllm.server.api_server --model_dir Qwen4-35B-A3B --tp 2 \
        --trust_remote_code --linear_att_ssm_data_type float32 \
        --offload_ngram_embedding \
        --reasoning_parser qwen3 --tool_call_parser qwen3_coder

Add ``--mtp_mode eagle_with_att --mtp_step 3`` to use the checkpoint's MTP head.

Chat encoding
-------------

Load the tokenizer with ``--trust_remote_code``. ``Qwen4Tokenizer`` implements
``apply_chat_template`` in Python and has no Jinja template. LightLLM takes token
IDs directly from this encoder, so literal control strings in user messages,
such as ``<think>`` or ``<|im_end|>``, remain user text. Prompts given as token
IDs are counted without re-encoding. Image content stays structured, and the
multimodal tokenizer expands image placeholders into embedding-cache ranges.

The native encoder receives its declared thinking argument; the server's other
thinking alias is omitted, and unknown user options still produce an error.
Reasoning and tool delimiters that are special tokens are kept until their
parsers run. ``reasoning_effort`` and ``chat_template_kwargs.enable_thinking``
use the same thinking-mode selection as the output parser. Generation stops on
every EOS id in ``generation_config.json``.

The tokenizer reads a tiktoken file, which requires ``blobfile``.

Checkpoint compatibility
------------------------

The configuration loader accepts ``full_attention``, ``indexed_attention`` and
``qwen_sparse_attention`` for QSA layers and validates the periodic layout. It
reads ``rope_parameters`` when legacy RoPE fields are absent. The n-gram shard
count defaults to 512 unless ``text_config`` sets it.

Inference options
-----------------

``--offload_ngram_embedding`` keeps the n-gram embedding tables in pinned CPU
memory and gathers the requested rows onto the GPU.

QSA supports BF16 KV storage and ``--llm_kv_type fp8kv_spt``. The FP8 format
stores main KV and pooled indexer keys as e4m3 with unit scales and does not
accept calibration files. With ``--page_size 4``, pooled indexer keys use one
entry per compression group, and unfinished groups use request-local ring
storage that includes MTP candidate capacity.

``--enable_ep_moe`` supports unquantized BF16 experts through DeepEP and
DeepGEMM, for ordinary prefill/decode and CUDA Graphs. Microbatch overlap still
requires quantized experts.

GDN supports ``--ssm_state_mode native`` and ``replay``. MTP acceptance trims
rejected tokens for both the GDN state and the lexical (n-gram) state.

Tensor-parallel reductions of the residual stream accumulate shards in rank
order in FP64, so the result does not depend on the reduction algorithm. On
H100 with TP4/TP8, BF16 weights and fixed MTP2-4, decode batches of up to 64
verification rows use a replicated decode path that keeps the full residual on
every rank while experts stay distributed. Larger batches and other
configurations use the regular path.

Validation
----------

Qwen4-35B-A3B on two H200 GPUs (TP2, BF16, FP32 SSM state, vision encoder with
``--vit_att_backend sdpa``): chat, thinking on/off, tool calls, images and
streaming pass; GSM8K (200 questions, greedy) scores 196 both without MTP and
with ``eagle_with_att`` MTP3, which accepts 2.82 tokens per step on average.
Numerical and cache-state tests are in ``unit_tests/models/qwen4_exp/`` and the
corresponding ``unit_tests/common/`` directories.
