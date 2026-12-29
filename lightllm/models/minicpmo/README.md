# MiniCPM-o 5.5

Use the original [openbmb/MiniCPM-o-5_5 checkpoint](https://huggingface.co/openbmb/MiniCPM-o-5_5) in BF16. Keep the tokenizer, Jinja template, `config.json`, shard index and all 16 weight shards together. Earlier MiniCPM-o versions use different backbones.

Use an isolated environment with `transformers==5.27.0` for the MiniCPM-V 4.7 vision tower and Whisper layers. The default repository pin predates these vision classes. Install an `sgl-kernel` build compatible with PyTorch and CUDA for the Qwen3.5 GDN prefill operator. The LightLLM adapter reads named tensors from safetensors and uses the fast tokenizer JSON without executing the checkpoint's Python code.

## Input and output

The decoder accepts text and interleaved images and audio clips and produces text. Use the checkpoint chat template with `image_url`, `audio_url` and `text` parts in the desired order. Each image uses the single-view 16x downsampling path (`max_slice_nums=1`). A square image contributes 64 visual embeddings. Audio is resampled to mono 16 kHz, with 10 embeddings per second and a maximum of 30 seconds per clip. Submit individual frames as images for video inputs. Use `--disable_vision --disable_audio` for text-only operation.

The server uses the existing Qwen3.5 MoE GDN and full-attention kernels, including the existing prefill and decode caches. The checkpoint stores the schedule in `layer_types`. The adapter verifies the periodic schedule and maps `llm.model.*` and `llm.lm_head.*` to the decoder's weight names. Visual positions include the image boundary tokens when computing the canvas and the subsequent decode offset.

The text generation interface does not run the TTS head, synthesize speech, accept a continuous duplex session or perform multi-slice image tiling.

## Offline checks

Run `python -m pytest -q unit_tests/models/minicpmo` for configuration, token allocation and canvas tests. To exercise decoder startup and generation with a full local checkpoint, use the repository static runner. This checks execution with synthetic token IDs. It does not score task accuracy.

```bash
LIGHTLLM_UNIQUE_SERVICE_NAME_ID=minicpmo55 CUDA_VISIBLE_DEVICES=0,1 \
python test/benchmark/static_inference/static_benchmark.py \
  --model_dir "$MODEL_DIR" --tp 2 --data_type bf16 --disable_cudagraph \
  --input_len 32 --output_len 3 --batch_size 1 --max_req_total_len 512 \
  --max_total_token_num 2048 --batch_max_tokens 256 --chunked_prefill_sizes 256 \
  --warmup_iters 0 --bench_iters 1
```
