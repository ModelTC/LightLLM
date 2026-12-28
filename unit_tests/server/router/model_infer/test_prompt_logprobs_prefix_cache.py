from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "prompt_logprobs, disable_prompt_cache, expected_prefix_len",
    [(-1, False, 4), (0, False, 0), (3, False, 0), (-1, True, 0)],
)
def test_prompt_logprobs_request_recomputes_gpu_prefix(
    monkeypatch, tmp_path, prompt_logprobs, disable_prompt_cache, expected_prefix_len
):
    from lightllm.common.req_manager import ReqManager
    from lightllm.server.core.objs.sampling_params import SamplingParams
    from lightllm.server.router.dynamic_prompt.radix_cache import RadixCache
    from lightllm.server.router.model_infer.infer_batch import InferReq, InferSamplingParams, g_infer_context
    from lightllm.server.router.model_infer.req_token_index import create_req_token_index
    from lightllm.utils import shm_utils

    # Another request has already cached the first 4 prompt tokens. Its KV slots never received top-k
    # prompt logprobs, and positions 1..4 would not be computed again, so a prompt-logprobs request
    # must not reuse them.
    prompt = [5, 6, 7, 8, 9, 10]
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: tmp_path.name)
    radix_cache = RadixCache(16, 0, page_size=1)
    radix_cache.insert(torch.tensor(prompt[:4]), torch.arange(4, dtype=torch.int64))
    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", False)
    monkeypatch.setattr(g_infer_context, "radix_cache", radix_cache)

    sample_params = SamplingParams()
    sample_params.top_k = -1
    sample_params.prompt_logprobs = prompt_logprobs
    sample_params.disable_prompt_cache = disable_prompt_cache
    shm_req = SimpleNamespace(
        sample_params=sample_params,
        input_len=len(prompt),
        shm_prompt_ids=SimpleNamespace(arr=prompt),
        prompt_cache_len=0,
        shm_cur_kv_len=0,
    )
    req_manager = ReqManager.__new__(ReqManager)
    req_manager.page_size = 1
    req_manager.req_to_token_indexs = torch.zeros((1, 16), dtype=torch.int32)
    req = InferReq.__new__(InferReq)
    req.req_manager = req_manager
    req.args = SimpleNamespace(page_size=1, req_token_index_mode="pin_mem_cache")
    req.shm_req = shm_req
    req.sampling_param = InferSamplingParams(shm_req, vocab_size=16)
    req.cur_kv_len = req.cur_output_len = req.hold_kv_len = req.req_idx = 0
    req.shared_kv_node = None
    req.mm_input_spans = []
    req.token_index = create_req_token_index(req, index_stream=None)

    # The hybrid match reads the same flag.
    assert req.sampling_param.disable_prompt_cache == (disable_prompt_cache or prompt_logprobs >= 0)

    req._match_radix_cache()

    assert req.cur_kv_len == req.hold_kv_len == expected_prefix_len
    assert shm_req.prompt_cache_len == shm_req.shm_cur_kv_len == expected_prefix_len
    assert radix_cache.get_refed_tokens_num() == expected_prefix_len
    if req.shared_kv_node is not None:
        radix_cache.dec_node_ref_counter(req.shared_kv_node)
    assert radix_cache.get_refed_tokens_num() == 0
