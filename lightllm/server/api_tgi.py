import os
import collections
from typing import AsyncGenerator, Optional
from fastapi import BackgroundTasks, Request
from fastapi.responses import Response, JSONResponse
from fastapi.encoders import jsonable_encoder
from lightllm.server.core.objs.sampling_params import SamplingParams
from .multimodal_params import MultimodalParams
from .httpserver.manager import HttpServerManager
from .api_stream_obj import CustomStreamingResponse
import json

RETURN_LIST = os.getenv("RETURN_LIST", "FALSE").upper() in ["ON", "TRUE", "1"]


def format_tgi_params(params, num_beam: Optional[int] = None):
    """
    tgi params format -> lightllm server params format
    pub(crate) struct GenerateParameters {
        pub best_of: Option<usize>,
        pub temperature: Option<f32>,
        pub repetition_penalty: Option<f32>,
        pub frequency_penalty: Option<f32>,
        pub presence_penalty: Option<f32>,
        pub top_k: Option<i32>,
        pub top_p: Option<f32>,
        pub typical_p: Option<f32>,
        pub do_sample: bool,
        pub max_new_tokens: u32,
        pub return_full_text: Option<bool>,
        pub stop: Vec<String>,
        pub truncate: Option<usize>,
        pub watermark: bool,
        pub details: bool,
        pub decoder_input_details: bool,
        pub seed: Option<u64>,
    }
    """
    # same keys: temperature, repetition_penalty, frequency_penalty, presence_penalty,
    # top_k, top_p, do_sample, max_new_tokens
    # keys re-map
    if "return_details" not in params:
        params["return_details"] = params.pop("details", False)
    if "stop_sequences" not in params:
        params["stop_sequences"] = params.pop("stop", None)
    if params.get("best_of") is None:
        params["best_of"] = num_beam if num_beam is not None else 1
    elif num_beam is not None and num_beam != params["best_of"]:
        raise ValueError("num_beam and parameters.best_of must agree")
    # remove keys lightllm not used
    params.pop("typical_p", 0.0)
    params.pop("return_full_text", False)
    params.pop("stop", None)
    params.pop("truncate", None)
    params.pop("watermark", False)
    params.pop("details", False)
    params.pop("decoder_input_details", False)
    params.pop("seed", 0)
    return params


async def tgi_generate_impl(request: Request, httpserver_manager: HttpServerManager) -> Response:

    request_dict = await request.json()
    prompt = request_dict.pop("inputs")
    sample_params_dict = format_tgi_params(params=request_dict["parameters"], num_beam=request_dict.get("num_beam"))
    return_details = sample_params_dict.pop("return_details", False)
    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=httpserver_manager.tokenizer, **sample_params_dict)
    multimodal_params_dict = request_dict.get("multimodal_params", {})
    multimodal_params = MultimodalParams(**multimodal_params_dict)

    results_generator = httpserver_manager.generate(
        prompt,
        sampling_params,
        multimodal_params,
        request=request,
        compiled_grammar=await sampling_params.verify_cpu_async(httpserver_manager.output_grammar_compiler),
    )

    # Non-streaming case
    final_output_dict = collections.defaultdict(list)
    count_output_tokens_dict = collections.defaultdict(lambda: 0)
    tokens_dict = collections.defaultdict(list)
    logprobs_dict = collections.defaultdict(list)
    finish_status_dict = {}
    prompt_logprobs = None
    prompt_token_ids = None
    best_score = -float("inf")
    best_sub_id = 0
    async for sub_req_id, request_output, metadata, finish_status in results_generator:
        if "prompt_logprobs" in metadata:
            prompt_logprobs = metadata.pop("prompt_logprobs")
            prompt_token_ids = metadata.pop("prompt_token_ids", None)

        count_output_tokens_dict[sub_req_id] += 1
        final_output_dict[sub_req_id].append(request_output)
        logprobs_dict[sub_req_id].append(metadata.pop("logprobs"))
        if return_details:
            metadata["text"] = request_output
            tokens_dict[sub_req_id].append(metadata)
        if finish_status.is_finished():
            finish_status_dict[sub_req_id] = finish_status
            if metadata["cumlogprob"] > best_score:
                best_score = metadata["cumlogprob"]
                best_sub_id = sub_req_id

    ret = None
    beam_sequences = []
    for sub_id in list(final_output_dict.keys()):
        if return_details:
            beam_ret = {
                "generated_text": "".join(final_output_dict[sub_id]),
                "finish_reason": finish_status_dict[sub_id].get_finish_reason(),
                "generated_tokens": count_output_tokens_dict[sub_id],
                "logprob": tokens_dict[sub_id][-1]["cumlogprob"],
            }
            beam_sequences.append(beam_ret)
        if sub_id != best_sub_id:
            continue
        ret = {
            "generated_text": "".join(final_output_dict[sub_id]),
        }
        if return_details:
            ret["details"] = {
                "generated_tokens": count_output_tokens_dict[sub_id],
                "finish_reason": finish_status_dict[sub_id].get_finish_reason(),
                "tokens": tokens_dict[sub_id],
                "prompt_tokens": tokens_dict[sub_id][0]["prompt_tokens"],
            }
        if prompt_token_ids is not None:
            ret["prompt_token_ids"] = prompt_token_ids
        if prompt_logprobs is not None:
            ret["prompt_logprobs"] = prompt_logprobs
        ret["logprobs"] = logprobs_dict[sub_id]
    assert ret is not None
    if return_details:
        ret["details"]["beam_sequences"] = beam_sequences
    # wrap generation inside a Vec to match api-inference
    if RETURN_LIST:
        json_compatible_item_data = jsonable_encoder([ret])
    else:
        json_compatible_item_data = jsonable_encoder(ret)
    return JSONResponse(content=json_compatible_item_data)


async def tgi_generate_stream_impl(request: Request, httpserver_manager: HttpServerManager) -> Response:

    request_dict = await request.json()
    prompt = request_dict.pop("inputs")
    sample_params_dict = format_tgi_params(params=request_dict["parameters"], num_beam=request_dict.get("num_beam"))
    return_details = sample_params_dict.pop("return_details", False)
    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=httpserver_manager.tokenizer, **sample_params_dict)
    if sampling_params.best_of != 1:
        raise ValueError("stream api only supports best_of == 1")
    multimodal_params_dict = request_dict.get("multimodal_params", {})
    multimodal_params = MultimodalParams(**multimodal_params_dict)

    results_generator = httpserver_manager.generate(
        prompt,
        sampling_params,
        multimodal_params,
        request=request,
        compiled_grammar=await sampling_params.verify_cpu_async(httpserver_manager.output_grammar_compiler),
    )

    # Streaming case
    async def stream_results() -> AsyncGenerator[bytes, None]:
        final_output = []
        async for _, request_output, metadata, finish_status in results_generator:
            ret = {
                "token": {
                    "id": metadata.get("id", None),
                    "text": request_output,
                    "logprob": metadata.get("logprob", None),
                    "special": metadata.get("special", False),
                    "count_output_tokens": metadata.get("count_output_tokens", 0),
                    "prompt_tokens": metadata.get("prompt_tokens", 0),
                },
                "generated_text": None,
                "finished": finish_status.is_finished(),
                "finish_reason": finish_status.get_finish_reason(),
                "details": None,
            }
            ret["token"]["logprobs"] = metadata["logprobs"]
            final_output.append(request_output)
            if ret["finished"]:
                ret["generated_text"] = "".join(final_output)
                if return_details:
                    ret["details"] = {
                        "generated_tokens": len(final_output),
                        "finish_reason": finish_status.get_finish_reason(),
                        "prompt_tokens": metadata.get("prompt_tokens", 0),
                    }
            if "prompt_logprobs" in metadata:
                ret["prompt_logprobs"] = metadata["prompt_logprobs"]
                ret["prompt_token_ids"] = metadata.get("prompt_token_ids")

            yield "data:" + json.dumps(ret, ensure_ascii=False) + "\n\n"

    from .api_openai import _safe_stream_wrapper

    background_tasks = BackgroundTasks()
    return CustomStreamingResponse(
        _safe_stream_wrapper(stream_results()), media_type="text/event-stream", background=background_tasks
    )
