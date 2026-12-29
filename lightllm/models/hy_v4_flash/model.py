"""Tencent Hy4.1 Flash BF16 eager inference with LightLLM request and token ownership."""

from typing import Sequence

import torch

from lightllm.common.attention.state.full_att.mla.mla_state import MLAConfig, MLAFullAttentionState
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.triton_kernel.gather_token_id import gather_token, gather_token_prefill_decode_mixed
from .cache import HyPagedCache
from .layer_weights.layout import HyFlashPreAndPostWeight, HyFlashTransformerWeight


class HyV4FlashTpPartModel(TpPartBaseModel):
    pre_and_post_weight_class = HyFlashPreAndPostWeight
    transformer_weight_class = HyFlashTransformerWeight

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict,
        args: object,
        *,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list[MLAFullAttentionState]:
        cfg = cls.normalize_model_config(model_config=model_config)
        layout = MLAConfig(
            logical_layer_groups=tuple((i,) for i in model_logical_layer_ids),
            latent_dim=HyPagedCache.width(config=cfg),
            latent_dtype=torch.bfloat16,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
        )
        return [MLAFullAttentionState(layout_config=layout, page_size=args.page_size)]

    def prepare_attention_states(self) -> None:
        (self.cache_state,) = self.create_full_att_states(
            model_config=self.config,
            args=self.args,
            model_logical_layer_ids=tuple(range(self.layers_num)),
            tp_rank=self.tp_rank_,
            tp_world_size=self.tp_world_size_,
        )
        self.att_state_manager.register_state(model_role=self.att_state_role, state=self.cache_state)

    def load_weights(self, weight_dict: dict | None) -> None:
        if weight_dict is not None:
            raise ValueError("HY requires an indexed safetensors checkpoint")
        self.pre_post_weight.load_checkpoint(directory=self.weight_dir_)
        for weight in self.trans_layers_weight:
            weight.bind_shards()

    def init_runtime(self) -> None:
        self.req_manager.bind_hold_page(self.att_state_manager.full_att_allocator.hold_token_indices)
        self._check_mem_size()

    @torch.no_grad()
    def forward(self, model_inputs: Sequence[ModelInput]) -> list[ModelOutput]:
        outputs = []
        for batch in model_inputs:
            batch.to_cuda()
            ids = batch.input_ids
            if ids is None and batch.batch_size == 0:
                ids = batch.b_req_idx.new_empty((0,), dtype=torch.long)
            if ids is None:
                ids = gather_token(
                    req_to_next_token_ids=self.req_manager.req_sampling_params_manager.req_to_next_token_ids,
                    b_req_idx=batch.b_req_idx,
                    b_mtp_index=batch.b_mtp_index,
                )
            if batch.is_prefill and self.args.enable_prefill_decode_mixed and ids.numel():
                gather_token_prefill_decode_mixed(
                    input_ids=ids,
                    req_to_next_token_ids=self.req_manager.req_sampling_params_manager.req_to_next_token_ids,
                    b_req_idx=batch.b_req_idx,
                    b_mtp_index=batch.b_mtp_index,
                    b_is_decode_req=batch.b_is_decode_req,
                    b_prefill_start_loc=batch.b_prefill_start_loc,
                )
            event = None
            if batch.is_prefill:
                event = torch.cuda.Event()
                event.record()
            prompt = batch.is_prefill and self.return_all_prompt_logics
            rows = []
            ready = batch.b_ready_cache_len if batch.is_prefill else batch.b_seq_len - 1
            lengths = torch.stack((batch.b_req_idx, ready, batch.b_seq_len), dim=1).tolist()
            cursor = 0
            for i, (req, start, end) in enumerate(lengths):
                slots = self.req_manager.req_to_token_indexs[req, :end]
                images = batch.multimodal_params[i]["images"] if batch.is_prefill else []
                delta = 0 if batch.is_prefill else batch.b_position_delta[i]
                row = self._step(
                    ids=ids[cursor : cursor + end - start], slots=slots, images=images, delta=delta, prompt=prompt
                )
                rows.append(row)
                cursor += end - start
            if cursor != ids.numel():
                raise ValueError("HY packed token count does not match request lengths")
            last = torch.cat([x[-1:] for x in rows]) if rows else torch.empty((0, self.vocab_size), device=ids.device)
            outputs.append(
                ModelOutput(
                    logits=last,
                    prompt_logics=torch.cat(rows) if prompt and rows else None,
                    prefill_mem_indexes_ready_event=event,
                )
            )
        return outputs

    def _verify_params(self) -> None:
        super()._verify_params()
        if self.quant_type not in (None, "none") or self.data_type != torch.bfloat16 or self.args.llm_kv_type != "None":
            raise ValueError("HY requires BF16 weights and native BF16 latent cache")
        if self.args.mtp_mode is not None or self.enable_tpsp_mix_mode:
            raise ValueError("HY eager inference does not implement speculative decoding or sequence parallelism")

    def _init_weights(self, start_layer_index: int = 0) -> None:
        self.pre_post_weight = self.pre_and_post_weight_class(
            data_type=self.data_type, network_config=self.config, weight_dir=self.weight_dir_
        )
        self.text = self.pre_post_weight.text
        self.hy_config = self.pre_post_weight.config
        self.trans_layers_weight = [
            self.transformer_weight_class(
                layer_num=i, data_type=self.data_type, network_config=self.config, quant_cfg=self.quant_cfg, block=block
            )
            for i, block in enumerate(self.text.layers)
        ]

    def _init_infer_layer(self, start_layer_index: int = 0) -> None:
        self.layers_infer = self.text.layers

    def _init_att_backend(self) -> None:
        # Eager HY blocks consume paged latents directly, with no workspace or graph capture.
        return

    def _step(
        self, ids: torch.Tensor, slots: torch.Tensor, images: list[dict], delta: int | torch.Tensor, prompt: bool
    ) -> torch.Tensor:
        end = len(slots)
        start = end - len(ids)
        cfg = self.text.config
        cache = HyPagedCache(storage=self.cache_state.storage, slots=slots, ready=start, config=self.config)
        positions = torch.arange(start, end, device=ids.device)
        position_ids = (positions + delta).expand(3, -1).clone()
        if images:
            ids = ids.clone()
            self._image_positions(ids=ids, start=start, position_ids=position_ids, images=images)
        embeds = self.text.embed_tokens(ids)
        if images:
            self._insert_images(embeds=embeds, start=start, images=images)
        ngrams = cache.ngrams(ids=ids, order=cfg.ngram_size, pad=cfg.ple_pad_id)
        mask = (ids != self.hy_config.image_token_id) & (ids != self.hy_config.video_token_id) & (ids != cfg.ple_pad_id)
        keys = torch.arange(max(0, start + 1 - cfg.sliding_window), end, device=ids.device)
        distance = positions[:, None] - keys
        sliding = torch.zeros_like(distance, dtype=embeds.dtype)
        sliding.masked_fill_((distance < 0) | (distance >= cfg.sliding_window), torch.finfo(embeds.dtype).min)
        masks = {
            "indexed_attention": torch.arange(end + 1, device=ids.device).unsqueeze(0),
            "sliding_attention": sliding[None, None],
        }
        result = self.text(
            inputs_embeds=embeds.unsqueeze(0),
            attention_mask=masks,
            position_ids=position_ids[:, None],
            cache=cache,
            use_cache=True,
            ple_input_ids=ngrams,
            ple_mask=mask[None],
            return_dict=True,
        )
        hidden = result.last_hidden_state[0]
        # 与官方 HYV4FlashForConditionalGeneration 一致，输出投影在 FP32 下完成。
        logits = self.text.lm_head((hidden if prompt else hidden[-1:]).float())
        return logits

    def _image_positions(self, ids: torch.Tensor, start: int, position_ids: torch.Tensor, images: list[dict]) -> None:
        end = start + len(ids)
        shift = 0
        for image in images:
            first = image["start_idx"]
            last = first + image["token_num"]
            _, _, width, delta = image["grid_thwd"]
            left, right = max(start, first), min(end, last)
            if left < right:
                local = torch.arange(left - first, right - first, device=ids.device)
                span = slice(left - start, right - start)
                ids[span] = self.hy_config.image_token_id
                position_ids[:, span] = first + shift
                position_ids[1, span] += local // width
                position_ids[2, span] += local % width
            shift += delta
            position_ids[:, max(0, last - start) :] += delta

    def _insert_images(self, embeds: torch.Tensor, start: int, images: list[dict]) -> None:
        from lightllm.server.router.model_infer.infer_batch import g_infer_context

        for image in images:
            first = image["start_idx"]
            left, right = max(start, first), min(start + len(embeds), first + image["token_num"])
            if left < right:
                cache = g_infer_context.cpu_embed_cache_client.cpu_embed_cache_tensor
                src = image["start_index_in_embed_cache"] + left - first
                embeds[left - start : right - start].copy_(cache[src : src + right - left, 0, :], non_blocking=True)
