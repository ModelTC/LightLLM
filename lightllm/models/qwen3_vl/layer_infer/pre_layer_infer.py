import torch
import torch.distributed as dist
from lightllm.models.qwen3_vl.infer_struct import Qwen3VLInferStateInfo
from lightllm.common.basemodel.triton_kernel.multimodal_emb import multimodal_emb
from lightllm.distributed.communication_op import all_reduce
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from ..layer_weights.pre_and_post_layer_weight import Qwen3VLPreAndPostLayerWeight


class Qwen3VLMultimodalPreLayerInfer(LlamaMultimodalPreLayerInfer):
    def __init__(self, network_config):
        super().__init__(network_config)
        return

    def context_forward(
        self, input_ids, infer_state: Qwen3VLInferStateInfo, layer_weight: Qwen3VLPreAndPostLayerWeight
    ):
        img_start_token_ids = []
        img_token_lens = []
        img_start_locs_in_cache = []
        embedding = layer_weight.wte_weight_
        device = input_ids.device
        dtype = embedding.data_type_
        hidden_size = embedding.dim
        packed_embedding = getattr(embedding, "is_packed_embedding", False)

        for batch_id, p in enumerate(infer_state.multimodal_params):
            # images 与 audios 共用后续 multimodal_emb / apply_deepstack 的定位信息。
            # embedding 只取 cache[:, 0, :]，音频写入后这里是正确的；deepstack 阶段会
            # 再按同一批 loc 叠加 cache[:, 1:, :]，因此音频占用的 slot 在写入时必须把
            # 无用的 deepstack 层清零（见 offload_embed_tensor_to_cache），否则会叠加上脏数据。
            for img in p["images"] + p["audios"]:
                # skip the same image
                if img["token_id"] in img_start_token_ids:
                    continue
                img_start_token_ids.append(img["token_id"])
                img_token_lens.append(img["token_num"])
                img_start_locs_in_cache.append(img["start_index_in_embed_cache"])
        out = (
            embedding(input_ids=input_ids, alloc_func=self.alloc_tensor)
            if packed_embedding
            else torch.zeros((len(input_ids), hidden_size), dtype=dtype, device=device)
        )

        from lightllm.server.router.model_infer.infer_batch import g_infer_context

        cpu_embed_cache_client = g_infer_context.cpu_embed_cache_client
        cpu_embed_cache_tensor = (
            torch.empty((0, 0, hidden_size), dtype=dtype, device=device)
            if cpu_embed_cache_client is None
            else cpu_embed_cache_client.cpu_embed_cache_tensor
        )
        infer_state.cpu_embed_cache_tensor = cpu_embed_cache_tensor

        assert cpu_embed_cache_tensor.shape[2] == hidden_size, (
            f"Dimension mismatch: text weight dimension is {hidden_size}, "
            f"but image embed dimension is {cpu_embed_cache_tensor.shape[2]}"
        )
        # each tp will fill the img embeds, should divide by world_size
        infer_state.img_start_token_ids = torch.tensor(
            img_start_token_ids, dtype=torch.long, device="cpu", pin_memory=True
        ).to(device=device, non_blocking=True)
        infer_state.img_token_lens = torch.tensor(img_token_lens, dtype=torch.long, device="cpu", pin_memory=True).to(
            device=device, non_blocking=True
        )
        infer_state.img_start_locs_in_cache = torch.tensor(
            img_start_locs_in_cache, dtype=torch.long, device="cpu", pin_memory=True
        ).to(device=device, non_blocking=True)
        infer_state.input_ids = input_ids

        multimodal_emb(
            out=out,
            prompt_ids=input_ids,
            text_weight_embs=embedding.qweight if packed_embedding else embedding.weight,
            embed_cache=cpu_embed_cache_tensor,
            img_token_lens=infer_state.img_token_lens,
            img_start_token_ids=infer_state.img_start_token_ids,
            img_start_locs_in_cache=infer_state.img_start_locs_in_cache,
            tp_text_start_token_id=layer_weight.wte_weight_.tp_vocab_start_id,
            tp_text_end_token_id=layer_weight.wte_weight_.tp_vocab_end_id,
            tp_world_size=self.tp_world_size_,
            skip_text_embeddings=packed_embedding,
        )
        if self.tp_world_size_ > 1:
            all_reduce(out, group=infer_state.dist_group, op=dist.ReduceOp.SUM, async_op=False)
        return out
