from lightllm.common.basemodel import InferStateInfo


class Gemma3InferStateInfo(InferStateInfo):
    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        if self.is_prefill:
            self.max_seq_len = self.max_kv_seq_len
        return
