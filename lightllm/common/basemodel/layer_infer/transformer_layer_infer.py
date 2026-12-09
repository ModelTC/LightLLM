from .base_layer_infer import BaseLayerInfer


class TransformerLayerInfer(BaseLayerInfer):
    """ """

    def __init__(self, layer_num, network_config):
        super().__init__()
        self.layer_num_ = layer_num
        self.network_config_ = network_config
        self.rope = None
        return

    def init_rope(self, dtype, max_seq_length: int, device: str = "cuda", shared_rope=None):
        pass
