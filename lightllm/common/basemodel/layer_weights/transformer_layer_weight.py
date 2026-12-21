from .base_layer_weight import BaseLayerWeight
from .meta_weights import BaseWeight, MMWeightTpl
from lightllm.common.quantization import Quantcfg


class TransformerLayerWeight(BaseLayerWeight):
    """Subclasses create their weights in __init__ and expose them as instance attributes."""

    def __init__(self, layer_num, data_type, network_config, quant_cfg):
        super().__init__()
        self.layer_num_ = layer_num
        self.data_type_ = data_type
        self.network_config_ = network_config
        self.quant_cfg: Quantcfg = quant_cfg

    def load_hf_weights(self, weights):
        for attr_name in dir(self):
            attr = getattr(self, attr_name, None)
            if isinstance(attr, MMWeightTpl) and len(attr.weight_names) >= 2:
                with self.lock:
                    attr.load_hf_weights(weights)
            elif isinstance(attr, BaseWeight):
                attr.load_hf_weights(weights)

    def get_quant_method(self, name):
        return self.quant_cfg.get_quant_method(self.layer_num_, name)
