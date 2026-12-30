import torch
import numpy as np
import threading
from lightllm.common.basemodel.layer_weights.meta_weights import BaseWeight
from lightllm.platform import to_device
from lightllm.utils.dist_utils import get_current_device_id, get_current_rank_in_dp, get_dp_world_size


class BaseLayerWeight:
    def __init__(self):
        self.tp_rank_ = get_current_rank_in_dp()
        self.tp_world_size_ = get_dp_world_size()
        self.lock = threading.Lock()

    def load_hf_weights(self, weights):
        """
        load weights
        """
        for attr_name in dir(self):
            attr = getattr(self, attr_name, None)
            if isinstance(attr, BaseWeight):
                attr.load_hf_weights(weights)

    def verify_load(self):
        """
        verify all load is ok
        """
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, BaseWeight):
                if hasattr(self, "layer_num_"):
                    layer_num = self.layer_num_
                else:
                    layer_num = None
                assert attr.verify_load(), f"Loading {attr_name} of layers {layer_num} fails."

    def _cuda(self, cpu_tensor):
        cast_tensor = cpu_tensor.contiguous().to(self.data_type_)
        return to_device(
            tensor=cast_tensor,
            device_id=get_current_device_id(),
        )
