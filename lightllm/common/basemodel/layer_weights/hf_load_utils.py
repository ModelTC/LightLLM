import torch
import os
import gc
from safetensors import safe_open
from tqdm import tqdm
import lightllm.utils.petrel_helper as utils
from lightllm.platform import get_runtime
from lightllm.utils.dist_utils import get_current_device_id


def load_func(
    file_,
    use_safetensors=False,
    pre_post_layer=None,
    transformer_layer_list=None,
    weight_dir=None,
    weight_key_filter=None,
):
    # fix bug for 多线程加载的时候，每个线程内部的设备上下文会切回 0， 修改后来保证不会出现bug
    get_runtime().set_device(device=get_current_device_id())

    if use_safetensors:
        with safe_open(os.path.join(weight_dir, file_), "pt", "cpu") as checkpoint:
            keys = checkpoint.keys()
            if weight_key_filter is not None:
                keys = weight_key_filter(keys)
            weights = {key: checkpoint.get_tensor(key) for key in keys}
    else:
        weights = utils.PetrelHelper.load(os.path.join(weight_dir, file_), map_location="cpu")

    if pre_post_layer is not None:
        pre_post_layer.load_hf_weights(weights)
    if transformer_layer_list is not None:
        for layer in transformer_layer_list:
            layer.load_hf_weights(weights)
    del weights
    gc.collect()


def load_hf_weights(
    data_type, weight_dir, pre_post_layer=None, transformer_layer_list=None, weight_dict=None, weight_key_filter=None
):
    if isinstance(data_type, str):
        data_type = torch.float16 if data_type == "fp16" else torch.float32
    if pre_post_layer is not None:
        assert pre_post_layer.data_type_ == data_type, "type is not right"
    if transformer_layer_list is not None:
        assert transformer_layer_list[0].data_type_ == data_type, "type is not right"
    if weight_dict:
        if pre_post_layer is not None:
            pre_post_layer.load_hf_weights(weight_dict)
        if transformer_layer_list is not None:
            for layer in transformer_layer_list:
                layer.load_hf_weights(weight_dict)
        del weight_dict
        return
    use_safetensors = True
    files = utils.PetrelHelper.list(weight_dir, extension="all")
    candidate_files = list(filter(lambda x: x.endswith(".safetensors"), files))
    if len(candidate_files) == 0:
        use_safetensors = False
        candidate_files = list(filter(lambda x: x.endswith(".bin"), files))
    assert len(candidate_files) != 0, "can only support pytorch tensor and safetensors format for weights."
    from functools import partial
    from multiprocessing.pool import ThreadPool as Pool

    partial_func = partial(
        load_func,
        use_safetensors=use_safetensors,
        pre_post_layer=pre_post_layer,
        transformer_layer_list=transformer_layer_list,
        weight_dir=weight_dir,
        weight_key_filter=weight_key_filter,
    )  # noqa
    worker = int(os.environ.get("LOADWORKER", 1))
    with Pool(worker) as p:
        iterator = p.imap_unordered(partial_func, candidate_files, chunksize=1)
        desc_str = f"pid {os.getpid()} Loading model weights with {worker} workers"
        iterator = tqdm(iterator, total=len(candidate_files), desc=desc_str)

        for _ in iterator:
            pass

    # TODO(cudaHostRegister-fragmentation): safe_open(mmap) 多线程并发读取大权重会向 Linux page cache
    # 灌入海量文件页并引发内存碎片，导致后续大块 cudaHostRegister 失败；可在此处加载完成后
    # （多 rank 同步后）尝试 os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED) 或 O_DIRECT 等方案
    # 消除 page cache 碎片，从而让 cuda_host_memory 恢复整块（chunked=False）注册。
    return
