import uuid
import random
import threading
import dataclasses
import requests
from typing import Union, Optional
import torch
import time
import os
from collections import OrderedDict, deque
from typing import List, Dict
import multiprocessing.shared_memory as shm
from ..utils import MULTIMODAL_TOKEN_ID_START, get_shm_name_data, free_shm
from lightllm.utils.log_utils import init_logger
from sortedcontainers import SortedSet

from ..allocator import MemoryBlock
from ..embed_cache_client import CpuEmbedCacheClient

logger = init_logger(__name__)


@dataclasses.dataclass
class Record(object):
    id: int
    md5sum: str
    ref: int
    data: bool
    embed: bool
    createtime: float
    visittime: float
    token_id: int
    token_num: int
    mem_block: MemoryBlock

    def __hash__(self) -> int:
        return self.id


class InMemoryCache:
    def __init__(self, args) -> None:
        self.args = args
        self._id_to_records = dict()
        self._md5_to_record = dict()
        self._stable_token_id_enabled = os.getenv("LIGHTLLM_MM_STABLE_TOKEN_ID", "0").strip() == "1"
        self._stable_token_id_max = max(10000, int(os.getenv("LIGHTLLM_MM_STABLE_TOKEN_ID_MAX", "500000") or "500000"))
        self._md5_to_token_id: OrderedDict = OrderedDict()
        self._sorted_records = SortedSet(key=lambda x: (x.ref, x.visittime, x.id))
        self.capacity = max(1, args.cache_capacity)
        self.occupied = 0
        self.expired_secs = 60 * 60
        self.lock = threading.Lock()
        self.token_id_range_start = 0
        self.token_id_range_end = 0
        self.use_config_server = self.args.config_server_host and self.args.config_server_port
        self.cpu_embed_cache_client = CpuEmbedCacheClient(create_meta_data=True, init_shm_data=True, pin_shm=False)

    def _check_and_set_new_id_range(self, alloced_token_num):
        need_update_range = self.token_id_range_start + alloced_token_num >= self.token_id_range_end
        if need_update_range:
            if not self.use_config_server:
                if self.args.run_mode == "prefill":
                    range_index = self._set_prefill_node_random_token_id_range()
                    logger.warning(
                        "Config Server is disabled; selected a time-seeded probabilistic virtual "
                        f"multimodal token-ID range for node_id={self.args.pd_node_id}: slot={range_index}/"
                        f"9999, range=[{self.token_id_range_start}, {self.token_id_range_end}). This prevents "
                        "every Prefill node from starting at token ID 100000000, which could make different images "
                        "produce identical prompt-cache keys and cause a shared Decode node to reuse incorrect "
                        "multimodal KV cache entries. The 10000-range random selection greatly reduces that risk, "
                        f"but does not guarantee global uniqueness: any pair of nodes still has a "
                        f"{1 / 10000:.4%} probability of choosing the same range, and the "
                        "aggregate collision probability increases with the number of nodes. Use a shared Config "
                        "Server when strict range uniqueness is required, or disable the Decode node's dynamic "
                        "prompt cache as a correctness-first fallback."
                    )
                else:
                    self.token_id_range_start = MULTIMODAL_TOKEN_ID_START
                    self.token_id_range_end = 2 ** 63 - 1
            else:
                while True:
                    try:
                        from lightllm.utils.shm_port_args import get_shm_port_args

                        config_server_ip_port = (
                            f"{self.args.config_server_host}:{get_shm_port_args().config_server_port}"
                        )
                        url = f"http://{config_server_ip_port}/allocate_global_unique_multimodal_id_range"
                        from lightllm.utils.pd_wire_codec import get_pd_control_auth_headers

                        auth_headers = get_pd_control_auth_headers(self.args)
                        req_kwargs = {"headers": auth_headers} if auth_headers else {}
                        response = requests.get(url, **req_kwargs)
                        if response.status_code == 200:
                            id_range = response.json()
                            logger.info(f"get new multimodal id range {id_range}")
                            self.token_id_range_start = id_range["start_id"]
                            self.token_id_range_end = id_range["end_id"]
                            assert (
                                self.token_id_range_start + alloced_token_num < self.token_id_range_end
                            ), f"get multimodal id range error {self.token_id_range_start} {self.token_id_range_end}"
                            return
                        else:
                            raise RuntimeError(f"Failed to fetch ID range from config server: {response.status_code}")
                    except BaseException as e:
                        logger.exception(str(e))
                        time.sleep(3)
        return

    def _try_free_one(self) -> bool:
        if len(self._sorted_records) > 0 and self._sorted_records[0].ref <= 0:
            record: Record = self._sorted_records[0]
            if record.data:
                free_shm(get_shm_name_data(record.id))

            self.cpu_embed_cache_client.release_indexes(block=record.mem_block)
            del self._md5_to_record[record.md5sum]
            del self._id_to_records[record.id]
            del self._sorted_records[0]
            self.occupied -= 1
            return True
        return False

    def _free_to_alloc(self, free_min_count: int, new_md5_dict: Dict[str, int]) -> Dict[str, MemoryBlock]:
        deleted = 0
        while free_min_count > 0 and self._try_free_one():
            deleted += 1
            if deleted >= free_min_count:
                break

        if deleted < free_min_count:
            return {}

        alloc_md5_dict = {}
        for md5, token_alloc in new_md5_dict.items():
            alloc_mem_block = self.cpu_embed_cache_client.alloc_indexes(token_num=token_alloc)
            if alloc_mem_block is not None:
                alloc_md5_dict[md5] = alloc_mem_block
            else:
                _alloc_mem_block = None
                while self._try_free_one():
                    _alloc_mem_block = self.cpu_embed_cache_client.alloc_indexes(token_num=token_alloc)
                    if _alloc_mem_block is not None:
                        break
                if _alloc_mem_block is not None:
                    alloc_md5_dict[md5] = _alloc_mem_block
                else:
                    break

        if len(alloc_md5_dict) != len(new_md5_dict):
            # 放弃分配并放回
            for block in alloc_md5_dict.values():
                self.cpu_embed_cache_client.release_indexes(block)
            return {}
        else:
            return alloc_md5_dict

    def _add_ref(self, md5_sum):
        rec: Record = self._md5_to_record[md5_sum]
        self._update_record_ref(rec, 1)
        return

    def _del_ref(self, md5_sum):
        rec: Record = self._md5_to_record[md5_sum]
        self._update_record_ref(rec, -1)
        return

    def _update_record_ref(self, rec: Record, delta: int):
        self._sorted_records.remove(rec)
        rec.ref += delta
        rec.visittime = time.time()
        self._sorted_records.add(rec)
        return

    def _update_record_ref_by_id(self, id_: int, delta: int):
        rec: Record = self._id_to_records[id_]
        self._update_record_ref(rec, delta)
        return

    def _judge_enough_token_cache(self, md5sum_list: list[str], token_num_list: list[int]) -> bool:
        tmp_dict = {}
        for md5, token_num in zip(md5sum_list, token_num_list):
            tmp_dict[md5] = token_num
        return sum(tmp_dict.values()) < self.cpu_embed_cache_client.token_num / 3

    def alloc(self, md5sum_list: list[str], token_num_list: list[int]) -> Optional[list[dict]]:
        now = time.time()
        with self.lock:
            if not self._judge_enough_token_cache(md5sum_list=md5sum_list, token_num_list=token_num_list):
                return "error not enough embed cache"

            add_ref_m_list = []
            new_md5_dict = {}
            for m, token_need in zip(md5sum_list, token_num_list):
                if m in self._md5_to_record:
                    # 锁定
                    self._add_ref(m)
                    add_ref_m_list.append(m)
                else:
                    new_md5_dict[m] = token_need

            new_needed = len(new_md5_dict)

            alloc_md5_dict = self._free_to_alloc(
                free_min_count=new_needed - (self.capacity - self.occupied), new_md5_dict=new_md5_dict
            )
            for md5 in add_ref_m_list:
                # 解锁
                self._del_ref(md5)

            if len(alloc_md5_dict) == len(new_md5_dict):
                for md5sum, mem_block in alloc_md5_dict.items():
                    token_num = new_md5_dict[md5sum]
                    uid_int = uuid.uuid1().int
                    stable_key = (md5sum, int(token_num))
                    reused_tid = None
                    if self._stable_token_id_enabled and stable_key in self._md5_to_token_id:
                        reused_tid = self._md5_to_token_id[stable_key]
                        self._md5_to_token_id.move_to_end(stable_key)
                    if reused_tid is not None:
                        alloc_token_id = reused_tid
                    else:
                        self._check_and_set_new_id_range(token_num)
                        alloc_token_id = self.token_id_range_start
                        self.token_id_range_start += token_num
                        if self._stable_token_id_enabled:
                            self._md5_to_token_id[stable_key] = alloc_token_id
                            if len(self._md5_to_token_id) > self._stable_token_id_max:
                                self._md5_to_token_id.popitem(last=False)
                    rec = Record(
                        id=uid_int,
                        md5sum=md5sum,
                        ref=0,
                        data=False,
                        embed=False,
                        createtime=now,
                        visittime=now,
                        token_id=alloc_token_id,
                        token_num=token_num,
                        mem_block=mem_block,
                    )
                    self._id_to_records[uid_int] = rec
                    self._md5_to_record[md5sum] = rec
                    self._sorted_records.add(rec)
                    self.occupied += 1

                # 遍历加 ref
                results = []
                for md5 in md5sum_list:
                    self._add_ref(md5)
                    rec: Record = self._md5_to_record[md5]
                    results.append(
                        {
                            "id": rec.id,
                            "token_id": rec.token_id,
                            "start_index_in_embed_cache": rec.mem_block.start,
                            "token_num": rec.token_num,
                            "data_ready": rec.data,
                            "embed_ready": rec.embed,
                        }
                    )

                return results
            else:
                return None

    def release(self, ids: list[int]) -> None:
        with self.lock:
            for id_ in ids:
                self._update_record_ref_by_id(id_, -1)

    def set_items_data(self, ids: list[int]) -> None:
        with self.lock:
            for id_ in ids:
                rec = self._id_to_records.get(id_)
                if rec is not None:
                    rec.data = True

    def get_items_data(self, ids: list[int]) -> list[Optional[bool]]:
        with self.lock:
            return [self._id_to_records[id_].data if id_ in self._id_to_records else False for id_ in ids]

    def set_items_embed(self, ids: list[int]) -> None:
        with self.lock:
            for id_ in ids:
                rec = self._id_to_records.get(id_)
                if rec is not None:
                    rec.embed = True

    def get_items_embed(self, ids: list[int]) -> list[Optional[bool]]:
        with self.lock:
            return [self._id_to_records[id_].embed if id_ in self._id_to_records else False for id_ in ids]

    def _set_prefill_node_random_token_id_range(self):
        """Assign a probabilistic virtual token-ID range to this Prefill node.

        When no Config Server is available, different Prefill nodes cannot
        coordinate globally unique multimodal token IDs. Randomly selecting
        one of 10000 non-overlapping ranges makes nodes unlikely to generate
        the same virtual IDs, but it cannot guarantee uniqueness across nodes.

        ``token_id_range_end`` is an exclusive boundary, matching the range
        exhaustion check in ``_check_and_set_new_id_range``.
        """
        available_range_start = MULTIMODAL_TOKEN_ID_START
        available_range_end = 2 ** 63 - 1

        random.seed(time.time())
        range_index = random.randint(0, 9999)
        range_size = (available_range_end - available_range_start) // 10000
        self.token_id_range_start = available_range_start + range_index * range_size
        self.token_id_range_end = self.token_id_range_start + range_size
        return range_index
