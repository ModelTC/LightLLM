"""Capture only new, complete DeepSeek V4.1 pages at accepted decode boundaries."""
import torch
import xxhash


class DecodeDelta:
    def __init__(self, manager):
        self.manager = manager
        self.page_tokens = manager.big_page_tokens
        self.published = 0
        self.dropped = 0
        # The only non-empty bounded regions on Step927 are absolute-position SWA rings.
        # Require enough space for all rows of a verification pass beyond a page boundary.
        for spec in manager.layout.bounded_specs:
            ring = getattr(spec.state, "swa_buffer", None)
            if ring is None or ring.shape[2] < spec.shape[1] + manager.backend.args.mtp_step:
                raise ValueError("Decode delta needs an SWA ring with speculative lookahead")

    def crosses(self, req, width):
        end = (req.cur_kv_len // self.page_tokens + 1) * self.page_tokens
        return end > req.shm_req.input_len and end <= req.cur_kv_len + width

    def capture(self, packs, stream):
        # _pre_post_handle sees accepted rows only. Token IDs are published later, so retain
        # the exact row's snapshot until its corresponding update pack has been applied.
        for pack in packs:
            req = pack.req_obj
            end = req.shm_req.input_len + pack.output_len - 1
            if end <= req.shm_req.input_len or end % self.page_tokens:
                continue
            if (
                req.sampling_param.disable_prompt_cache
                or req.infer_aborted
                or req.pd_task_failed_num
                or self.manager._is_multimodal_req(req)
                or not req.skip_radix_cache
            ):
                continue
            if req.cur_kv_len < end or req.cur_kv_len - end > self.manager.backend.args.mtp_step:
                continue
            self._snapshot(pack, end, stream)

    def _snapshot(self, pack, end, stream):
        mgr, req = self.manager, pack.req_obj
        store = mgr.store
        ring = store.acquire_ring_slot()
        if ring is None:
            self.dropped += 1
            return
        try:
            idx = req.token_index.get_cpu_token_indexes(end - self.page_tokens, end)
            with torch.cuda.stream(stream):
                idx = mgr._stage_indices(ring, idx)
                for state, layout in mgr.layout.full_layouts:
                    state.write_to_cpu(
                        token_indices=idx, cpu_page_buffers=store.ring_buffer, cpu_page_indices=[ring], layout=layout
                    )
                for spec in mgr.layout.bounded_specs:
                    dst = store.ring_buffer[ring, spec.byte_start : spec.byte_end].view(spec.dtype).view(spec.shape)
                    spec.state._copy_window(req_idx=req.req_idx, external=dst, state_token_len=end, write=True)
                event = torch.cuda.Event()
                event.record(stream)
            # A later verify may overwrite the ring. The copy must retire before yielding
            # execution to the next round, including when the request immediately finishes.
            event.synchronize()
            pack.delta_snapshot = (ring, end, store.generation)
        except BaseException:
            stream.synchronize()
            store.release_ring_slot(ring)
            raise

    def publish(self, pack):
        req = pack.req_obj
        ring, end, generation = pack.delta_snapshot
        store = self.manager.store
        try:
            if req.infer_aborted or req.shm_req.shm_cur_output_len < pack.output_len or generation != store.generation:
                return
            # Use exactly the little-endian 64-bit token representation used by compute_token_list_hash.
            tokens = req.shm_req.shm_prompt_ids.arr[:end].astype("uint64", copy=False)
            key = xxhash.xxh3_128_intdigest(tokens), end
            slot, gen, *_ = store.reserve_write_slot_info(key, touch_existing=False)
            if slot is None:
                return
            ok = False
            try:
                if gen == generation:
                    self.manager._copy_ring_to_slab(ring, slot)
                    ok = True
            finally:
                self.published += int(store.finish_write_slot(slot, gen, ok)[0])
        finally:
            store.release_ring_slot(ring)
            del pack.delta_snapshot
