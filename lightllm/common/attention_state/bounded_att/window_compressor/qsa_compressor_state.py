from .window_compressor_state import WindowCompressorState, WindowCompressorStateConfig


class QSACompressorState(WindowCompressorState):
    def __init__(
        self,
        logical_layer_ids,
        indexer_head_dim,
        rotary_dim,
        compress_ratio,
        dtype,
        request_capacity,
        mtp_step,
        tp_rank,
        tp_world_size,
        device,
    ):
        super().__init__(
            WindowCompressorStateConfig(
                logical_layer_ids=logical_layer_ids,
                window_size=compress_ratio,
                compress_stride=compress_ratio,
                # Each row holds [raw indexer key | cos | sin].
                state_dim=indexer_head_dim + 2 * rotary_dim,
                target="indexer",
                dtype=dtype,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            request_capacity,
            mtp_step,
            device,
        )

    def get_state_type(self):
        return "qsa_" + super().get_state_type()
