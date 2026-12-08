from types import SimpleNamespace
import unittest

from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.utils.config_utils import (
    DEFAULT_HYBRID_CPU_CACHE_TOKEN_PAGE_SIZE,
    DEFAULT_LINEAR_ATT_PAGE_BLOCK_NUM_SENTINEL,
    auto_set_cpu_cache_token_page_size,
)


def _make_args(**overrides):
    defaults = dict(
        enable_cpu_cache=True,
        run_mode="prefill",
        page_size=256,
        linear_att_hash_page_size=256,
        linear_att_page_block_num=DEFAULT_LINEAR_ATT_PAGE_BLOCK_NUM_SENTINEL,
        cpu_cache_token_page_size=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestHybridCpuCachePageSentinel(unittest.TestCase):
    def test_sentinel_default_normalizes_to_8192_tokens(self):
        args = _make_args()
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)

        self.assertEqual(args.cpu_cache_token_page_size, DEFAULT_HYBRID_CPU_CACHE_TOKEN_PAGE_SIZE)
        self.assertEqual(args.linear_att_page_block_num, 32)
        self.assertEqual(args.cpu_cache_token_page_size, args.linear_att_hash_page_size * args.linear_att_page_block_num)
        self.assertEqual(args.cpu_cache_token_page_size % args.page_size, 0)

    def test_sentinel_respects_explicit_target_and_rounds_up_to_lcm(self):
        args = _make_args(cpu_cache_token_page_size=4096)
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)
        self.assertEqual(args.linear_att_page_block_num, 16)
        self.assertEqual(args.cpu_cache_token_page_size, 4096)

        args_unaligned = _make_args(cpu_cache_token_page_size=3000)
        auto_set_cpu_cache_token_page_size(args_unaligned, is_hybrid_model=True)
        self.assertEqual(args_unaligned.linear_att_page_block_num, 12)
        self.assertEqual(args_unaligned.cpu_cache_token_page_size, 3072)

    def test_sentinel_aligns_lcm_of_hash_page_and_kv_page_size(self):
        args = _make_args(linear_att_hash_page_size=192, page_size=256)
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)

        # lcm(192, 256) = 768; ceil(8192 / 768) = 11 -> 8448 tokens = 44 * 192 = 33 * 256
        self.assertEqual(args.linear_att_page_block_num, 44)
        self.assertEqual(args.cpu_cache_token_page_size, 8448)
        self.assertEqual(args.cpu_cache_token_page_size % args.page_size, 0)
        self.assertEqual(args.cpu_cache_token_page_size, args.linear_att_hash_page_size * args.linear_att_page_block_num)

    def test_explicit_non_sentinel_block_num_preserved(self):
        args = _make_args(linear_att_page_block_num=8)
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)

        self.assertEqual(args.linear_att_page_block_num, 8)
        self.assertEqual(args.cpu_cache_token_page_size, 2048)

    def test_cpu_cache_disabled_leaves_sentinel_untouched(self):
        args = _make_args(enable_cpu_cache=False, run_mode="decode")
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)

        self.assertEqual(args.linear_att_page_block_num, DEFAULT_LINEAR_ATT_PAGE_BLOCK_NUM_SENTINEL)
        self.assertIsNone(args.cpu_cache_token_page_size)

    def test_hybrid_decode_with_cpu_cache_uses_decode_default_page_size(self):
        args = _make_args(enable_cpu_cache=True, run_mode="decode", cpu_cache_token_page_size=None)
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)
        self.assertEqual(args.cpu_cache_token_page_size, 2048)
        self.assertEqual(args.linear_att_page_block_num, DEFAULT_LINEAR_ATT_PAGE_BLOCK_NUM_SENTINEL)

    def test_invalid_hash_page_or_block_num_raises(self):
        with self.assertRaisesRegex(ValueError, "linear_att_hash_page_size"):
            auto_set_cpu_cache_token_page_size(_make_args(linear_att_hash_page_size=0), is_hybrid_model=True)
        with self.assertRaisesRegex(ValueError, "linear_att_page_block_num"):
            auto_set_cpu_cache_token_page_size(_make_args(linear_att_page_block_num=0), is_hybrid_model=True)

    def test_non_hybrid_model_unchanged(self):
        args_default = _make_args(run_mode="normal", cpu_cache_token_page_size=None)
        auto_set_cpu_cache_token_page_size(args_default, is_hybrid_model=False)
        self.assertEqual(args_default.cpu_cache_token_page_size, 256)
        self.assertEqual(args_default.linear_att_page_block_num, DEFAULT_LINEAR_ATT_PAGE_BLOCK_NUM_SENTINEL)

        args_decode = _make_args(run_mode="decode", cpu_cache_token_page_size=None)
        auto_set_cpu_cache_token_page_size(args_decode, is_hybrid_model=False)
        self.assertEqual(args_decode.cpu_cache_token_page_size, 2048)

        args_explicit = _make_args(cpu_cache_token_page_size=1024)
        auto_set_cpu_cache_token_page_size(args_explicit, is_hybrid_model=False)
        self.assertEqual(args_explicit.cpu_cache_token_page_size, 1024)

    def test_start_args_default_sentinel_matches_and_normalizes(self):
        args = StartArgs(enable_cpu_cache=True, run_mode="prefill", page_size=256)
        self.assertEqual(args.linear_att_page_block_num, DEFAULT_LINEAR_ATT_PAGE_BLOCK_NUM_SENTINEL)
        auto_set_cpu_cache_token_page_size(args, is_hybrid_model=True)
        expected_blocks = DEFAULT_HYBRID_CPU_CACHE_TOKEN_PAGE_SIZE // args.linear_att_hash_page_size
        self.assertEqual(args.linear_att_page_block_num, expected_blocks)
        self.assertEqual(args.cpu_cache_token_page_size, DEFAULT_HYBRID_CPU_CACHE_TOKEN_PAGE_SIZE)
        self.assertEqual(args.cpu_cache_token_page_size, args.linear_att_hash_page_size * args.linear_att_page_block_num)
        self.assertEqual(args.cpu_cache_token_page_size % args.page_size, 0)


if __name__ == "__main__":
    unittest.main()
