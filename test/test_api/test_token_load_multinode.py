import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server import api_http


class _DummyTokenLoad:
    def __init__(self, dp_size_in_node: int):
        self._current = [0.1 * (i + 1) for i in range(dp_size_in_node)]
        self._logical = [0.2 * (i + 1) for i in range(dp_size_in_node)]
        self._dynamic = [0.3 * (i + 1) for i in range(dp_size_in_node)]

    def get_current_load(self, index: int) -> float:
        return self._current[index]

    def get_logical_max_load(self, index: int) -> float:
        return self._logical[index]

    def get_dynamic_max_load(self, index: int) -> float:
        return self._dynamic[index]


class TestTokenLoadMultinode(unittest.TestCase):
    def test_token_load_uses_dp_size_in_node(self):
        cases = [
            (1, 1, 1, True),
            (8, 1, 8, False),
            (16, 2, 8, False),
            (1, 2, 1, True),
        ]
        for dp, nnodes, expected_len, expect_scalar in cases:
            with self.subTest(dp=dp, nnodes=nnodes):
                dp_size_in_node = max(1, dp // nnodes)
                with patch.object(api_http.g_objs, "args", SimpleNamespace(dp=dp, nnodes=nnodes)), patch.object(
                    api_http.g_objs, "shared_token_load", _DummyTokenLoad(dp_size_in_node)
                ):
                    resp = asyncio.run(api_http.token_load(request=None))
                self.assertEqual(resp.status_code, 200)
                payload = json.loads(resp.body.decode("utf-8"))
                for key in ("current_load", "logical_max_load", "dynamic_max_load"):
                    if expect_scalar:
                        self.assertIsInstance(payload[key], float)
                    else:
                        self.assertIsInstance(payload[key], list)
                        self.assertEqual(len(payload[key]), expected_len)


if __name__ == "__main__":
    unittest.main()
