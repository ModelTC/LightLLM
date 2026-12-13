import asyncio
import json
from types import SimpleNamespace

import pytest

from lightllm.server import api_http


@pytest.mark.parametrize("dp, local_dp", [(1, 1), (8, 8), (16, 8), (2, 1)])
def test_token_load_reads_only_local_slots(monkeypatch, dp, local_dp):
    current = [i + 0.1 for i in range(local_dp)]
    logical = [i + 0.2 for i in range(local_dp)]
    dynamic = [i + 0.3 for i in range(local_dp)]
    load = SimpleNamespace(
        dp_size_in_node=local_dp,
        get_current_load=current.__getitem__,
        get_logical_max_load=logical.__getitem__,
        get_dynamic_max_load=dynamic.__getitem__,
    )
    monkeypatch.setattr(api_http.g_objs, "args", SimpleNamespace(dp=dp))
    monkeypatch.setattr(api_http.g_objs, "shared_token_load", load)

    response = asyncio.run(api_http.token_load(request=None))
    expected = {"current_load": current, "logical_max_load": logical, "dynamic_max_load": dynamic}
    if dp == 1:
        expected = {key: values[0] for key, values in expected.items()}
    assert json.loads(response.body) == expected
