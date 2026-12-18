from pathlib import Path
import runpy


def test_cpu_cache_log_selection_uses_only_the_matching_completion():
    script = Path(__file__).resolve().parents[1] / "test/acc/test_glm53_fp8kv.py"
    completed_cache_lines = runpy.run_path(str(script))["_completed_cache_lines"]
    finished = "X-Request-Id:abc cpu_prompt_cache_len:256"
    lines = ["X-Request-Id:abc accepted", finished, "X-Request-Id:abcd cpu_prompt_cache_len:512"]
    assert completed_cache_lines(lines, "abc") == [finished]
    assert completed_cache_lines(lines, "missing") == []
