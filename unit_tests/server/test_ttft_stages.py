from array import array
import pickle
from types import SimpleNamespace
import time

import pytest
from lightllm.server import pd_text_ack as ack
from lightllm.server import ttft_probe as probe


def test_ack(monkeypatch):
    ids = array("q", [0, 128000, 512])
    media = SimpleNamespace(images=[], audios=[])
    node = SimpleNamespace(start_args={"text_ids_ack_v1": True})
    monkeypatch.setenv("LIGHTLLM_PD_TEXT_ACK", "1")
    with ack.negotiate(node, ids, media) as (wire, stamp):
        prompt, sent = pickle.loads(pickle.dumps((ids, wire)))
        assert not hasattr(media, "text_ids_stamp")
        reply = ack.reply(prompt, prompt, sent)
        assert stamp == reply and ack.resolve(reply, ids, stamp) is ids
        with pytest.raises(ValueError):
            ack.resolve(reply, ids, None)
        for changed in (prompt[:-1], array("q", [3, 4, 5])):
            assert ack.resolve(ack.reply(prompt, changed, sent), ids, stamp) == changed
        prompt[-1] += 2
        assert ack.reply(prompt, prompt, sent) == prompt
    assert not ack._inflight


def test_fallback_and_release(monkeypatch):
    ids = array("q", [1, 2])
    node = SimpleNamespace(start_args={})
    media = SimpleNamespace(images=[], audios=[])
    monkeypatch.setenv("LIGHTLLM_PD_TEXT_ACK", "1")
    with ack.negotiate(node, ids, media) as (_, stamp):
        assert stamp is None
    node.start_args["text_ids_ack_v1"] = True
    monkeypatch.setattr(ack, "_LIMIT", 16)
    with pytest.raises(RuntimeError):
        with ack.negotiate(node, ids, media) as (_, stamp):
            assert stamp
            with ack.negotiate(node, ids, media) as (_, other):
                assert other is None
            raise RuntimeError()
    assert not ack._inflight
    media.images.append(1)
    with ack.negotiate(node, ids, media) as (_, stamp):
        assert stamp is None


def test_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ROOT", str(tmp_path))
    monkeypatch.setattr(probe, "_sink", None)
    req = SimpleNamespace(scope={})
    probe.remember(req, "start")
    probe.attach(req, 24)
    probe.mark(32, "excluded")
    probe.mark(24, "end", 42)
    for _ in range(50):
        time.sleep(0.05)
        lines = [line for file in tmp_path.glob("events-*.tsv") for line in file.read_text().splitlines()]
        if len(lines) == 2:
            break
    assert [line.split()[1] for line in lines] == ["start", "end"]
