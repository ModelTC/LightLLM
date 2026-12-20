"""Reuse the existing immutable-in-flight Master prompt for negotiated pure text only."""
from array import array
from contextlib import contextmanager
from copy import copy
import os
import zlib

# Per HTTP worker. No separate map or copy of token arrays is retained.
_LIMIT = 64 << 20
_inflight = 0
_TAG = "text-ids-v1"


def _stamp(ids):
    return _TAG, len(ids), zlib.crc32(ids)


@contextmanager
def negotiate(node, ids, media):
    global _inflight
    if (
        os.getenv("LIGHTLLM_PD_TEXT_ACK") != "1"
        or not isinstance(ids, array)
        or ids.typecode != "q"
        or not (getattr(node, "start_args", None) or {}).get("text_ids_ack_v1")
        or media is None
        or media.images
        or media.audios
        or _inflight + len(ids) * ids.itemsize > _LIMIT
    ):
        yield media, None
        return
    size = len(ids) * ids.itemsize
    envelope = copy(media)
    envelope.text_ids_stamp = _stamp(ids)
    _inflight += size
    try:
        yield envelope, envelope.text_ids_stamp
    finally:
        _inflight -= size


def reply(prompt, ids, media):
    stamp = getattr(media, "text_ids_stamp", None)
    if (
        stamp is not None
        and ids is prompt
        and isinstance(ids, array)
        and ids.typecode == "q"
        and not media.images
        and not media.audios
        and stamp == _stamp(ids)
    ):
        return stamp
    return array("q", ids)


def resolve(reply_ids, ids, expected):
    if not isinstance(reply_ids, tuple):
        return reply_ids
    if expected is None or reply_ids != expected or expected != _stamp(ids):
        raise ValueError("unexpected PD text acknowledgement")
    return ids
