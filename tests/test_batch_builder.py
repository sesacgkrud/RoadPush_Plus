"""Batch Builder 테스트 (GPU 불필요). 큐에 가짜 프레임을 미리 넣어 두고 묶이는 모양을 봐요."""

import queue
import threading
import time

import numpy as np
import pytest

from rp_plus.pipeline.batched import BatchBuilder, QueuedFrame, _ReaderDone


def frame(stream_id, idx):
    return QueuedFrame(stream_id, idx, idx / 10, np.zeros((2, 2, 3), np.uint8), decode_ms=1.0, t_read=0.0)


def filled(items):
    q = queue.Queue()
    for item in items:
        q.put(item)
    return q


def test_batch_is_cut_at_batch_size():
    q = filled([frame("S01", i) for i in range(5)] + [_ReaderDone("S01")])
    builder = BatchBuilder(q, batch_size=4, max_wait_ms=20, n_readers=1)
    assert [f.frame_idx for f in builder.next_batch()] == [0, 1, 2, 3]
    assert [f.frame_idx for f in builder.next_batch()] == [4]
    assert builder.next_batch() is None


def test_order_within_a_stream_is_kept():
    items = [frame("S01", 0), frame("S02", 0), frame("S01", 1), frame("S02", 1), _ReaderDone("S01"), _ReaderDone("S02")]
    builder = BatchBuilder(filled(items), batch_size=4, max_wait_ms=20, n_readers=2)
    batch = builder.next_batch()
    assert [(f.stream_id, f.frame_idx) for f in batch] == [("S01", 0), ("S02", 0), ("S01", 1), ("S02", 1)]
    assert builder.next_batch() is None


def test_partial_batch_goes_out_after_max_wait():
    # 프레임이 2장뿐이고 Reader는 아직 안 끝남: batch 4를 채우려고 마냥 기다리지 않아요.
    q = filled([frame("S01", 0), frame("S02", 0)])
    builder = BatchBuilder(q, batch_size=4, max_wait_ms=30, n_readers=2)
    t0 = time.perf_counter()
    batch = builder.next_batch()
    waited = time.perf_counter() - t0
    assert len(batch) == 2
    assert 0.02 < waited < 0.3


def test_waits_for_first_frame_from_a_slow_reader():
    q = queue.Queue()
    builder = BatchBuilder(q, batch_size=2, max_wait_ms=10, n_readers=1)

    def slow_reader():
        time.sleep(0.2)
        q.put(frame("S01", 0))
        q.put(_ReaderDone("S01"))

    threading.Thread(target=slow_reader, daemon=True).start()
    assert [f.frame_idx for f in builder.next_batch()] == [0]
    assert builder.next_batch() is None


def test_streams_that_end_early_do_not_block_the_rest():
    items = [frame("S01", 0), _ReaderDone("S01"), frame("S02", 0), frame("S02", 1), _ReaderDone("S02")]
    builder = BatchBuilder(filled(items), batch_size=2, max_wait_ms=20, n_readers=2)
    assert [(f.stream_id, f.frame_idx) for f in builder.next_batch()] == [("S01", 0), ("S02", 0)]
    assert [(f.stream_id, f.frame_idx) for f in builder.next_batch()] == [("S02", 1)]
    assert builder.next_batch() is None


def test_reader_error_is_raised_in_main_thread():
    q = filled([_ReaderDone("S01", error=OSError("영상을 열 수 없어요"))])
    builder = BatchBuilder(q, batch_size=2, max_wait_ms=20, n_readers=1)
    with pytest.raises(RuntimeError, match="S01"):
        builder.next_batch()
