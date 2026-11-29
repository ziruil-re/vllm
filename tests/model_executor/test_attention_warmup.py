# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed import parallel_state
from vllm.model_executor.warmup import attention_warmup, kernel_warmup
from vllm.model_executor.warmup.attention_warmup import mixed_batch_attention_warmup
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import AttentionGroup


def _worker(*, max_num_batched_tokens: int, max_model_len: int = 4096):
    calls = []
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(_dummy_run=lambda **kw: calls.append(kw)),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        execute_model=object(),
        sample_tokens=object(),
    )
    return worker, calls


@pytest.mark.parametrize(("max_num_batched_tokens", "expected"), [(8192, 16), (6, 6)])
@pytest.mark.parametrize("ran", [True, False])
def test_runs_mixed_prefill_decode_step(
    monkeypatch, max_num_batched_tokens, expected, ran
):
    worker, dummy_calls = _worker(max_num_batched_tokens=max_num_batched_tokens)
    mixed_calls = []

    def fake_mixed_warmup(runner, execute_model, sample_tokens, num_tokens):
        mixed_calls.append((runner, execute_model, sample_tokens, num_tokens))
        return ran

    monkeypatch.setattr(
        attention_warmup, "run_mixed_prefill_decode_warmup", fake_mixed_warmup
    )
    mixed_batch_attention_warmup(worker)

    assert mixed_calls == [
        (worker.model_runner, worker.execute_model, worker.sample_tokens, expected)
    ]
    # No dummy-run fallback when the mixed step is skipped.
    assert dummy_calls == []


class _PPGroup:
    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size, timeout=5)
        self._lock = threading.Lock()
        self._tensors: list[torch.Tensor] = []

    def cpu_all_reduce_(self, tensor: torch.Tensor) -> torch.Tensor:
        with self._lock:
            self._tensors.append(tensor)

        if self._barrier.wait() == 0:
            reduced = torch.stack(self._tensors).sum(dim=0)
            for other in self._tensors:
                other.copy_(reduced)
        self._barrier.wait()
        return tensor


@dataclass(slots=True)
class _ModelRunner:
    attn_groups: list[list[AttentionGroup]]
    is_pooling_model: bool = False


@dataclass(slots=True)
class _Backend:
    name: str

    def get_name(self) -> str:
        return self.name


@dataclass(slots=True)
class _Worker:
    model_runner: _ModelRunner


def _workers(backend_names_by_rank: tuple[tuple[str, ...], ...]) -> tuple[_Worker, ...]:
    workers = []
    for backend_names in backend_names_by_rank:
        attention_groups = []
        for backend_name in backend_names:
            attention_groups.append(
                AttentionGroup(
                    backend=_Backend(backend_name),
                    layer_names=["layer"],
                    kv_cache_spec=AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=128,
                        dtype=torch.float16,
                    ),
                    kv_cache_group_id=0,
                )
            )
        workers.append(_Worker(_ModelRunner([attention_groups])))
    return tuple(workers)


@pytest.mark.parametrize(
    ("backend_names_by_rank", "expected_warmup"),
    [
        ((("FLASHINFER",),), True),
        ((("FLASHINFER",), ("FLASHINFER",)), True),
        ((("FLASHINFER", "OTHER_ATTENTION"),), True),
        ((("FLASHINFER", "OTHER_ATTENTION"), ("OTHER_ATTENTION",)), True),
        ((("OTHER_ATTENTION",), ("OTHER_ATTENTION",)), False),
    ],
)
@pytest.mark.cpu_test
def test_flashinfer_attention_warmup_gate(
    monkeypatch, backend_names_by_rank, expected_warmup
):
    workers = _workers(backend_names_by_rank)
    pp_group = _PPGroup(len(workers))
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: pp_group)
    # TP=1: the TP vote is skipped and the gate keeps its PP-only semantics.
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: _PPGroup(1))
    warmup_workers = []
    monkeypatch.setattr(
        kernel_warmup,
        "mixed_batch_attention_warmup",
        lambda worker: warmup_workers.append(worker),
    )

    with ThreadPoolExecutor(max_workers=pp_group.world_size) as executor:
        futures = [
            executor.submit(kernel_warmup._warmup_flashinfer_attention, worker)
            for worker in workers
        ]
        for future in futures:
            future.result()

    expected_warmup_calls = pp_group.world_size if expected_warmup else 0
    assert len(warmup_workers) == expected_warmup_calls


@pytest.mark.parametrize(
    ("tp_backend_names", "expected_warmup"),
    [
        ((("FLASHINFER",), ("FLASHINFER",)), True),
        ((("FLASHINFER",), ("OTHER_ATTENTION",)), False),
        ((("OTHER_ATTENTION",), ("OTHER_ATTENTION",)), False),
    ],
)
@pytest.mark.cpu_test
def test_flashinfer_attention_warmup_tp_consensus(
    monkeypatch, tp_backend_names, expected_warmup
):
    """TP=2, PP=1: a TP peer that is not on FlashInfer vetoes the warmup."""
    workers = _workers(tp_backend_names)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: _PPGroup(1))
    tp_group = _PPGroup(len(workers))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    warmup_workers = []
    monkeypatch.setattr(
        kernel_warmup,
        "mixed_batch_attention_warmup",
        lambda worker: warmup_workers.append(worker),
    )

    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        futures = [
            executor.submit(kernel_warmup._warmup_flashinfer_attention, worker)
            for worker in workers
        ]
        for future in futures:
            future.result()

    expected_warmup_calls = len(workers) if expected_warmup else 0
    assert len(warmup_workers) == expected_warmup_calls


@pytest.mark.parametrize(
    # (per PP stage: per TP rank backend names), expected warmup on all ranks
    ("stage_tp_backends", "expected_warmup"),
    [
        # Every rank is eligible.
        ((("FLASHINFER", "FLASHINFER"), ("FLASHINFER", "FLASHINFER")), True),
        # Both stages have a TP mismatch.
        ((("FLASHINFER", "OTHER"), ("FLASHINFER", "OTHER")), False),
        # A stage without FlashInfer is allowed when its TP peers agree.
        ((("FLASHINFER", "FLASHINFER"), ("OTHER", "OTHER")), True),
        ((("OTHER", "OTHER"), ("OTHER", "OTHER")), False),
        # An eligible stage must not hide a TP mismatch on another stage.
        ((("FLASHINFER", "OTHER"), ("FLASHINFER", "FLASHINFER")), False),
        ((("FLASHINFER", "FLASHINFER"), ("OTHER", "FLASHINFER")), False),
        # Eligibility on different stages must not hide either TP mismatch.
        ((("FLASHINFER", "OTHER"), ("OTHER", "FLASHINFER")), False),
        (
            (
                ("FLASHINFER", "FLASHINFER"),
                ("OTHER", "OTHER"),
                ("FLASHINFER", "FLASHINFER"),
            ),
            True,
        ),
        (
            (
                ("FLASHINFER", "FLASHINFER"),
                ("OTHER", "OTHER"),
                ("FLASHINFER", "OTHER"),
            ),
            False,
        ),
    ],
)
@pytest.mark.cpu_test
def test_flashinfer_attention_warmup_pp_tp_consensus(
    monkeypatch, stage_tp_backends, expected_warmup
):
    """Any TP eligibility mismatch vetoes warmup across all PP stages."""
    tp_size = len(stage_tp_backends[0])
    pp_size = len(stage_tp_backends)
    # grid[pp_idx][tp_idx] is the worker at PP stage pp_idx, TP rank tp_idx,
    # with attention groups named by stage_tp_backends[pp_idx][tp_idx].
    grid: list[list[_Worker]] = []
    for stage_backends in stage_tp_backends:
        row = []
        for tp_idx in range(tp_size):
            row.append(_workers(((stage_backends[tp_idx],),))[0])
        grid.append(row)

    pp_groups = [_PPGroup(pp_size) for _ in range(tp_size)]
    tp_groups = [_PPGroup(tp_size) for _ in range(pp_size)]
    rank = threading.local()

    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: pp_groups[rank.tp])
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_groups[rank.pp])
    warmup_workers = []
    monkeypatch.setattr(
        kernel_warmup,
        "mixed_batch_attention_warmup",
        lambda worker: warmup_workers.append(worker),
    )

    def run(worker, tp_idx, pp_idx):
        rank.tp, rank.pp = tp_idx, pp_idx
        kernel_warmup._warmup_flashinfer_attention(worker)

    with ThreadPoolExecutor(max_workers=tp_size * pp_size) as executor:
        futures = [
            executor.submit(run, grid[pp_idx][tp_idx], tp_idx, pp_idx)
            for pp_idx in range(pp_size)
            for tp_idx in range(tp_size)
        ]
        for future in futures:
            future.result()

    expected_warmup_calls = tp_size * pp_size if expected_warmup else 0
    assert len(warmup_workers) == expected_warmup_calls
