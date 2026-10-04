"""Cholesky status batching must retain the original numeric fallback."""

import pytest
import torch

import src.psilora.utils as utils


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_iters", [0, 1, 2])
@pytest.mark.parametrize("start_turn", ["in", "out"])
def test_low_rank_sum_matches_checked_reference(dtype, num_iters, start_turn):
    torch.manual_seed(1234)
    factors = [
        (torch.randn(3, 7).to(dtype), torch.randn(5, 3).to(dtype)),
        (torch.randn(11, 7).to(dtype), torch.randn(5, 11).to(dtype)),
    ]
    if torch.cuda.is_available():
        factors = [(left.cuda(), right.cuda()) for left, right in factors]
    kwargs = dict(num_iters=num_iters, prox_reg=0.01, start_turn=start_turn)
    actual = utils.low_rank_sum(factors, [0.99, 0.01], **kwargs)
    expected = utils._low_rank_sum_impl(factors, [0.99, 0.01], **kwargs)
    for current, previous in zip(actual, expected):
        assert torch.equal(current.contiguous().view(torch.uint8), previous.contiguous().view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_iters", [0, 1, 2, 4])
def test_recompression_reads_status_once_not_per_turn(num_iters):
    torch.manual_seed(1234)
    factors = [(torch.randn(8, 64, device="cuda"), torch.randn(32, 8, device="cuda")),
               (torch.randn(128, 64, device="cuda"), torch.randn(32, 128, device="cuda"))]
    utils.low_rank_sum(factors, [0.99, 0.01], num_iters=num_iters, prox_reg=0.01)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profiler:
        utils.low_rank_sum(factors, [0.99, 0.01], num_iters=num_iters, prox_reg=0.01)
    scalar_reads = [event for event in profiler.events() if event.name == "aten::_local_scalar_dense"]
    assert len(scalar_reads) == 1
    for event in profiler.events():
        parent = event.cpu_parent
        while parent is not None and parent.name != "aten::linalg_cholesky_ex":
            parent = parent.cpu_parent
        if parent is not None:
            assert "Synchronize" not in event.name


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("num_iters", [0, 1, 2])
def test_recompression_roundoff_replays_checked_lu_fallback(device, num_iters):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(1)
    weight_out = torch.randn(5, 3) * 1000.0
    weight_out[:, -1] = weight_out[:, 0] + weight_out[:, 1] + torch.randn(5) * 1000.0 * 1e-4
    torch.manual_seed(123)
    factors = [(torch.randn(3, 7), weight_out), (torch.randn(11, 7), torch.randn(5, 11))]
    factors = [(left.to(device), right.to(device)) for left, right in factors]
    actual = utils.low_rank_sum(factors, [0.99, 0.01], num_iters=num_iters, prox_reg=0.01)
    expected = utils._low_rank_sum_impl(factors, [0.99, 0.01], num_iters=num_iters, prox_reg=0.01)
    for current, previous in zip(actual, expected):
        assert torch.isfinite(current).all()
        torch.testing.assert_close(current, previous, rtol=0.0, atol=0.0)


def test_general_checked_solve_keeps_indefinite_fallback():
    matrix = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    rhs = torch.tensor([[3.0], [4.0]])
    torch.testing.assert_close(utils._solve(matrix, rhs), torch.linalg.solve(matrix, rhs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_singular_fallback_still_raises():
    with pytest.raises(torch._C._LinAlgError):
        utils._solve(torch.zeros(2, 2, device="cuda"), torch.ones(2, 1, device="cuda"), eps=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_status_replays_complete_recompression(monkeypatch):
    torch.manual_seed(1234)
    factors = [(torch.randn(3, 7).cuda(), torch.randn(5, 3).cuda()),
               (torch.randn(11, 7).cuda(), torch.randn(5, 11).cuda())]
    original_impl = utils._low_rank_sum_impl
    original_cholesky = torch.linalg.cholesky_ex
    calls = []

    def tracked_impl(*args, **kwargs):
        calls.append("_solver" in kwargs)
        return original_impl(*args, **kwargs)

    def failed_first_status(*args, **kwargs):
        chol, info = original_cholesky(*args, **kwargs)
        if calls == [True]:
            info = torch.ones_like(info)
        return chol, info

    monkeypatch.setattr(utils, "_low_rank_sum_impl", tracked_impl)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", failed_first_status)
    actual = utils.low_rank_sum(factors, [0.99, 0.01], num_iters=2, prox_reg=0.01)
    assert calls == [True, False]
    expected = original_impl(factors, [0.99, 0.01], num_iters=2, prox_reg=0.01)
    for current, previous in zip(actual, expected):
        torch.testing.assert_close(current, previous, rtol=0.0, atol=0.0)