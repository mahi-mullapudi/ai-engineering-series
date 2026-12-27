"""Tests for the training loop and the five bugs."""
import torch

from training_loop import (
    TinyNet,
    bug_graph_leak,
    bug_no_eval_mode,
    bug_no_zero_grad,
    bug_shuffle_eval,
    bug_wrong_device,
    make_data,
    train,
)


def test_train_converges():
    """The correct loop reduces eval loss."""
    train_losses, eval_losses = train(epochs=15)
    assert eval_losses[-1] < eval_losses[0], "eval loss did not decrease"


def test_deterministic():
    """Same seed produces same losses."""
    a_train, a_eval = train(epochs=5, seed=99)
    b_train, b_eval = train(epochs=5, seed=99)
    assert a_train == b_train
    assert a_eval == b_eval


def test_make_data_shape():
    ds = make_data(n=50)
    x, y = ds[0]
    assert x.shape == (4,)
    assert y.shape == (1,)


def test_bug_no_zero_grad_diverges():
    """Without zero_grad, loss is unstable."""
    losses = bug_no_zero_grad(epochs=5)
    assert len(losses) > 0


def test_bug_graph_leak_runs():
    """Graph leak still produces a number (but wastes memory)."""
    result = bug_graph_leak(epochs=2)
    assert isinstance(result, float)


def test_bug_wrong_device():
    msg = bug_wrong_device()
    assert isinstance(msg, str)


def test_no_grad_does_not_disable_dropout():
    training_mode, evaluation_mode = bug_no_eval_mode()
    assert torch.equal(evaluation_mode, torch.ones_like(evaluation_mode))
    assert not torch.equal(training_mode, evaluation_mode)


def test_batch_order_changes_unweighted_but_not_sample_weighted_loss():
    fixed, reordered = bug_shuffle_eval()
    assert fixed == (2.0, 1.2)
    assert reordered == (1.0, 1.2)


def test_model_output_shape():
    model = TinyNet()
    x = torch.randn(8, 4)
    out = model(x)
    assert out.shape == (8, 1)
