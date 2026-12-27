"""The book's samples are only honest if sampling leaves training unchanged.

    pytest test_sample_stages.py -q
"""
from sample_stages import printable, train_with_samples
from tinygpt import TinyGPTConfig, train


def test_sampling_does_not_change_the_training_run():
    cfg = TinyGPTConfig(
        block_size=16, n_layers=1, n_heads=2, d_model=32,
        max_steps=120, eval_interval=119,
    )
    _, losses = train(cfg)
    _, final_loss, samples = train_with_samples(cfg)
    assert final_loss == losses[-1]
    assert list(samples) == [0, 100, 120]


def test_printable_escapes_control_and_non_ascii_bytes():
    assert printable([72, 105, 10, 27, 127, 195]) == "Hi\n\\x1b\\x7f\\xc3"
