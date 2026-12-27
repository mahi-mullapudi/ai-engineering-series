"""Tests for kv_cache_calc.py — Book 1, Chapter 11."""
from kv_cache_calc import (
    ModelConfig,
    kv_cache_bytes,
    compare_attention_schemes,
    attention_arithmetic_intensity,
)


def test_gqa_group1_equals_mqa():
    """GQA with group size 1 is MQA by definition."""
    cfg_mqa = ModelConfig("mqa", d_model=4096, n_heads=32, n_kv_heads=1, n_layers=32)
    cfg_gqa1 = ModelConfig("gqa1", d_model=4096, n_heads=32, n_kv_heads=1, n_layers=32)
    seq_len, batch = 2048, 4
    assert kv_cache_bytes(cfg_mqa, seq_len, batch) == kv_cache_bytes(cfg_gqa1, seq_len, batch)


def test_gqa_full_groups_equals_mha():
    """GQA with n_kv_heads == n_heads is MHA by definition."""
    cfg_mha = ModelConfig("mha", d_model=4096, n_heads=32, n_kv_heads=32, n_layers=32)
    cfg_gqa_full = ModelConfig("gqa_full", d_model=4096, n_heads=32, n_kv_heads=32, n_layers=32)
    seq_len, batch = 2048, 4
    assert kv_cache_bytes(cfg_mha, seq_len, batch) == kv_cache_bytes(cfg_gqa_full, seq_len, batch)


def test_gqa_between_mqa_and_mha():
    """GQA with intermediate groups is between MQA and MHA in size."""
    n_heads = 32
    seq_len, batch, n_layers = 1024, 1, 32
    mqa = kv_cache_bytes(ModelConfig("", 4096, n_heads, 1, n_layers), seq_len, batch)
    gqa = kv_cache_bytes(ModelConfig("", 4096, n_heads, 8, n_layers), seq_len, batch)
    mha = kv_cache_bytes(ModelConfig("", 4096, n_heads, n_heads, n_layers), seq_len, batch)
    assert mqa < gqa < mha


def test_cache_scales_linearly_with_seq_len():
    cfg = ModelConfig("test", d_model=512, n_heads=8, n_kv_heads=4, n_layers=6)
    s1 = kv_cache_bytes(cfg, 1024)
    s2 = kv_cache_bytes(cfg, 2048)
    assert s2 == 2 * s1


def test_arithmetic_intensity_increases_with_seq_len():
    """Longer sequences push attention toward compute-bound."""
    ai_short = attention_arithmetic_intensity(128, d_head=128)
    ai_long = attention_arithmetic_intensity(8192, d_head=128)
    assert ai_long > ai_short


def test_arithmetic_intensity_positive():
    ai = attention_arithmetic_intensity(512, d_head=64)
    assert ai > 0.0
