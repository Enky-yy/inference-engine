import pytest

from engine.config import ModelConfig

QWEN3_06B = {
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}

LLAMA_32_1B = {
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "tie_word_embeddings": True,
}


def test_qwen3_explicit_head_dim():
    cfg = ModelConfig.from_dict(QWEN3_06B)
    # hidden/heads would say 64; the checkpoint says 128. Trust the checkpoint.
    assert cfg.head_dim == 128
    assert cfg.q_proj_dim == 16 * 128 == 2048
    assert cfg.kv_proj_dim == 8 * 128 == 1024
    assert cfg.num_key_value_groups == 2
    assert cfg.has_qk_norm is True


def test_llama_falls_back_to_division():
    cfg = ModelConfig.from_dict(LLAMA_32_1B)
    assert cfg.head_dim == 2048 // 32 == 64
    assert cfg.q_proj_dim == 2048
    assert cfg.kv_proj_dim == 8 * 64 == 512
    assert cfg.has_qk_norm is False


def test_kv_bytes_per_token():
    cfg = ModelConfig.from_dict(QWEN3_06B)
    # 2 (K and V) * 28 layers * 8 kv heads * 128 head_dim * 2 bytes
    assert cfg.kv_bytes_per_token() == 2 * 28 * 8 * 128 * 2 == 114_688
    # fp32 doubles it
    assert cfg.kv_bytes_per_token("float32") == 229_376


def test_param_count_is_about_six_hundred_million():
    cfg = ModelConfig.from_dict(QWEN3_06B)
    assert 0.55e9 < cfg.param_count() < 0.65e9


def test_tied_embeddings_saves_one_vocab_matrix():
    tied = ModelConfig.from_dict({**QWEN3_06B, "tie_word_embeddings": True})
    untied = ModelConfig.from_dict({**QWEN3_06B, "tie_word_embeddings": False})
    assert untied.param_count() - tied.param_count() == QWEN3_06B["vocab_size"] * 1024


def test_dtype_alias():
    assert ModelConfig.from_dict({**QWEN3_06B, "torch_dtype": "float16"}).dtype == "float16"
