from pathlib import Path

import pytest
import torch

from engine.config import ModelConfig
from engine.loader import load_weights

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(),
    reason="run scripts/download_model.py first",
)


@pytest.fixture(scope="module")
def weights():
    return load_weights(MODEL_DIR, device="cpu", dtype="bfloat16")


def test_config_parses(weights):
    cfg = weights.config
    assert cfg.num_hidden_layers == 28
    assert cfg.head_dim == 128
    assert cfg.has_qk_norm


def test_layer_count_and_shapes(weights):
    assert len(weights.layers) == 28
    layer = weights.layers[0]
    assert tuple(layer.wq.shape) == (2048, 1024)
    assert tuple(layer.wk.shape) == (1024, 1024)
    assert tuple(layer.wo.shape) == (1024, 2048)
    assert tuple(layer.w_gate.shape) == (3072, 1024)
    assert tuple(layer.q_norm.shape) == (128,)


def test_bytes_match_analytic_count(weights):
    """If these disagree, our understanding of the architecture is wrong."""
    cfg = weights.config
    analytic = cfg.param_count() * weights.embed.element_size()
    assert weights.nbytes == analytic


def test_embeddings_are_tied(weights):
    assert weights.tied_embeddings
    assert weights.lm_head.data_ptr() == weights.embed.data_ptr()


def test_weights_are_bf16(weights):
    assert weights.dtype is torch.bfloat16
    assert weights.embed.dtype is torch.bfloat16


def test_no_unknown_keys(weights):
    # the only keys we expect to skip are positional-embedding caches
    assert all("rotary" in k for k in weights.skipped)


def test_move_to_device_is_identity_on_cpu(weights):
    before = weights.nbytes
    weights.to("cpu")
    assert weights.nbytes == before
    assert weights.device.type == "cpu"
