#!/usr/bin/env python3

import unittest

import torch

from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4A16LinearMethod,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

GROUP_SIZE = 16

# Written out independently of the implementation: the E2M1 code points in
# magnitude order, so index == the 3-bit magnitude code.
_REFERENCE_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def reference_dequant(
    packed: torch.Tensor, block_scale: torch.Tensor, global_scale: float
) -> torch.Tensor:
    """Comparison oracle. Kept as a plain per-element loop on purpose: a
    vectorized rewrite would mirror the code under test."""
    rows, half = packed.shape
    hidden = half * 2
    out = torch.zeros(rows, hidden, dtype=torch.float32)
    for r in range(rows):
        for c in range(hidden):
            byte = int(packed[r, c // 2])
            code = (byte & 0x0F) if c % 2 == 0 else (byte >> 4)
            magnitude = _REFERENCE_E2M1[code & 0x7]
            value = -magnitude if code & 0x8 else magnitude
            scale = float(block_scale[r, c // GROUP_SIZE]) * global_scale
            out[r, c] = value * scale
    return out


def build_layer(method, vocab_size: int, hidden_size: int) -> torch.nn.Module:
    """Materialize through create_weights, then fill as a checkpoint would."""
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        input_size_per_partition=hidden_size,
        output_partition_sizes=[vocab_size],
        input_size=hidden_size,
        output_size=vocab_size,
        params_dtype=torch.bfloat16,
    )

    generator = torch.Generator().manual_seed(0)
    layer.weight.data.copy_(
        torch.randint(
            0,
            256,
            (vocab_size, hidden_size // 2),
            dtype=torch.uint8,
            generator=generator,
        )
    )
    # Keep the block scales in a range e4m3 represents exactly.
    layer.weight_scale.data.copy_(
        torch.randint(
            1,
            8,
            (vocab_size, hidden_size // GROUP_SIZE),
            dtype=torch.int32,
            generator=generator,
        ).to(torch.float8_e4m3fn)
    )
    layer.weight_scale_2.data.fill_(0.125)
    return layer


class TestNvFp4Embedding(CustomTestCase):
    def setUp(self):
        self.method = ModelOptNvFp4EmbeddingMethod(
            ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True, group_size=GROUP_SIZE
            )
        )

    def test_matches_reference_dequant(self):
        vocab_size, hidden_size = 24, 64
        layer = build_layer(self.method, vocab_size, hidden_size)
        self.assertEqual(tuple(layer.weight.shape), (vocab_size, hidden_size // 2))
        self.assertEqual(
            tuple(layer.weight_scale.shape), (vocab_size, hidden_size // GROUP_SIZE)
        )

        ids = torch.tensor([[0, 5, 5], [23, 11, 0]])
        got = self.method.embedding(layer, ids)
        expected = reference_dequant(
            layer.weight[ids.reshape(-1)],
            layer.weight_scale[ids.reshape(-1)].float(),
            float(layer.weight_scale_2),
        )

        self.assertEqual(tuple(got.shape), (2, 3, hidden_size))
        self.assertEqual(got.dtype, torch.bfloat16)
        torch.testing.assert_close(
            got.reshape(-1, hidden_size).float(),
            expected.to(torch.bfloat16).float(),
            rtol=0,
            atol=0,
        )


def _mixed_precision_config(
    embed_algo: str, *, exclude_modules=None
) -> ModelOptMixedPrecisionConfig:
    quantized_layers = {
        "model.layers.0.mlp.gate_proj": {
            "quant_algo": embed_algo,
            "group_size": GROUP_SIZE,
        },
        "lm_head": {"quant_algo": embed_algo, "group_size": GROUP_SIZE},
        "model.language_model.embed_tokens": {
            "quant_algo": embed_algo,
            "group_size": GROUP_SIZE,
        },
    }
    config = {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": quantized_layers,
    }
    if exclude_modules is not None:
        config["exclude_modules"] = exclude_modules
    return ModelOptMixedPrecisionConfig.from_config(config)


def _checkpoint_nvfp4_embedding(vocab_size: int, hidden_size: int):
    generator = torch.Generator().manual_seed(1)
    weight = torch.randint(
        0,
        256,
        (vocab_size, hidden_size // 2),
        dtype=torch.uint8,
        generator=generator,
    )
    weight_scale = torch.randint(
        1,
        8,
        (vocab_size, hidden_size // GROUP_SIZE),
        dtype=torch.int32,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    weight_scale_2 = torch.tensor(0.125, dtype=torch.float32)
    return weight, weight_scale, weight_scale_2


class TestMixedPrecisionNvfp4EmbeddingDispatch(CustomTestCase):
    """Mixed-precision NVFP4 embeddings stay packed so checkpoint tensors load."""

    vocab_size = 32
    hidden_size = 64

    def setUp(self):
        enter_scope(self, published_topology("test", device="cpu", tp_size=1))

    def _embed(self, config, prefix="model.embed_tokens"):
        return VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix=prefix,
            enable_tp=False,
        )

    def _load_packed_embedding(self, layer):
        weight, weight_scale, weight_scale_2 = _checkpoint_nvfp4_embedding(
            self.vocab_size, self.hidden_size
        )
        layer.weight.weight_loader(layer.weight, weight)
        layer.weight_scale.weight_loader(layer.weight_scale, weight_scale)
        layer.weight_scale_2.weight_loader(layer.weight_scale_2, weight_scale_2)
        torch.testing.assert_close(layer.weight[: self.vocab_size], weight)
        torch.testing.assert_close(layer.weight_scale[: self.vocab_size], weight_scale)
        torch.testing.assert_close(layer.weight_scale_2, weight_scale_2.reshape(1))
        return weight, weight_scale, weight_scale_2

    def test_nvfp4_and_w4a16_embeddings_load_packed_checkpoint_tensors(self):
        for algo in ("NVFP4", "W4A16_NVFP4"):
            with self.subTest(algo=algo):
                config = _mixed_precision_config(algo)
                layer = self._embed(config)
                method = config.get_quant_method(layer, prefix="model.embed_tokens")
                self.assertIsInstance(method, ModelOptNvFp4EmbeddingMethod)
                if algo == "W4A16_NVFP4":
                    self.assertIs(method.quant_config, config.nvfp4a16_config)
                else:
                    self.assertIs(method.quant_config, config.nvfp4_config)

                self.assertIsInstance(layer.quant_method, ModelOptNvFp4EmbeddingMethod)
                self.assertEqual(layer.weight.dtype, torch.uint8)
                self.assertEqual(
                    tuple(layer.weight.shape),
                    (layer.num_embeddings_per_partition, self.hidden_size // 2),
                )
                self.assertEqual(
                    tuple(layer.weight_scale.shape),
                    (
                        layer.num_embeddings_per_partition,
                        self.hidden_size // GROUP_SIZE,
                    ),
                )

                weight, weight_scale, weight_scale_2 = self._load_packed_embedding(
                    layer
                )
                ids = torch.tensor([0, 5, 31])
                got = layer.quant_method.embedding(layer, ids)
                expected = reference_dequant(
                    weight[ids], weight_scale[ids].float(), float(weight_scale_2)
                )
                torch.testing.assert_close(
                    got.float(),
                    expected.to(torch.bfloat16).float(),
                    rtol=0,
                    atol=0,
                )

    def test_excluded_and_unknown_embeddings_stay_unquantized(self):
        excluded = _mixed_precision_config(
            "W4A16_NVFP4", exclude_modules=["model.embed_tokens"]
        )
        excluded_layer = self._embed(excluded)
        self.assertIsNone(
            excluded.get_quant_method(excluded_layer, prefix="model.embed_tokens")
        )
        self.assertIsInstance(excluded_layer.quant_method, UnquantizedEmbeddingMethod)
        self.assertEqual(excluded_layer.weight.dtype, torch.bfloat16)
        self.assertEqual(
            tuple(excluded_layer.weight.shape),
            (excluded_layer.num_embeddings_per_partition, self.hidden_size),
        )
        full_weight = torch.arange(
            self.vocab_size * self.hidden_size, dtype=torch.bfloat16
        ).reshape(self.vocab_size, self.hidden_size)
        excluded_layer.weight_loader(excluded_layer.weight, full_weight)
        torch.testing.assert_close(
            excluded_layer.weight[: self.vocab_size], full_weight
        )

        unknown = _mixed_precision_config("W4A16_NVFP4")
        unknown_layer = self._embed(unknown, prefix="model.other_embed")
        self.assertIsNone(
            unknown.get_quant_method(unknown_layer, prefix="model.other_embed")
        )
        self.assertIsInstance(unknown_layer.quant_method, UnquantizedEmbeddingMethod)
        self.assertEqual(
            tuple(unknown_layer.weight.shape),
            (unknown_layer.num_embeddings_per_partition, self.hidden_size),
        )

    def test_untied_w4a16_lm_head_keeps_linear_quant_method(self):
        config = _mixed_precision_config("W4A16_NVFP4")
        lm_head = ParallelLMHead(
            self.vocab_size,
            self.hidden_size,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="lm_head",
            enable_tp=False,
        )
        self.assertIsInstance(lm_head.quant_method, ModelOptNvFp4A16LinearMethod)
        self.assertEqual(lm_head.weight.dtype, torch.uint8)
        self.assertEqual(
            tuple(lm_head.weight.shape),
            (lm_head.num_embeddings_per_partition, self.hidden_size // 2),
        )
        packed = torch.zeros(self.vocab_size, self.hidden_size // 2, dtype=torch.uint8)
        lm_head.weight.weight_loader(lm_head.weight, packed)
        torch.testing.assert_close(lm_head.weight[: self.vocab_size], packed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
