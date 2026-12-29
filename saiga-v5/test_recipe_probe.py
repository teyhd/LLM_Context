"""Synthetic, in-memory checks. No model files, datasets or optimizer."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import recipe_probe as probe


HAS_ML = all(find_spec(p) for p in ("torch", "peft", "transformers", "safetensors"))

# Deliberately non-square Q/O, with GQA. Do not derive the oracle from the probe.
CFG = dict(model_type="llama", hidden_size=24, intermediate_size=48, num_hidden_layers=2,
           num_attention_heads=4, num_key_value_heads=2, head_dim=8)
DIMS = {
    "self_attn.q_proj": (24, 32), "self_attn.k_proj": (24, 16),
    "self_attn.v_proj": (24, 16), "self_attn.o_proj": (32, 24),
    "mlp.gate_proj": (24, 48), "mlp.up_proj": (24, 48), "mlp.down_proj": (48, 24),
}


class Arithmetic(unittest.TestCase):
    def test_projection_counts_and_memory(self):
        result = probe.report(CFG, 10, 1)
        self.assertEqual(result["linear_in_out"], DIMS)
        ranks = result["ranks"]
        self.assertEqual({r: row["parameters"] for r, row in ranks.items()},
                         {"16": 13056, "32": 26112, "64": 52224})
        self.assertEqual(ranks["32"]["by_projection"], {
            "self_attn.q_proj": 3584, "self_attn.k_proj": 2560, "self_attn.v_proj": 2560,
            "self_attn.o_proj": 3584, "mlp.gate_proj": 4608, "mlp.up_proj": 4608, "mlp.down_proj": 4608,
        })
        memory = ranks["32"]["estimated_bytes"]
        self.assertEqual(memory["fp32_lora_adamw_fp32"], {
            "lora": 104448, "gradients": 104448, "two_moments": 208896, "total": 417792,
        })
        self.assertEqual(memory["bf16_lora_adamw_fp32"]["total"], 313344)
        self.assertEqual(memory["fp32_lora_adamw_8bit_ideal"]["total"], 261120)

    def test_large_synthetic_gqa_without_allocating_weights(self):
        cfg = dict(model_type="llama", hidden_size=4096, intermediate_size=14336,
                   num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8)
        row = probe.report(cfg, 1, 1)["ranks"]["32"]
        self.assertEqual(row["parameters"], 83886080)
        self.assertEqual(row["total_mib"]["fp32_lora_adamw_fp32"], 1280)

    def test_head_fallback_mha_and_mqa(self):
        cfg = CFG.copy()
        del cfg["head_dim"], cfg["num_key_value_heads"]
        for kv, width in ((4, 24), (2, 12), (1, 6), (None, 24)):
            dims = probe.dimensions(dict(cfg, num_key_value_heads=kv))[1]
            self.assertEqual(dims["self_attn.k_proj"], (24, width))
            self.assertEqual(dims["self_attn.v_proj"], (24, width))
        self.assertEqual(probe.dimensions(cfg)[1]["self_attn.k_proj"], (24, 24))

    def test_reject_invalid_inputs(self):
        for change in (
            {"model_type": "other"}, {"hidden_size": True}, {"intermediate_size": 0},
            {"num_hidden_layers": 1.5}, {"num_attention_heads": 0}, {"num_key_value_heads": 3},
            {"num_key_value_heads": 0}, {"head_dim": -1}, {"head_dim": 7},
            {"hidden_size": 25, "head_dim": None},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.report(dict(CFG, **change), 1, 1)
        for n, epochs in ((0, 1), (-1, 2), (10, 0), (1, 1.5)):
            with self.assertRaises(ValueError):
                probe.report(CFG, n, epochs)

    def test_grid_is_one_factor_at_a_time(self):
        rows = probe.grid()
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0], dict(axis="baseline", r=32, alpha=64, scale=2,
                                      accumulation=16, lr_hypothesis=5e-5))
        for row in rows[1:]:
            changes = {key for key in row if key != "axis" and row[key] != rows[0][key]}
            self.assertEqual(changes, {
                "rank_fixed_scale": {"r", "alpha"}, "alpha": {"alpha", "scale"},
                "accumulation": {"accumulation"}, "lr": {"lr_hypothesis"},
            }[row["axis"]])
            self.assertEqual(row["scale"], row["alpha"] / row["r"])
        self.assertEqual({v["r"] for v in rows}, {16, 32, 64})
        self.assertEqual({v["scale"] for v in rows}, {1, 2, 4})
        self.assertEqual({v["accumulation"] for v in rows}, {8, 16, 32})

    def test_fixed_budget_flushes_each_epoch(self):
        for n in (1, 7, 8, 16, 17, 31, 32, 33, 1001):
            report = probe.report(CFG, n, 3)
            self.assertEqual(report["budget"]["microsteps"], 3 * n)
            for acc in (8, 16, 32):
                row = report["schedules_by_accumulation"][str(acc)]
                batches = [min(acc, n - start) for start in range(0, n, acc)]
                self.assertEqual(row["updates_per_epoch"], len(batches))
                self.assertEqual(row["last_update_examples_per_epoch"], batches[-1])
                self.assertEqual(row["total_updates"], 3 * len(batches))
                self.assertEqual(row["warmup_updates_if_5pct_floor"], int(0.05 * len(batches) * 3))


def adapter(r=32):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for layer in range(2):
        for proj, (i, o) in DIMS.items():
            for side, shape in (("B", [o, r]), ("A", [r, i])):
                key = f"base_model.model.model.layers.{layer}.{proj}.lora_{side}.weight"
                end = offset + shape[0] * shape[1] * 2
                header[key] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
                offset = end
    return header, offset


def encoded(header, payload):
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    return io.BytesIO(len(data).to_bytes(8, "little") + data + bytes(payload))


class Header(unittest.TestCase):
    def test_header_only(self):
        for r in (16, 32, 64):
            header, size = adapter(r)
            stream = encoded(header, size)
            with patch.object(stream, "read", wraps=stream.read) as read:
                result = probe.check_header(stream, 2, DIMS)
                self.assertEqual(read.call_count, 2)
                self.assertEqual(stream.tell(), len(stream.getvalue()) - size)
            self.assertEqual(result["r"], r)
            self.assertEqual(result["matches_baseline_rank"], r == 32)
            self.assertEqual(result["tensors"], 28)
            self.assertEqual(result["parameters_by_dtype"], {"BF16": 816 * r})
            self.assertEqual(result["tensor_bytes"], 1632 * r)

    def test_missing_extra_or_substituted(self):
        for kind in ("missing", "extra", "wrong_layer", "wrong_module", "duplicate_side"):
            header, size = adapter()
            name, tensor = header.popitem()
            if kind == "extra":
                header[name] = tensor
                header["lm_head.weight"] = tensor
            elif kind == "wrong_layer":
                header[name.replace(".1.", ".2.")] = tensor
            elif kind == "wrong_module":
                header[name.replace("mlp", "self_attn")] = tensor
            elif kind == "duplicate_side":
                header[name.replace("lora_A", "lora_B.default")] = tensor
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                probe.check_header(encoded(header, size), 2, DIMS)

    def test_wrong_shapes_dtype_offsets_and_file_size(self):
        for change in (
            {"shape": [32, 48]}, {"shape": [48, 16]}, {"shape": [48.0, 32]},
            {"dtype": "I16"}, {"dtype": "F32"}, {"data_offsets": [0, 1]},
            {"data_offsets": [0, 3072]}, {"data_offsets": None},
        ):
            header, size = adapter()
            header["base_model.model.model.layers.1.mlp.up_proj.lora_B.weight"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.check_header(encoded(header, size), 2, DIMS)
        for size_error in (-1, 1):
            header, size = adapter()
            with self.assertRaises(ValueError):
                probe.check_header(encoded(header, size + size_error), 2, DIMS)

    def test_malformed_header(self):
        for raw in (b"", b"x" * 8, (10).to_bytes(8, "little") + b"{}",
                    (1).to_bytes(8, "little") + b"["):
            with self.assertRaises(ValueError):
                probe.check_header(io.BytesIO(raw), 2, DIMS)
        duplicate = b'{"a":1,"a":2}'
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            probe.check_header(io.BytesIO(len(duplicate).to_bytes(8, "little") + duplicate), 2, DIMS)


@patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
class Command(unittest.TestCase):
    args = ["--config", "config.json", "--train-examples", "33", "--epochs", "2"]

    def test_cli_without_ml_dependencies(self):
        out = io.StringIO()
        with patch.dict(sys.modules, torch=None, peft=None, transformers=None), redirect_stdout(out), \
                patch.object(Path, "read_text", return_value=json.dumps(CFG)), \
                patch.object(Path, "open", return_value=encoded(*adapter())):
            probe.main(self.args + ["--adapter", "adapter_model.safetensors"])
        report = json.loads(out.getvalue())
        self.assertNotIn("forward_check", report)
        self.assertEqual(report["adapter_header"]["parameters"], report["ranks"]["32"]["parameters"])
        self.assertEqual(report["schedules_by_accumulation"]["16"]["total_updates"], 6)

    def test_explicit_check_cannot_silently_skip(self):
        err = io.StringIO()
        with patch.dict(sys.modules, torch=None), redirect_stderr(err), \
                patch.object(Path, "read_text", return_value=json.dumps(CFG)), self.assertRaises(SystemExit) as exc:
            probe.main(self.args + ["--forward-check"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("requires local torch", err.getvalue())

    @unittest.skipUnless(HAS_ML, "optional ML stack")
    def test_cli_with_real_peft_serialization_in_memory(self):
        import torch
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from safetensors.torch import save
        from transformers import LlamaConfig, LlamaForCausalLM

        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            cfg = LlamaConfig(hidden_size=128, intermediate_size=256, num_attention_heads=4,
                              head_dim=48, num_key_value_heads=2, num_hidden_layers=3, vocab_size=128)
            lora = LoraConfig(inference_mode=True, r=32, lora_alpha=64, task_type="CAUSAL_LM",
                              target_modules=[name.split(".")[-1] for name in DIMS])
            model = get_peft_model(LlamaForCausalLM(cfg), lora).requires_grad_(False).eval()
            state = get_peft_model_state_dict(model, save_embedding_layers=False)
            raw = save(state, metadata={"format": "pt"})
        out = io.StringIO()
        with redirect_stdout(out), patch.object(Path, "read_text", return_value=cfg.to_json_string()), \
                patch.object(Path, "open", return_value=io.BytesIO(raw)):
            probe.main(self.args + ["--adapter", "adapter_model.safetensors"])
        header = json.loads(out.getvalue())["adapter_header"]
        self.assertEqual(header["tensors"], 42)
        self.assertEqual(header["parameters"], sum(t.numel() for t in state.values()))
        self.assertEqual(header["tensor_bytes"], sum(t.numel() * t.element_size() for t in state.values()))

    @unittest.skipUnless(HAS_ML, "optional ML stack")
    def test_real_peft_on_synthetic_cpu_llama(self):
        out = io.StringIO()
        with redirect_stdout(out), patch.object(Path, "read_text", return_value=json.dumps(CFG)):
            probe.main(self.args + ["--forward-check"])
        result = json.loads(out.getvalue())["forward_check"]
        self.assertEqual(result["checked_modules_per_variant"], 14)
        rows = result["passed"]
        self.assertEqual([(v["r"], v["alpha"]) for v in rows],
                         [(16, 32), (32, 32), (32, 64), (32, 128), (64, 128)])
        for row in rows:
            self.assertEqual(row["parameters"], 3712 * row["r"])
            self.assertTrue(row["initial_logits_identical"])
            self.assertGreater(row["synthetic_max_abs_logits_change"], 0)
            self.assertLess(row["max_abs_projection_error"], 1e-6)


if __name__ == "__main__":
    unittest.main()
