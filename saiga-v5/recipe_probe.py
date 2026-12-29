"""Offline Saiga/Llama LoRA arithmetic. Only --forward-check imports the ML stack.

python -B recipe_probe.py --config config.json --train-examples 1000 --epochs 2
    [--adapter adapter_model.safetensors] [--forward-check]
"""

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path


BASE_R = 32
DROPOUT = 0.05
DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2}
MAX_HEADER = 16 * 1024 * 1024


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def dimensions(cfg):
    if not isinstance(cfg, dict) or cfg.get("model_type") != "llama":
        raise ValueError("expected a Hugging Face model_type=llama config")
    hidden = positive(cfg.get("hidden_size"), "hidden_size")
    intermediate = positive(cfg.get("intermediate_size"), "intermediate_size")
    layers = positive(cfg.get("num_hidden_layers"), "num_hidden_layers")
    heads = positive(cfg.get("num_attention_heads"), "num_attention_heads")
    kv = cfg.get("num_key_value_heads")
    kv = heads if kv is None else positive(kv, "num_key_value_heads")
    if heads % kv:
        raise ValueError("num_key_value_heads must divide num_attention_heads")
    dim = cfg.get("head_dim")
    if dim is None:
        if hidden % heads:
            raise ValueError("cannot infer head_dim: hidden_size not divisible by num_attention_heads")
        dim = hidden // heads
    positive(dim, "head_dim")
    if dim % 2:
        raise ValueError("standard Llama rotary embeddings need an even head_dim")
    q, k = heads * dim, kv * dim
    # (input, output) of the original Linear, before repeating K/V for GQA.
    return layers, {
        "self_attn.q_proj": (hidden, q),
        "self_attn.k_proj": (hidden, k),
        "self_attn.v_proj": (hidden, k),
        "self_attn.o_proj": (q, hidden),
        "mlp.gate_proj": (hidden, intermediate),
        "mlp.up_proj": (hidden, intermediate),
        "mlp.down_proj": (intermediate, hidden),
    }


def shapes(dims, rank):
    inputs, outputs = dims
    return (rank, inputs), (outputs, rank)


def estimate(layers, projections, rank):
    counts = {name: layers * rank * (i + o) for name, (i, o) in projections.items()}
    n = sum(counts.values())
    memory = {}
    for label, weight, moment in (
        ("fp32_lora_adamw_fp32", 4, 4),
        ("bf16_lora_adamw_fp32", 2, 4),
        ("fp32_lora_adamw_8bit_ideal", 4, 1),
    ):
        memory[label] = {
            "lora": weight * n, "gradients": weight * n, "two_moments": 2 * moment * n,
            "total": (2 * weight + 2 * moment) * n,
        }
    return {
        "by_projection": counts,
        "parameters": n,
        "estimated_bytes": memory,
        "total_mib": {label: row["total"] / 2**20 for label, row in memory.items()},
    }


def grid():
    # Each row is compared to the same fresh baseline, not to the previous row.
    variants = [
        ("baseline", BASE_R, 64, 16, 5e-5),
        ("rank_fixed_scale", 16, 32, 16, 5e-5),
        ("rank_fixed_scale", 64, 128, 16, 5e-5),
        ("alpha", BASE_R, 32, 16, 5e-5),
        ("alpha", BASE_R, 128, 16, 5e-5),
        ("accumulation", BASE_R, 64, 8, 5e-5),
        ("accumulation", BASE_R, 64, 32, 5e-5),
        ("lr", BASE_R, 64, 16, 1e-4),
    ]
    return [
        dict(axis=axis, r=r, alpha=a, scale=a / r, accumulation=acc, lr_hypothesis=lr)
        for axis, r, a, acc, lr in variants
    ]


def schedule(examples, epochs, accumulation):
    full, tail = divmod(examples, accumulation)
    per_epoch = full + bool(tail)
    updates = per_epoch * epochs
    return {
        "updates_per_epoch": per_epoch,
        "last_update_examples_per_epoch": tail or accumulation,
        "total_updates": updates,
        "warmup_updates_if_5pct_floor": updates // 20,
    }


def unique_keys(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError("duplicate JSON key")
        result[name] = value
    return result


def check_header(stream, layers, projections):
    """Validate a single standard PEFT adapter. Never deserialize or read tensor data."""
    prefix = stream.read(8)
    size = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < size <= MAX_HEADER:
        raise ValueError("invalid safetensors header length (limit 16 MiB)")
    payload = stream.seek(0, os.SEEK_END) - 8 - size
    if payload < 0:
        raise ValueError("truncated safetensors header")
    stream.seek(8)
    header = json.loads(stream.read(size).decode("utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(header, dict):
        raise ValueError("expected safetensors header object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError("invalid safetensors metadata")
    if len(header) != 2 * layers * len(projections):
        raise ValueError("expected exactly one A/B pair per projection per layer")

    rank = namespace = None
    seen, spans = set(), []
    by_dtype = Counter()
    for name, entry in header.items():
        match = re.fullmatch(
            r"((?:base_model\.)?(?:model\.){0,2})layers\.(0|[1-9][0-9]*)\."
            r"(\w+\.\w+)\.lora_([AB])(\.default)?\.weight", name
        )
        if not match or not isinstance(entry, dict):
            raise ValueError("unexpected PEFT tensor or descriptor")
        root, layer, proj, side, suffix = match.groups()
        layer = int(layer)
        key = (layer, proj, side)
        if layer >= layers or proj not in projections or key in seen:
            raise ValueError("unexpected or duplicate LoRA projection")
        seen.add(key)
        shape, dtype, offsets = entry.get("shape"), entry.get("dtype"), entry.get("data_offsets")
        if not isinstance(shape, list) or len(shape) != 2 or not all(type(d) is int and d > 0 for d in shape):
            raise ValueError("invalid LoRA tensor shape")
        index = 0 if side == "A" else 1
        if rank is None:
            rank = shape[index]
            namespace = (root, suffix)
        if (root, suffix) != namespace:
            raise ValueError("mixed adapter namespaces")
        expected = shapes(projections[proj], rank)[index]
        if tuple(shape) != expected:
            raise ValueError(f"layer {layer} {proj} LoRA {side}: expected {expected}, got {shape}")
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise ValueError("expected F32, F16 or BF16 LoRA tensors")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(x) is int for x in offsets):
            raise ValueError("invalid data_offsets")
        count = math.prod(shape)
        if offsets[1] - offsets[0] != count * DTYPE_BYTES[dtype]:
            raise ValueError("tensor byte size disagrees with shape/dtype")
        spans.append(offsets)
        by_dtype[dtype] += count

    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError("overlapping or gapped tensor offsets")
        end = stop
    if end != payload:
        raise ValueError("file length disagrees with tensor offsets")
    n = sum(by_dtype.values())
    if n != estimate(layers, projections, rank)["parameters"]:
        raise ValueError("header parameter count disagrees with estimate")
    return {
        "r": rank, "matches_baseline_rank": rank == BASE_R, "tensors": len(seen),
        "parameters": n, "parameters_by_dtype": dict(by_dtype), "tensor_bytes": end,
        "scope": "Shapes and sizes only; no weight values, alpha, base identity or resume validation.",
    }


def report(cfg, examples, epochs):
    positive(examples, "train-examples")
    positive(epochs, "epochs")
    layers, projections = dimensions(cfg)
    rows = grid()
    return {
        "scope": "Standard fresh LoRA, bias=none, no rsLoRA/DoRA. No training or quality inference.",
        "per_projection": "A[r,in], B[out,r]: layers * r * (in + out) adapter parameters.",
        "initialization": "Random A, zero B. In eval the added output is (alpha/r) * B(A(x)), initially zero.",
        "resume": "Changing r changes A/B shapes: not an ordinary resume. Exact resume needs the same contract and state.",
        "layers": layers,
        "linear_in_out": projections,
        "memory_assumptions": [
            "Adapter-only estimates, not peak VRAM. Gradients same dtype as LoRA; two AdamW moments.",
            "BF16 base does not imply BF16 adapters. 8-bit is ideal payload only, excluding scales, small FP32 states and paging.",
            "Excludes base, activations, master copies, workspaces, allocator and optimizer overhead.",
        ],
        "ranks": {str(r): estimate(layers, projections, r) for r in sorted({v["r"] for v in rows})},
        "budget": {
            "accepted_train_examples": examples, "epochs": epochs, "batch": 1, "world_size": 1,
            "examples_seen": examples * epochs, "microsteps": examples * epochs,
            "assumption": "Unpacked; flush partial accumulation each epoch, no max_steps. Not a measured Trainer or token count.",
        },
        "schedules_by_accumulation": {
            str(a): schedule(examples, epochs, a) for a in sorted({v["accumulation"] for v in rows})
        },
        "dropout": DROPOUT,
        "fresh_lora_grid": rows,
    }


def forward_check():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError as exc:
        raise RuntimeError("--forward-check requires local torch, peft and transformers with Llama") from exc

    tiny = dict(model_type="llama", hidden_size=128, intermediate_size=192,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                vocab_size=64, max_position_embeddings=32, use_cache=False)
    layers, projections = dimensions(tiny)
    results = []
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        ids = torch.tensor([[1, 7, 3, 5]], device="cpu")
        # Accumulation and learning rate have no role in a forward pass.
        for r, alpha in sorted({(v["r"], v["alpha"]) for v in grid()}):
            torch.random.default_generator.manual_seed(42)
            base = LlamaForCausalLM(LlamaConfig(**tiny)).cpu().float().requires_grad_(False).eval()
            original = base(ids).logits
            config = LoraConfig(
                task_type="CAUSAL_LM", r=r, lora_alpha=alpha, lora_dropout=DROPOUT,
                bias="none", init_lora_weights=True, inference_mode=True,
                target_modules=[name.split(".")[-1] for name in projections],
            )
            model = get_peft_model(base, config).requires_grad_(False).eval()
            torch.testing.assert_close(model(ids).logits, original, rtol=0, atol=0)
            measured = Counter()
            max_error = 0.0
            scale = alpha / r
            for idx, layer in enumerate(model.get_base_model().model.layers):
                for name, dims in projections.items():
                    module = layer.get_submodule(name)
                    a = module.lora_A["default"].weight
                    b = module.lora_B["default"].weight
                    if (tuple(a.shape), tuple(b.shape)) != shapes(dims, r):
                        raise ValueError(f"PEFT shape mismatch: layer {idx} {name}")
                    if module.scaling["default"] != scale or torch.count_nonzero(b):
                        raise ValueError(f"unexpected PEFT scale or initialization: layer {idx} {name}")
                    measured[name] += a.numel() + b.numel()

                    # A zero B would mask a wrong scale. Perturb only this synthetic adapter.
                    b.normal_(std=0.01)
                    x = torch.randn(1, 4, dims[0], device="cpu")
                    expected = ((x @ a.T) @ b.T) * scale
                    actual = module(x) - module.get_base_layer()(x)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    if not torch.count_nonzero(actual):
                        raise ValueError(f"zero synthetic LoRA contribution: layer {idx} {name}")
                    max_error = max(max_error, (actual - expected).abs().max().item())
            n = sum(p.numel() for name, p in model.named_parameters() if ".lora_" in name)
            predicted = estimate(layers, projections, r)
            if measured != predicted["by_projection"] or n != predicted["parameters"]:
                raise ValueError("PEFT parameter count mismatch")
            delta = (model(ids).logits - original).abs().max().item()
            if not math.isfinite(delta) or delta == 0:
                raise ValueError("expected finite nonzero synthetic logits change")
            results.append(dict(r=r, alpha=alpha, scale=scale, parameters=n,
                                initial_logits_identical=True, max_abs_projection_error=max_error,
                                synthetic_max_abs_logits_change=delta))
    return {"scope": "Synthetic CPU Llama only; standard init, then artificial nonzero B.",
            "config": tiny, "checked_modules_per_variant": layers * len(projections), "passed": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Local HF Llama config.json")
    parser.add_argument("--train-examples", type=int, required=True, help="Accepted train rows, not a dataset path")
    parser.add_argument("--epochs", type=int, default=1, help="Whole epochs (default: 1)")
    parser.add_argument("--adapter", type=Path, help="Local adapter_model.safetensors, header only")
    parser.add_argument("--forward-check", action="store_true", help="Run the optional offline synthetic PEFT check")
    args = parser.parse_args(argv)
    try:
        cfg = json.loads(args.config.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        result = report(cfg, args.train_examples, args.epochs)
        if args.adapter is not None:
            with args.adapter.open("rb", buffering=0) as stream:
                result["adapter_header"] = check_header(stream, result["layers"], result["linear_in_out"])
        if args.forward_check:
            result["forward_check"] = forward_check()
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
