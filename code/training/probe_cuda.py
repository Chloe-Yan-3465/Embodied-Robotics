"""Check local Mini-VLA weights and equivalence of batched flow evaluation."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minivla.normalization import NormalizationStats
from training.model_setup import load_pretrained_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")
    leaf = torch.ones((16, 16), device=device, requires_grad=True)
    (leaf @ leaf).mean().backward()
    assert torch.isfinite(leaf.grad).all()
    payload = torch.load(args.checkpoint, weights_only=False, map_location="cpu") if args.checkpoint else None
    stats = NormalizationStats.from_dict(payload["normalization_stats"]) if payload else None
    horizon = int(payload["model_config"]["action_horizon"]) if payload else 16
    model, tokenizer, _, _ = load_pretrained_model(device=device, action_horizon=horizon, stats=stats)
    if payload:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    texts = tokenizer(
        ["press the red button then the yellow button", "press the yellow button then the red button"],
        max_length=32, padding="max_length", truncation=True, return_tensors="pt",
    )
    assert not torch.equal(texts["input_ids"][0], texts["input_ids"][1])
    rgb = torch.zeros((1, 3, 128, 128), device=device)
    state = torch.zeros((1, 9), device=device)
    generator = torch.Generator(device=device).manual_seed(42)
    draws = torch.cat([torch.randn((1, horizon, 7), generator=generator, device=device) for _ in range(8)])
    with torch.inference_mode():
        memory, padding = model.encode_observation(
            rgb, rgb, texts.input_ids[:1].to(device), texts.attention_mask[:1].to(device), state
        )

        def integrate(noise):
            batch = len(noise)
            values = noise
            mask = torch.ones(batch, horizon, dtype=torch.bool, device=device)
            for step in range(5):
                times = torch.full((batch,), step / 5, device=device, dtype=values.dtype)
                values = values + model.velocity_field(
                    values, times, memory.expand(batch, -1, -1), padding.expand(batch, -1), mask
                ) / 5
            return values

        batched = integrate(draws)
        serial = torch.cat([integrate(chunk) for chunk in draws.split(1)])
        torch.testing.assert_close(batched, serial, rtol=2e-4, atol=2e-5)
    print(json.dumps({
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "tokenization_distinguishes_instruction_order": True,
        "flow_max_abs_difference": float((batched - serial).abs().max().item()),
    }, indent=2))


if __name__ == "__main__":
    main()
