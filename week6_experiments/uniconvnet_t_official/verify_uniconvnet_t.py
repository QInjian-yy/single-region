"""CUDA preflight for the official UniConvNet-T WSI adapter; no training run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

from E2E_MultiScale_OptIn.multiscale_sharpen_less_uniconvnet_train import (
    ENCODER_LR, HEAD_LR, SOURCE_COMMIT, WEIGHT_REVISION, WEIGHT_SHA256, WEIGHTS, configure_model,
)
from E2E_MultiScale_OptIn import multiscale_sharpen_less_convnext_fastram_train as fast
from E2E_MultiScale_OptIn.multiscale_sharpen_less_uniconvnet_model import UniConvNetSharpenLessMIL

MODEL_SOURCE_SHA256 = "295b40b9822a9861e8cf3f835baae4e4f666964a9d65d3526206fa487f5a0ee0"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--regions", type=int, default=2)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Run this validation on a CUDA device after building official DCNv3")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")
    if args.regions < 1:
        parser.error("--regions must be positive")
    if sha256(WEIGHTS) != WEIGHT_SHA256:
        raise RuntimeError("Official UniConvNet-T checkpoint SHA-256 mismatch")
    source_hash = sha256(HERE / "UniConvNet.py")
    if source_hash != MODEL_SOURCE_SHA256:
        raise RuntimeError("UniConvNet.py does not match the pinned official source file")

    fast.convnext.BASE = fast.archived_run(fast.convnext.BASE.name)
    reference, _ = fast.verify_reference()
    raw = fast.convnext.make_config(0)
    historic = fast.archive.read_yaml(reference / "mil_fold_0/fold_0/config.yaml")
    historic["shared_encoder"]["weights_path"] = raw["shared_encoder"]["weights_path"]
    if raw != historic:
        raise RuntimeError("Archived training recipe changed")
    config = configure_model(fast.configure_lr(raw, ENCODER_LR))
    config["precision"] = args.precision
    torch.manual_seed(config["seed"])
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    model = UniConvNetSharpenLessMIL(config).to(device)
    encoder, head = model.base.encoder, model.base.classifier_head
    if (encoder.load_audit["missing_keys"] or encoder.load_audit["unexpected_keys"]
            or not encoder.load_audit["official_norm_loaded"]
            or encoder.load_audit["source_tensor_keys"] != encoder.load_audit["model_tensor_keys"]):
        raise RuntimeError(f"Incomplete official checkpoint load: {encoder.load_audit}")
    if (head.projection[0].normalized_shape != (512,) or head.projection[1].in_features != 512
            or head.hr_projection[0].normalized_shape != (512,)
            or head.hr_projection[1].in_features != 512):
        raise RuntimeError("LR/HR ScaleProj does not match the 512->256 adapter")
    optimizer = fast.common.build_optimizer(model, config)
    rates = fast.verify_lrs(optimizer, ENCODER_LR)
    if rates.get("head_decay") != HEAD_LR:
        raise RuntimeError(f"Wrong head LR: {rates}")
    groups = {g["name"]: {id(p) for p in g["params"]} for g in optimizer.param_groups}
    if not {id(p) for p in encoder.model.norm.parameters()} <= groups["encoder_no_decay"]:
        raise RuntimeError("Official output LayerNorm is missing from the encoder optimizer group")
    if (id(head.projection[1].weight) not in groups["head_decay"]
            or not {id(p) for p in head.projection[0].parameters()} <= groups["head_no_decay"]):
        raise RuntimeError("LR ScaleProj parameters are missing from the expected optimizer groups")
    frozen = list(encoder.model.downsample_layers[:3]) + list(encoder.model.stages[:3])
    trainable = [encoder.model.downsample_layers[3], encoder.model.stages[3], encoder.model.norm]
    if any(p.requires_grad for module in frozen for p in module.parameters()):
        raise RuntimeError("A frozen stem/early stage was accidentally unfrozen")
    if any(not p.requires_grad for module in trainable for p in module.parameters()):
        raise RuntimeError("Final downsample, Stage 4 or official norm was accidentally frozen")

    n = args.regions
    lr = torch.rand(n, 3, 512, 512, device=device)
    hr = torch.rand(n, 4, 3, 256, 256, device=device)
    sample = {"label": 1, "n_regions": n, "lr_paths": [None] * n,
              "hr_paths": [None] * n}
    cache = SimpleNamespace(read=lambda _: (hr, None))
    before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    optimizer.zero_grad(set_to_none=True)
    with patch.object(fast.common.engine, "load_images", return_value=lr):
        with fast.common.engine.autocast(device, args.precision):
            total, cls, _, _, logits, _ = fast.common.wsi_forward(
                model, sample, cache, device, config, epoch=1)
        total.backward()
    grad_params = [p for p in model.parameters() if p.requires_grad]
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in grad_params):
        raise RuntimeError("Missing or nonfinite gradient in a trainable parameter")
    torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    if not any(not torch.equal(before[name], p) for name, p in model.named_parameters()
               if name in before):
        raise RuntimeError("Optimizer step did not update trainable parameters")
    if any(p.grad is not None for module in frozen for p in module.parameters()):
        raise RuntimeError("Frozen encoder parameters received gradients")

    shapes = {"lr_input": [n, 3, 512, 512], "hr_input": [n, 4, 3, 256, 256],
              "lr_encoder_output": list(encoder(torch.rand(1, 3, 512, 512, device=device)).shape),
              "hr_encoder_output": list(encoder(torch.rand(4, 3, 256, 256, device=device)).shape),
              "lr_projection": list(head.projection(torch.rand(1, 512, device=device)).shape),
              "hr_projection": list(head.hr_projection(torch.rand(4, 512, device=device)).shape),
              "logits": list(logits.shape)}
    if shapes["lr_encoder_output"] != [1, 512] or shapes["hr_encoder_output"] != [4, 512]:
        raise RuntimeError(f"Unexpected official feature shape: {shapes}")
    if shapes["logits"] != [1, 2]:
        raise RuntimeError(f"Unexpected WSI classifier output: {shapes['logits']}")
    result = {
        "checkpoint_load": encoder.load_audit,
        "source_commit": SOURCE_COMMIT, "weights_revision": WEIGHT_REVISION,
        "weights_bytes": WEIGHTS.stat().st_size, "weights_sha256": WEIGHT_SHA256,
        "official_source_sha256": source_hash,
        "device": str(device), "precision": args.precision, "shapes": shapes,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer_lrs": rates, "loss": float(total.detach()), "gradient_parameters": len(grad_params),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
