"""Five-fold ConvNeXt-Tiny ablation of Sharpen-Less; original HDD pixels only."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

import torch
from torchvision.models import ConvNeXt_Tiny_Weights

import camil_data
from multiscale_data import PixelCache, cache_key
from E2E_MultiScale_OptIn import multiscale_rankattn_sharpnext_train as archive
from E2E_MultiScale_OptIn import multiscale_selector_rank_attention_train as rank
from E2E_MultiScale_OptIn.multiscale_sharpen_less_convnext_model import (
    ConvNeXtSharpenLessMIL, SETTINGS,
)

common = rank.run.__globals__["baseline"]
BASE = ROOT / "runs/s123_rankattn_sharpen_less_hdd_5fold_20261130_012508"
REFERENCE = 0.8680634250693803
WEIGHTS = ROOT / "pretrained_weights/convnext_tiny-983f1562.pth"


def weights_digest():
    digest = hashlib.sha256()
    with WEIGHTS.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    if not value.startswith("983f1562"):
        raise RuntimeError(f"Official ConvNeXt-Tiny weight hash mismatch: {value}")
    return value


def make_config(fold):
    source = BASE / f"mil_fold_{fold}/fold_{fold}/config.yaml"
    if archive.read_yaml(source) != archive.expected_config(fold):
        raise RuntimeError(f"Sharpen-Less recipe differs from the archived baseline: {source}")
    # Apply the original loaders/defaults while this is still the baseline recipe.
    config = common.load_config(source)
    config["shared_encoder"].update(
        backbone="convnext_tiny", trainable="last_stage", stochastic_depth_prob=0.0,
        weights_path=str(WEIGHTS), weights="IMAGENET1K_V1", weights_sha256=weights_digest(),
    )
    # ConvNeXt uses LayerNorm; the ResNet-only BN setting has no counterpart.
    config["shared_encoder"].pop("freeze_bn", None)
    return config


def preflight():
    summary = archive.read_json(BASE / "summary.json")
    if summary["fold_count"] != 5 or abs(summary["test_auc_mean"] - REFERENCE) > 1e-10:
        raise RuntimeError("Expected the completed Sharpen-Less 0.868063 baseline")
    for fold in range(5):
        archive.verify_input(fold)
        meta = archive.read_json(BASE / f"mil_fold_{fold}/fold_{fold}/rankattn_step.json")
        if meta["variant"] != "meanmix05_sharpen" or meta["settings"] != SETTINGS:
            raise RuntimeError(f"Wrong Sharpen-Less variant in Fold {fold}")
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS.resolve() != WEIGHTS:
        raise RuntimeError("Pretrained weights must stay under the original project directory")
    if not WEIGHTS.is_file():
        print(f"[weights] Downloading ImageNet weights to {WEIGHTS}", flush=True)
        torch.hub.download_url_to_file(
            ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url, str(WEIGHTS), hash_prefix="983f1562",
        )
    for fold in range(5):
        make_config(fold)
    print(f"[preflight OK] SR=0; K=4; T=0.925; mix=0.05; weights sha256={weights_digest()}", flush=True)


def train_wsi(model, sample, cache, optimizer, device, config, epoch):
    """Original training step, changing only the ResNet-specific gradient probe."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, cls, sr, neg_entropy, _, aem_weight = common.wsi_forward(
        model, sample, cache, device, config, epoch=epoch)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite multiscale E2E loss")
    total.backward()
    probe = model.base.encoder.features[7][0].block[0].weight
    if model.fusion[1].weight.grad is None or probe.grad is None:
        raise RuntimeError("Missing E2E gradient to fusion / shared ConvNeXt encoder")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(config["gradient_clip_norm"]), error_if_nonfinite=True)
    optimizer.step()
    return {"train_loss_cls": cls.item(), "train_loss_sr": sr.item(),
            "train_loss_total": total.item(), "train_attention_entropy": -neg_entropy.item(),
            "grad_norm": norm.item(), "aem_weight": aem_weight}


def run_fold(fold, output, device_name):
    archive.verify_input(fold)
    config = make_config(fold)
    protocol = camil_data.read_camil_protocol(archive.PROTO)
    print(f"[startup] Fold {fold}: reading original HDD LR paths and existing HR cache", flush=True)
    samples, provenance = camil_data.load_camil_samples(
        protocol, train_root=archive.TRAIN_ROOT, test_root=archive.TEST_ROOT, require_hr=True)
    archive.validate_samples(samples)
    cache_dir = archive.CACHE_DIRS[fold]
    rank.validate_ranked_cache(cache_dir, fold)
    index = archive.read_json(cache_dir / "index.json")
    if index.get("scale") != 16 or set(index["regions"]) != {
        cache_key(hr) for sample in samples.values() for hr in sample["hr_paths"]
    }:
        raise RuntimeError("Original HR cache does not match these Region paths")
    cache = PixelCache(cache_dir, index)
    archive.verify_cache_object(cache, fold)
    provenance["hr_cache"] = {"path": str(cache_dir / "index.json"),
                              "sha256": archive.CACHE_HASHES[fold], "k": 4, "patch_size": 256}
    provenance["lr_storage"] = {"mode": "original_hdd", "roots": [
        str(archive.TRAIN_ROOT), str(archive.TEST_ROOT)]}
    provenance["encoder_pretrained"] = {"path": str(WEIGHTS), "sha256": weights_digest(),
                                        "source": ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url}
    archive.verify_provenance(provenance, fold)
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Baseline requires BF16 support")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = output / f"mil_fold_{fold}/fold_{fold}"
    # This worker is a separate process. Restore even its in-memory original function.
    original_step = common.train_wsi
    try:
        common.train_wsi = train_wsi
        result = common.train_fold(
            config, protocol, samples, provenance, cache, fold, out, device,
            model_factory=ConvNeXtSharpenLessMIL, optimizer_factory=make_half_lr_optimizer(common.build_optimizer, "encoder"),
            training_entry=Path(__file__).name,
        )
    finally:
        common.train_wsi = original_step
    if not math.isfinite(result["auc"]) or result["slide_count"] != (78 if fold in (0, 4) else 79):
        raise RuntimeError("Unexpected test metrics or held-out WSI count")
    archive.verify_subset(archive.read_yaml(out / "config.yaml"), config)
    archive.require_hash(cache_dir / "index.json", archive.CACHE_HASHES[fold])
    info = archive.read_json(out / "run_info.json")
    info.update(hr_patch_selection="lr-lesion-top4-v1", encoder="convnext_tiny", sr_enabled=False)
    archive.write_json(out / "run_info.json", info)
    archive.write_json(out / "encoder_ablation.json", {
        "baseline": "sharpen_less", "baseline_auc_mean": REFERENCE,
        "encoder": config["shared_encoder"], "pooling": SETTINGS,
        "sr_enabled": False, "data_reused": True,
        "projection_input_dim": 1536, "embedding_dim": 256,
    })



def make_half_lr_optimizer(factory, mode):
    def wrapped(model, config):
        opt = factory(model, config)

        encoder_ids = {
            id(p) for p in model.base.encoder.parameters()
            if p.requires_grad
        }

        sr_ids = {
            id(p) for p in model.base.sr.parameters()
            if p.requires_grad
        }

        all_ids = {
            id(p) for p in model.parameters()
            if p.requires_grad
        }

        if mode == "encoder":
            target_ids = encoder_ids
        elif mode == "head":
            target_ids = all_ids - encoder_ids - sr_ids
        else:
            raise RuntimeError(mode)

        if not target_ids:
            raise RuntimeError("Empty LR target")

        changed_ids = set()

        for i, group in enumerate(opt.param_groups):
            ids = {id(p) for p in group["params"]}
            overlap = ids & target_ids

            old_lr = float(group["lr"])

            if overlap:
                if not ids.issubset(target_ids):
                    raise RuntimeError(
                        "Mixed optimizer parameter group"
                    )

                if mode == "head":
                    if abs(old_lr - 2e-4) > 1e-10:
                        raise RuntimeError(
                            f"Unexpected head LR: {old_lr}"
                        )

                group["lr"] = old_lr * 0.5

                if "initial_lr" in group:
                    group["initial_lr"] = group["lr"]

                changed_ids.update(ids)

            print(
                f"[LR-CHECK] mode={mode} "
                f"group={group.get('name', i)} "
                f"params={len(ids)} "
                f"old_lr={old_lr:.8g} "
                f"new_lr={group['lr']:.8g}",
                flush=True
            )

        if changed_ids != target_ids:
            raise RuntimeError(
                "Incomplete LR parameter coverage"
            )

        print(
            f"[LR-CHECK OK] {mode}: "
            f"{len(changed_ids)} tensors adjusted",
            flush=True
        )

        return opt

    return wrapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--one-fold", type=int, choices=range(5), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_only:
        preflight()
        return
    if args.output is None:
        parser.error("--output is required")
    args.output = args.output.resolve()
    if not args.output.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Use a new output directory inside this project's runs/")
    if args.one_fold is not None:
        run_fold(args.one_fold, args.output, args.device)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    preflight()
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), HERE / "multiscale_sharpen_less_convnext_model.py",
               HERE / "launch_sharpen_less_convnext_5fold.sh"]
    for source in sources:
        shutil.copy2(source, inputs / source.name)
    dependencies = [Path(common.__file__), Path(rank.__file__), Path(archive.__file__),
                    ROOT / "models/shared_resnet_sr.py", HERE / "multiscale_scale_projection_train.py",
                    HERE / "multiscale_rankattn_sharpen_model.py"]
    archive.write_json(inputs / "provenance.json", {
        "baseline": str(BASE), "baseline_auc_mean": REFERENCE,
        "pretrained_weights": {"path": str(WEIGHTS), "sha256": weights_digest()},
        "sources": {str(p.relative_to(ROOT)): archive.sha256(p) for p in sources + dependencies},
    })
    results = []
    for fold in range(5):
        print(f"\n[ConvNeXt-Tiny] Fold {fold}; SR=0; full WSI; original HDD pixels", flush=True)
        subprocess.run([sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                        "--output", str(args.output), "--device", args.device,
                        "--one-fold", str(fold)], cwd=ROOT, check=True)
        results.append(archive.read_json(args.output / f"mil_fold_{fold}/fold_{fold}/test_metrics.json"))
    aucs = [float(r["auc"]) for r in results]
    summary = {"variant": "sharpen_less_convnext_tiny", "fold_count": 5,
               "test_auc_mean": mean(aucs), "test_auc_std": stdev(aucs),
               "sharpen_less_reference_auc_mean": REFERENCE,
               "delta_vs_sharpen_less": mean(aucs) - REFERENCE, "folds": results}
    for key in ("best_val_auc", "acc", "bacc", "sensitivity", "specificity"):
        summary[key + "_mean"] = mean(float(r[key]) for r in results)
    archive.write_json(args.output / "summary.json", summary)
    print(f"[five folds] Test AUC {mean(aucs):.6f} +/- {stdev(aucs):.6f}; "
          f"Sharpen-Less {REFERENCE:.6f}; delta {(mean(aucs)-REFERENCE)*100:+.2f} pp", flush=True)


if __name__ == "__main__":
    main()
