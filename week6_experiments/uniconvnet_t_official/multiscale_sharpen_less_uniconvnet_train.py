"""Run the official UniConvNet-T encoder with the archived EncQuarterLR recipe."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

import torch

os.environ["RANK_SHARPEN_NEXT"] = "sharpen_less"

from E2E_MultiScale_OptIn import multiscale_sharpen_less_convnext_fastram_train as fast
from E2E_MultiScale_OptIn.multiscale_sharpen_less_uniconvnet_model import UniConvNetSharpenLessMIL

WEIGHTS = ROOT / "pretrained_weights/uniconvnet_t_1k_224_ema.pth"
WEIGHT_REVISION = "5f40800077da51282478d81845e527f85afba007"
WEIGHT_URL = f"https://huggingface.co/ai-modelwithcode/UniConvNet/resolve/{WEIGHT_REVISION}/uniconvnet_t_1k_224_ema.pth"
SOURCE_COMMIT = "5d66e8954a9f4836856f2fb596b8e9358d87b2ad"
WEIGHT_SHA256 = "f99d170a33140f1af579606fd1d04b28527ba29568ca10b49d94ae47bef2cc2b"
ENCODER_LR, HEAD_LR = 2.5e-6, 2e-4
VARIANT = "sharpen_less_uniconvnet_t_official_fastram_v1"
GENERATED_SOURCE_PARTS = {"__pycache__", "build"}
GENERATED_SOURCE_SUFFIXES = {".pyc", ".pyo", ".so", ".o", ".obj", ".a", ".dll", ".pyd", ".lib"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def operator_source_files(directory):
    """Hash every textual upstream operator file, including headers such as .cuh."""
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix in GENERATED_SOURCE_SUFFIXES:
            continue
        relative = path.relative_to(directory)
        if any(part in GENERATED_SOURCE_PARTS or part.endswith(".egg-info") for part in relative.parts):
            continue
        if b"\0" not in path.read_bytes():
            yield path


def configure_model(config):
    config["shared_encoder"].update(
        backbone="uniconvnet_t", weights="UniConvNet_T_1k_224_ema",
        weights_path=str(WEIGHTS), weights_sha256=WEIGHT_SHA256,
        trainable="last_stage_and_official_norm", stochastic_depth_prob=0.0,
        encoder_lr=ENCODER_LR,
    )
    config["classification"]["encoder_lr"] = ENCODER_LR
    config["classification"]["head_lr"] = HEAD_LR
    return config


def train_wsi(model, sample, cache, optimizer, device, config, epoch):
    common = fast.common
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, cls, sr, neg_entropy, _, aem_weight = common.wsi_forward(
        model, sample, cache, device, config, epoch=epoch)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite multiscale E2E loss")
    total.backward()
    encoder_probe = next(p for p in model.base.encoder.parameters() if p.requires_grad)
    if model.fusion[1].weight.grad is None or encoder_probe.grad is None:
        raise RuntimeError("Missing end-to-end gradient to Fusion or UniConvNet-T")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(config["gradient_clip_norm"]), error_if_nonfinite=True)
    optimizer.step()
    return {"train_loss_cls": cls.item(), "train_loss_sr": sr.item(),
            "train_loss_total": total.item(), "train_attention_entropy": -neg_entropy.item(),
            "grad_norm": norm.item(), "aem_weight": aem_weight}


def run_worker(args, options):
    convnext = fast.convnext
    original_config, original_model, original_step = (
        convnext.make_config, convnext.ConvNeXtSharpenLessMIL, convnext.train_wsi)

    def make_config(fold):
        return configure_model(fast.configure_lr(original_config(fold), ENCODER_LR))

    try:
        convnext.make_config = make_config
        convnext.ConvNeXtSharpenLessMIL = UniConvNetSharpenLessMIL
        convnext.train_wsi = train_wsi
        fast.run_worker(args, options)
    finally:
        convnext.make_config = original_config
        convnext.ConvNeXtSharpenLessMIL = original_model
        convnext.train_wsi = original_step
    fold_dir = args.output / f"mil_fold_{args.one_fold}/fold_{args.one_fold}"
    info_path = fold_dir / "run_info.json"
    if info_path.is_file():
        info = fast.archive.read_json(info_path)
        info["encoder"] = "official_uniconvnet_t"
        info["training_entry"] = Path(__file__).name
        info["encoder_source_commit"] = SOURCE_COMMIT
        info["encoder_weights_sha256"] = WEIGHT_SHA256
        fast.archive.write_json(info_path, info)
    ablation_path = fold_dir / "encoder_ablation.json"
    if ablation_path.is_file():
        record = fast.archive.read_json(ablation_path)
        record.update(encoder="official_uniconvnet_t", projection_input_dim=512,
                      readout="official_forward_features_global_mean_layernorm",
                      source_commit=SOURCE_COMMIT, weights_sha256=WEIGHT_SHA256)
        fast.archive.write_json(ablation_path, record)
    provenance_path = fold_dir / "data_provenance.json"
    if provenance_path.is_file():
        provenance = fast.archive.read_json(provenance_path)
        provenance["encoder_pretrained"] = {
            "path": str(WEIGHTS), "sha256": WEIGHT_SHA256, "source": WEIGHT_URL,
            "huggingface_revision": WEIGHT_REVISION, "official_source_commit": SOURCE_COMMIT,
        }
        fast.archive.write_json(provenance_path, provenance)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ram-gib", type=float, default=8)
    parser.add_argument("--ram-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--one-fold", type=int, choices=range(5))
    parser.add_argument("--worker-fold", type=int, choices=range(5), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not WEIGHTS.is_file():
        parser.error(f"Missing official checkpoint; download {WEIGHT_URL} to {WEIGHTS}")
    fast.convnext.BASE = fast.archived_run(fast.convnext.BASE.name)
    if args.ram_gib <= 0 or args.ram_gib > 8:
        parser.error("--ram-gib must be in (0, 8]")
    if args.worker_fold is not None:
        args.one_fold = args.worker_fold
        info = fast.archive.read_json(args.output / "inputs/provenance.json")
        if info.get("variant") != VARIANT or args.one_fold not in info["folds"]:
            raise RuntimeError("Fold worker does not match the prepared UniConvNet run")
        if sha256(WEIGHTS) != WEIGHT_SHA256:
            raise RuntimeError("Official checkpoint SHA-256 mismatch")
        args.encoder_lr = ENCODER_LR
        run_worker(args, fast.FastDataOptions(
            cache_bytes=int(args.ram_gib * fast.GIB) if args.ram_cache else 0,
            prefetch_depth=0))
        return

    reference, imagenet_sha = fast.verify_reference()
    for fold in (range(5) if args.one_fold is None else (args.one_fold,)):
        original = fast.convnext.make_config(fold)
        historic = fast.archive.read_yaml(reference / f"mil_fold_{fold}/fold_{fold}/config.yaml")
        historic["shared_encoder"]["weights_path"] = original["shared_encoder"]["weights_path"]
        if original != historic:
            raise RuntimeError(f"Fold {fold} recipe differs from the EncQuarterLR archive")
        fast.archive.verify_input(fold)
    options = fast.FastDataOptions(
        cache_bytes=int(args.ram_gib * fast.GIB) if args.ram_cache else 0, prefetch_depth=0)
    weight_hash = sha256(WEIGHTS)
    if weight_hash != WEIGHT_SHA256:
        raise RuntimeError(f"Official checkpoint SHA-256 mismatch: {weight_hash}")
    print(f"[reference] {reference}; Test AUC={fast.REFERENCE_AUC:.6f}", flush=True)
    print(f"[encoder] UniConvNet-T; source commit={SOURCE_COMMIT}; weight bytes={WEIGHTS.stat().st_size}; "
          f"weight sha256={weight_hash}; source={WEIGHT_URL}", flush=True)
    print(f"[recipe] actual encoder_lr={ENCODER_LR:g} head_lr={HEAD_LR:g}; "
          f"FastRAM V1={asdict(options)}; baseline ImageNet SHA256={imagenet_sha}", flush=True)

    if args.check_only:
        config = configure_model(fast.configure_lr(fast.convnext.make_config(0), ENCODER_LR))
        torch.manual_seed(config["seed"])
        model = UniConvNetSharpenLessMIL(config)
        optimizer = fast.common.build_optimizer(model, config)
        rates = fast.verify_lrs(optimizer, ENCODER_LR)
        print("[strict checkpoint load] " + json.dumps(model.base.encoder.load_audit, sort_keys=True))
        print("[optimizer LR OK] " + json.dumps(rates, sort_keys=True))
        print(f"[parameters] total={sum(p.numel() for p in model.parameters())} "
              f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        return

    if args.output is None:
        parser.error("--output is required for training")
    args.output = args.output.resolve()
    if (fast.ROOT / "runs").resolve() not in args.output.parents:
        parser.error("Use a new output directory inside this project's runs/")
    if args.output.exists():
        raise FileExistsError(args.output)
    folds = tuple(range(5)) if args.one_fold is None else (args.one_fold,)
    args.output.mkdir(parents=True)
    inputs = args.output / "inputs"
    inputs.mkdir()
    sources = [Path(__file__), HERE / "multiscale_sharpen_less_uniconvnet_model.py",
               HERE / "UniConvNet.py", HERE / "verify_uniconvnet_t.py",
               HERE / "launch_sharpen_less_uniconvnet_5fold.sh",
               HERE / "archive_uniconvnet_t_official.py",
               HERE / "UNICONVNET_OFFICIAL_INSTALL.md", HERE / "UNICONVNET_OFFICIAL_LICENSE",
               HERE / "UNICONVNET_T_DEPLOYMENT.md"]
    sources.extend(operator_source_files(HERE / "ops_dcnv3"))
    fast.archive.write_json(inputs / "provenance.json", {
        "variant": VARIANT, "reference_run": str(reference),
        "reference_test_auc": fast.REFERENCE_AUC, "folds": folds,
        "encoder_lr": ENCODER_LR, "head_lr": HEAD_LR,
        "fast_data": asdict(options), "pretrained_weights": {
            "path": str(WEIGHTS), "source": WEIGHT_URL, "bytes": WEIGHTS.stat().st_size,
            "sha256": weight_hash, "huggingface_revision": WEIGHT_REVISION,
            "official_source_commit": SOURCE_COMMIT},
        "baseline_imagenet_sha256": imagenet_sha,
        "sources": {str(p.relative_to(ROOT)): fast.archive.sha256(p) for p in sources},
    })
    cmd = [sys.executable, "-u", "-B", str(Path(__file__).resolve()),
           "--output", str(args.output), "--device", args.device,
           "--ram-gib", str(args.ram_gib), "--ram-cache" if args.ram_cache else "--no-ram-cache"]
    for fold in folds:
        print(f"[Fold {fold}] starting an isolated UniConvNet-T training process", flush=True)
        subprocess.run([*cmd, "--worker-fold", str(fold)], cwd=ROOT, check=True)
    results = [fast.archive.read_json(args.output / f"mil_fold_{fold}/fold_{fold}/test_metrics.json")
               for fold in folds]
    aucs = [float(r["auc"]) for r in results]
    summary = {"variant": VARIANT, "fold_count": len(folds), "folds": results,
               "test_auc_mean": mean(aucs), "test_auc_std": stdev(aucs) if len(aucs) > 1 else None}
    fast.archive.write_json(args.output / "summary.json", summary)
    if len(folds) == 5:
        print(f"[five folds] UniConvNet-T Test AUC {mean(aucs):.6f} +/- {stdev(aucs):.6f}", flush=True)


if __name__ == "__main__":
    main()
