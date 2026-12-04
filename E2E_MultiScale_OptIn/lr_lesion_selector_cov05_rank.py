"""CAMELYON16 LR selector: coverage >=5%, ignore partial lesions, hard-negative ranking.
Independent entry derived from the original lr_lesion_selector.py.
Checkpoint/cache format stays compatible with the original downstream reader.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, pil_to_tensor


LR_SIDE = 512
HR_SIDE = 8192
PATCH_SIZE = 256
SCALE = HR_SIDE // LR_SIDE
GRID = HR_SIDE // PATCH_SIZE
K = 4
FORMAT = "lr-lesion-top4-v1"
DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "data_protocols/camil_5fold_seed123_sourcestrat"
TUMOR_GROUPS = {"_0", "_1", "tumor", "metastases"}
EXCLUSION_GROUPS = {"_2", "exclusion"}


@dataclass(frozen=True)
class Region:
    slide_id: str
    lr_path: Path
    hr_path: Path
    x: int
    y: int
    hr_downsample: float


def manifest_regions(samples, provenance):
    """Join each verified LR/HR pair to its Level 0 origin and native pyramid."""
    by_pair = {}
    for source in ("official_train", "official_test"):
        manifest = provenance[f"{source}_manifest"]
        root = Path(manifest["data_root"])
        report_path = Path(provenance[f"{source}_verification"]["path"])
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        downsamples = {entry["slide_id"]: entry["level_downsamples"]
                       for entry in report["slides"] if entry["pairs"]}
        with Path(manifest["path"]).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                slide_id = row["slide_id"]
                pyramid = downsamples[slide_id]
                hr_ds = pyramid[int(row["hr_level"])]
                lr_ds = pyramid[int(row["lr_level"])]
                if hr_ds <= 0 or lr_ds != hr_ds * SCALE or int(row["scale"]) != SCALE:
                    raise ValueError(f"Invalid paired pyramid scale for {slide_id}")
                lr_path = root / row["lr_path"]
                hr_path = root / row["hr_path"]
                by_pair[slide_id, lr_path, hr_path] = Region(
                    slide_id, lr_path, hr_path, int(row["x"]), int(row["y"]), hr_ds)
    return [by_pair[slide_id, Path(lr), Path(hr)]
            for slide_id, sample in samples.items()
            for lr, hr in zip(sample["lr_paths"], sample["hr_paths"], strict=True)]


def annotation_payloads(paths, wanted):
    """Read only XMLs whose slide IDs belong to the current training set."""
    for path in paths:
        if path.suffix.lower() == ".zip" and path.is_file():
            with ZipFile(path) as archive:
                for item in archive.infolist():
                    member = Path(item.filename)
                    if member.suffix.lower() == ".xml" and member.stem.lower() in wanted:
                        yield wanted[member.stem.lower()], archive.read(item)
        else:
            if not (path.is_dir() or path.is_file() and path.suffix.lower() == ".xml"):
                raise ValueError(f"Expected an XML file, directory or ZIP archive: {path}")
            for entry in path.rglob("*") if path.is_dir() else (path,):
                if entry.suffix.lower() == ".xml" and entry.stem.lower() in wanted and entry.is_file():
                    yield wanted[entry.stem.lower()], entry.read_bytes()


def tumor_geometry(payload, slide_id):
    import shapely

    root = ET.fromstring(payload)
    positive, excluded = [], []
    for annotation in root.findall("./Annotations/Annotation"):
        kind = annotation.get("Type", "").strip().lower()
        # CAMELYON XMLs can include ASAP point markers with no polygon area.
        if kind == "dot":
            continue
        group = annotation.get("PartOfGroup", "").strip().lower()
        if group not in TUMOR_GROUPS | EXCLUSION_GROUPS:
            raise ValueError(f"Unexpected CAMELYON XML group {group!r} for {slide_id}")
        coordinates = annotation.findall("./Coordinates/Coordinate")
        points = [(float(p.attrib["X"]), float(p.attrib["Y"]))
                  for p in sorted(coordinates, key=lambda p: int(p.attrib["Order"]))]
        name = annotation.get("Name", "")
        finite = np.isfinite(points).all()
        if not finite or (len(points) < 3 and kind not in ("", "polygon")):
            raise ValueError(f"Invalid CAMELYON XML polygon for {slide_id}: {name!r}, "
                             f"type={kind!r}, vertices={len(points)}, finite={finite}")
        if len(points) < 3:
            print(f"[selector XML] {slide_id}: skipped polygon {name!r} "
                  f"with {len(points)} vertices", flush=True)
            continue
        polygon = shapely.make_valid(shapely.Polygon(points))
        (positive if group in TUMOR_GROUPS else excluded).append(polygon)
    return shapely.union_all(positive).difference(shapely.union_all(excluded))


def read_training_lesions(paths, positive_ids):
    wanted = {slide_id.lower(): slide_id for slide_id in positive_ids}
    lesions, hashes = {}, {}
    for slide_id, payload in annotation_payloads(paths, wanted):
        digest = hashlib.sha256(payload).hexdigest()
        if slide_id in hashes:
            if hashes[slide_id] != digest:
                raise ValueError(f"Conflicting XML files for {slide_id}")
            continue
        hashes[slide_id] = digest
        geometry = tumor_geometry(payload, slide_id)
        if geometry.area > 0:
            lesions[slide_id] = geometry
        if len(hashes) % 10 == 0:
            print(f"[selector startup] Read {len(hashes)}/{len(positive_ids)} training XMLs", flush=True)
    return lesions, hashes


def lesion_grid(region, lesion):
    import shapely

    step = PATCH_SIZE * region.hr_downsample
    side = GRID * step
    inside = lesion.intersection(shapely.box(region.x, region.y, region.x + side, region.y + side))
    if inside.area == 0:
        return np.zeros((GRID, GRID), dtype=np.float32)
    # Axis 0 is the row (Y), axis 1 is the column (X). XML coordinates are Level 0.
    offsets = np.arange(GRID) * step
    x, y = region.x + offsets[None, :], region.y + offsets[:, None]
    cells = shapely.box(x, y, x + step, y + step)
    return np.clip(shapely.area(shapely.intersection(cells, inside)) / (step * step), 0.0, 1.0).astype(np.float32)


def training_targets(regions, train_ids, positive_ids, lesions):
    selected, labels = [], []
    for region in regions:
        if region.slide_id not in train_ids:
            continue
        if region.slide_id in positive_ids:
            if region.slide_id not in lesions:
                continue
            label = lesion_grid(region, lesions[region.slide_id])
        else:
            label = np.zeros((GRID, GRID), dtype=np.float32)
        selected.append(region)
        labels.append(label)
        if len(selected) % 250 == 0:
            print(f"[selector startup] Built grid labels for {len(selected)} Regions", flush=True)
    if not labels:
        raise ValueError("No annotated-positive or known-negative training Regions")
    return selected, torch.from_numpy(np.stack(labels)).unsqueeze(1)


def selector_split(regions, targets, samples):
    """Reserve 20% of the outer training groups for selector validation."""
    groups = {}
    for index, region in enumerate(regions):
        groups.setdefault(samples[region.slide_id]["group_id"], []).append(index)
    has_lesion = (targets > 0).flatten(1).any(dim=1).tolist()
    lesion_groups, other_groups = [], []
    for group, indices in sorted(groups.items()):
        (lesion_groups if any(has_lesion[i] for i in indices) else other_groups).append(group)
    if len(lesion_groups) < 2:
        raise ValueError("Selector train and validation need at least two training groups with lesion-bearing Regions")
    rng = random.Random(1)
    val_groups = set()
    for stratum in (lesion_groups, other_groups):
        rng.shuffle(stratum)
        if len(stratum) > 1:
            count = min(len(stratum) - 1, max(1, round(0.2 * len(stratum))))
            val_groups.update(stratum[:count])
    train_indices, val_indices = [], []
    for group, indices in groups.items():
        (val_indices if group in val_groups else train_indices).extend(indices)
    return train_indices, val_indices


class LRRegions(Dataset):
    def __init__(self, regions):
        self.regions = regions

    def __len__(self):
        return len(self.regions)

    def __getitem__(self, index):
        path = self.regions[index].lr_path
        with Image.open(path) as image:
            if image.size != (LR_SIDE, LR_SIDE):
                raise ValueError(f"Expected a native 512x512 LR image: {path}")
            rgb = pil_to_tensor(image.convert("RGB")).float().div_(255)
        return index, normalize(rgb, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def selector_model(*, pretrained):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                         model.layer1, model.layer2, model.layer3, nn.Conv2d(256, 1, 1))


def make_labels(coverage, threshold=0.05):
    """0 = no lesion, -1 = partial lesion below threshold, 1 = positive."""
    return torch.where(coverage >= threshold, torch.ones_like(coverage),
                       torch.where(coverage > 0, -torch.ones_like(coverage),
                                   torch.zeros_like(coverage)))


def masked_bce(logits, labels, pos_weight):
    valid = labels != -1
    if not valid.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[valid], labels[valid],
                                               pos_weight=pos_weight)


def ranking_loss(logits, labels, margin=0.5, k=4):
    """Within each Region, compare highest scoring positives and hard negatives."""
    losses = []
    for s, y in zip(logits.flatten(1), labels.flatten(1), strict=True):
        p, n = s[y == 1], s[y == 0]
        if p.numel() == 0 or n.numel() == 0:
            continue
        p = p.topk(min(k, p.numel())).values
        n = n.topk(min(k, n.numel())).values
        losses.append(F.relu(margin + n[None, :] - p[:, None]).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def label_stats(coverage, labels, indices):
    c, y = coverage[indices], labels[indices]
    flat_c, flat_y = c.flatten(1), y.flatten(1)
    any_lesion = (flat_c > 0).any(1)
    has_positive = (flat_y == 1).any(1)
    return dict(regions=len(indices), positive_cells=int((y == 1).sum()),
                negative_cells=int((y == 0).sum()), ignored_cells=int((y == -1).sum()),
                lesion_regions=int(any_lesion.sum()), positive_regions=int(has_positive.sum()),
                small_only_regions=int((any_lesion & ~has_positive).sum()))


def load_reference(path, fold, provenance, xml_hashes, selected, train_indices, val_indices):
    ref = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(format=FORMAT, fold=fold, data_hashes=data_hashes(provenance),
                    xml_sha256=xml_hashes,
                    train_slide_ids=sorted({selected[i].slide_id for i in train_indices}),
                    val_slide_ids=sorted({selected[i].slide_id for i in val_indices}))
    for name, value in expected.items():
        if ref.get(name) != value:
            raise ValueError(f"Original selector reference mismatch: fold={fold}, field={name}")
    return ref


@torch.inference_mode()
def validate_selector(model, batches, coverage, labels, pos_weight, device):
    model.eval()
    bce_sum, valid_cells, seen = 0.0, 0, 0
    hits = [0, 0, 0]
    eligible = [0, 0, 0]
    coverage_sum, lesion_coverage_sum, lesion_regions = 0.0, 0.0, 0
    for indices, images in batches:
        logits = model(images.to(device))
        target = labels[indices].to(device)
        c = coverage[indices].to(device).flatten(1)
        choices, _ = top_four(logits)
        picked = c.gather(1, choices)
        valid = target != -1
        if valid.any():
            bce_sum += F.binary_cross_entropy_with_logits(
                logits[valid], target[valid], pos_weight=pos_weight, reduction="sum").item()
            valid_cells += int(valid.sum())
        for j, threshold in enumerate((0.0, 0.05, 0.10)):
            full_mask = c > 0 if j == 0 else c >= threshold
            picked_mask = picked > 0 if j == 0 else picked >= threshold
            eligible[j] += int(full_mask.any(1).sum())
            hits[j] += int(picked_mask.any(1).sum())
        lesion = (c > 0).any(1)
        coverage_sum += picked.sum().item()
        lesion_coverage_sum += picked[lesion].sum().item()
        lesion_regions += int(lesion.sum())
        seen += len(indices)
    if not eligible[0] or not valid_cells:
        raise ValueError("Validation must contain lesion Regions and valid BCE cells")
    result = dict(val_loss=bce_sum / valid_cells,
                  mean_coverage_at_4=coverage_sum / (K * seen),
                  lesion_mean_coverage_at_4=lesion_coverage_sum / (K * lesion_regions))
    for name, h, n in zip(("any", "05", "10"), hits, eligible, strict=True):
        result[f"hits_{name}"] = h
        result[f"eligible_{name}"] = n
        result[f"hit_at_4_{name}"] = h / n if n else None
    return result


def metric_text(m):
    parts = []
    for name in ("any", "05", "10"):
        h, n = m[f"hits_{name}"], m[f"eligible_{name}"]
        parts.append(f"Hit@4-{name}={h}/{n} ({h/n:.2%})" if n else f"Hit@4-{name}=N/A")
    return " ".join(parts) + f" lesion_mean_coverage@4={m['lesion_mean_coverage_at_4']:.2%}"


def train_selector(args, regions, samples, protocol, provenance):
    train_ids = set(protocol.folds[args.fold]["train"])
    positives = {slide_id for slide_id in train_ids if samples[slide_id]["label"] == 1}
    print(f"[selector startup] Reading XMLs for {len(positives)} training-positive WSIs", flush=True)
    lesions, xml_hashes = read_training_lesions(args.annotations, positives)
    print(f"[selector startup] Building coverage maps for fold {args.fold} ({len(lesions)} usable XMLs)", flush=True)
    selected, coverage = training_targets(regions, train_ids, positives, lesions)
    # Preserve original split: stratify using ANY lesion, before assigning Ignore.
    train_indices, val_indices = selector_split(selected, coverage, samples)
    if not args.reference.is_file():
        raise FileNotFoundError(args.reference)
    ref = load_reference(args.reference, args.fold, provenance, xml_hashes,
                         selected, train_indices, val_indices)
    if args.lr is not None and args.lr != ref["lr"]:
        raise ValueError("LR differs from original reference")
    if args.batch_size != ref["batch_size"]:
        raise ValueError("Batch size differs from original reference")
    args.lr = ref["lr"]
    labels = make_labels(coverage, args.coverage_threshold)
    stats = {"train": label_stats(coverage, labels, train_indices),
             "val": label_stats(coverage, labels, val_indices)}
    print(f"[selector labels] {json.dumps(stats)}", flush=True)
    pc, nc = stats["train"]["positive_cells"], stats["train"]["negative_cells"]
    if not pc or not nc:
        raise ValueError("Need valid positive and negative training cells after thresholding")
    pos_weight = torch.tensor(nc / pc, device=args.device, dtype=torch.float32)
    print(f"[selector setup] fold={args.fold} lr={args.lr} batch={args.batch_size} "
          f"pos_weight={pos_weight.item():.6f} threshold={args.coverage_threshold} "
          f"rank_weight={args.rank_weight} margin={args.margin} rank_k={args.rank_k}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    recipe = dict(coverage_threshold=args.coverage_threshold, ignore_label=-1,
                  rank_weight=args.rank_weight, margin=args.margin, rank_k=args.rank_k,
                  epochs=args.epochs, patience=args.patience, seed=1,
                  checkpoint_selection="hit_at_4_any_then_masked_val_bce",
                  small_only_policy="ignore_partial_cells_no_fallback")
    dataset = LRRegions(selected)
    train_batches = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    val_batches = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size)
    # Compare old and new on exactly the same inner validation Region set.
    old = selector_model(pretrained=False)
    old.load_state_dict(ref["state_dict"], strict=True)
    old.to(args.device)
    original_metrics = validate_selector(old, val_batches, coverage, labels, pos_weight, args.device)
    print(f"[reference] stored Hit@4={ref['val_hit_at_4']:.2%}; {metric_text(original_metrics)}", flush=True)
    if abs(original_metrics["hit_at_4_any"] - ref["val_hit_at_4"]) > 1e-8:
        raise ValueError("Original reference Hit@4 does not reproduce; check data/split/weights")
    del old, ref
    torch.manual_seed(1)
    model = selector_model(pretrained=True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    checkpoint_metadata = dict(format=FORMAT, fold=args.fold, data_hashes=data_hashes(provenance),
        xml_sha256=xml_hashes, train_slide_ids=sorted({selected[i].slide_id for i in train_indices}),
        val_slide_ids=sorted({selected[i].slide_id for i in val_indices}),
        batch_size=args.batch_size, lr=args.lr, selector_recipe=recipe,
        original_selector_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest())
    (args.output / "setup.json").write_text(json.dumps(dict(recipe=recipe, stats=stats,
        reference=str(args.reference), reference_metrics=original_metrics,
        lr=args.lr, batch_size=args.batch_size, pos_weight=pos_weight.item()), indent=2))
    best_metric, best_epoch, best_metrics = None, 0, None
    with (args.output / "history.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = bce_sum = rank_sum = 0.0
            seen = 0
            for indices, images in train_batches:
                target = labels[indices].to(args.device)
                if not (target != -1).any():
                    continue
                optimizer.zero_grad(set_to_none=True)
                logits = model(images.to(args.device))
                bce = masked_bce(logits, target, pos_weight)
                rank = ranking_loss(logits, target, args.margin, args.rank_k) if args.rank_weight else logits.sum() * 0.0
                loss = bce + args.rank_weight * rank
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite selector loss in epoch {epoch}")
                loss.backward()
                optimizer.step()
                n = len(indices)
                loss_sum += loss.item() * n
                bce_sum += bce.item() * n
                rank_sum += rank.item() * n
                seen += n
            if not seen:
                raise ValueError("No valid training batches")
            m = validate_selector(model, val_batches, coverage, labels, pos_weight, args.device)
            row = dict(epoch=epoch, train_loss=loss_sum / seen, train_bce=bce_sum / seen,
                       train_rank=rank_sum / seen, **m)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f"[selector train] epoch={epoch}/{args.epochs} train_loss={row['train_loss']:.6f} "
                  f"bce={row['train_bce']:.6f} rank={row['train_rank']:.6f} "
                  f"val_loss={m['val_loss']:.6f} {metric_text(m)}", flush=True)
            # Original primary metric, same eligible Regions. Val BCE tie-break now masked.
            metric = (m["hits_any"], -m["val_loss"])
            if best_metric is None or metric > best_metric:
                best_metric, best_epoch, best_metrics = metric, epoch, m
                checkpoint = dict(checkpoint_metadata, best_epoch=epoch,
                    val_hit_at_4=m["hit_at_4_any"], val_loss=m["val_loss"],
                    validation_metrics=m, state_dict=model.state_dict())
                temporary = args.output / "selector.pt.part"
                torch.save(checkpoint, temporary)
                temporary.replace(args.output / "selector.pt")
            if epoch - best_epoch >= args.patience:
                print(f"[selector train] early stop at epoch={epoch}, best_epoch={best_epoch}", flush=True)
                break
    result = dict(fold=args.fold, best_epoch=best_epoch, original=original_metrics,
                  improved=best_metrics, recipe=recipe, stats=stats)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"[selector best] fold={args.fold} epoch={best_epoch} {metric_text(best_metrics)} "
          f"delta_any={(best_metrics['hit_at_4_any']-original_metrics['hit_at_4_any'])*100:+.2f} pp", flush=True)


def top_four(logits):
    # Stable ties use row-major grid order. The four cells are disjoint.
    scores = logits.flatten(1)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite selector scores")
    indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :K]
    return indices, scores.gather(1, indices)


def write_region_tiles(region, indices, scores, patches, key):
    records = []
    with Image.open(region.hr_path) as image:
        if image.size != (HR_SIDE, HR_SIDE):
            raise ValueError(f"Expected a native 8192x8192 HR image: {region.hr_path}")
        for rank, (index, score) in enumerate(zip(indices, scores, strict=True)):
            row, col = divmod(index, GRID)
            top, left = row * PATCH_SIZE, col * PATCH_SIZE
            filename = f"{key}_{rank}.png"
            image.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE)).convert("RGB").save(
                patches / filename, format="PNG")
            downsample = region.hr_downsample
            records.append({"filename": filename, "box": [top, left, PATCH_SIZE, PATCH_SIZE],
                            "box_level0": [region.y + top * downsample, region.x + left * downsample,
                                           PATCH_SIZE * downsample, PATCH_SIZE * downsample],
                            "logit": score})
    return records


def data_hashes(provenance):
    return {key: record["sha256"] for key, record in provenance.items() if "sha256" in record}


def build_cache(args, regions, samples, provenance):
    from .multiscale_data import _fingerprint, cache_key

    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    if (checkpoint["format"] != FORMAT or checkpoint["fold"] != args.fold
            or checkpoint["data_hashes"] != data_hashes(provenance)):
        raise ValueError("Selector checkpoint does not match this fold and data protocol")
    model = selector_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()
    args.cache_dir.mkdir(parents=True, exist_ok=False)
    patches = args.cache_dir / "patches"
    patches.mkdir()
    entries = {}
    batches = DataLoader(LRRegions(regions), batch_size=args.batch_size)
    with torch.inference_mode():
        for batch, (region_indices, images) in enumerate(batches, start=1):
            indices, scores = top_four(model(images.to(args.device)).cpu())
            for n, tile_ids, values in zip(region_indices.tolist(), indices.tolist(), scores.tolist(), strict=True):
                region = regions[n]
                key = cache_key(region.hr_path)
                entries[key] = write_region_tiles(region, tile_ids, values, patches, key)
            if batch % 10 == 0 or batch == len(batches):
                print(f"[selector cache] {len(entries)}/{len(regions)} Regions", flush=True)
    index = {"version": FORMAT, "fingerprint": _fingerprint(samples, PATCH_SIZE, SCALE, K),
             "patch_size": PATCH_SIZE, "scale": SCALE, "k": K, "num_regions": len(entries), "regions": entries,
             "selector_fold": args.fold, "selector_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
             "hr_patch_selection": FORMAT}
    temporary = args.cache_dir / "index.json.part"
    temporary.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    temporary.replace(args.cache_dir / "index.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train on the selected fold's training XMLs")
    cache = commands.add_parser("build-cache", help="Select and crop the top four HR tiles from LR scores")
    for command in (train, cache):
        command.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL)
        command.add_argument("--fold", type=int, choices=range(5), required=True)
        command.add_argument("--batch-size", type=int, default=16, help="LR512 Regions per batch")
        command.add_argument("--device", default="cuda:0")
    train.add_argument("--annotations", type=Path, nargs="+", required=True, help="XML files, directories or ZIPs")
    train.add_argument("--epochs", type=int, default=20, help="Maximum epochs")
    train.add_argument("--patience", type=int, default=4, help="Stop after this many epochs without validation improvement")
    train.add_argument("--lr", type=float, default=None, help="Default: original checkpoint LR")
    train.add_argument("--reference", type=Path, required=True, help="Original fold selector.pt")
    train.add_argument("--coverage-threshold", type=float, default=0.05)
    train.add_argument("--rank-weight", type=float, default=0.1)
    train.add_argument("--margin", type=float, default=0.5)
    train.add_argument("--rank-k", type=int, default=4)
    train.add_argument("--output", type=Path, required=True, help="New directory for selector.pt")
    cache.add_argument("--checkpoint", type=Path, required=True)
    cache.add_argument("--cache-dir", type=Path, required=True, help="New directory for the HR pixel cache")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "train":
        if (min(args.epochs, args.patience, args.rank_k) < 1
                or (args.lr is not None and not 0 < args.lr < float("inf"))
                or not 0 < args.coverage_threshold <= 1
                or not 0 <= args.rank_weight < float("inf")
                or not 0 <= args.margin < float("inf")):
            parser.error("Invalid selector training hyperparameters")

    import camil_data

    print(f"[selector startup] Reading Seed123 protocol for fold {args.fold}", flush=True)
    protocol = camil_data.read_camil_protocol(args.protocol_dir)
    require_hr = args.command == "build-cache"
    sizes = "LR and HR" if require_hr else "LR"
    print(f"[selector startup] Checking {sizes} image headers for {len(protocol.slides)} WSIs", flush=True)
    samples, provenance = camil_data.load_camil_samples(protocol, require_hr=require_hr)
    print("[selector startup] Pairing Region paths and native pyramid coordinates", flush=True)
    regions = manifest_regions(samples, provenance)
    if args.command == "train":
        train_selector(args, regions, samples, protocol, provenance)
    else:
        build_cache(args, regions, samples, provenance)


if __name__ == "__main__":
    main()
