"""Refresh this source archive from the project code and pinned upstream Git blobs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess

UPSTREAM_COMMIT = "5d66e8954a9f4836856f2fb596b8e9358d87b2ad"
PROJECT_FILES = (
    "multiscale_sharpen_less_uniconvnet_model.py",
    "multiscale_sharpen_less_uniconvnet_train.py",
    "verify_uniconvnet_t.py",
    "launch_sharpen_less_uniconvnet_5fold.sh",
)
GENERATED_PARTS = {"__pycache__", "build"}
GENERATED_SUFFIXES = {".pyc", ".pyo", ".so", ".o", ".obj", ".a", ".dll", ".pyd", ".lib"}


def git_bytes(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-code", type=Path, required=True)
    parser.add_argument("--upstream-repo", type=Path, required=True)
    args = parser.parse_args()
    archive = Path(__file__).resolve().parent
    code = args.project_code.resolve()
    upstream = args.upstream_repo.resolve()

    git_bytes(upstream, "cat-file", "-e", f"{UPSTREAM_COMMIT}^{{commit}}")
    for name in PROJECT_FILES:
        source = code / name
        if not source.is_file():
            raise FileNotFoundError(source)
        (archive / name).write_bytes(source.read_bytes())

    def copy_blob(source_path: str, destination: Path) -> None:
        blob = git_bytes(upstream, "show", f"{UPSTREAM_COMMIT}:{source_path}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(blob)

    copy_blob("models_N0-XL/UniConvNet.py", archive / "UniConvNet.py")
    copy_blob("INSTALL.md", archive / "UNICONVNET_OFFICIAL_INSTALL.md")
    copy_blob("LICENSE", archive / "UNICONVNET_OFFICIAL_LICENSE")

    tree = git_bytes(upstream, "ls-tree", "-r", "-z", UPSTREAM_COMMIT, "--", "ops_dcnv3")
    upstream_paths = set()
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, object_type, object_id = metadata.decode("ascii").split()
        relative = Path(raw_path[len(b"ops_dcnv3/"):].decode("utf-8"))
        if "__pycache__" in relative.parts or relative.suffix in GENERATED_SUFFIXES:
            continue
        upstream_paths.add(relative.as_posix())
        content = git_bytes(upstream, "cat-file", "blob", object_id)
        if b"\0" in content:
            raise ValueError(f"Unexpected generated/binary upstream file: {relative}")
        target = archive / "ops_dcnv3" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    archived_paths = {
        p.relative_to(archive / "ops_dcnv3").as_posix()
        for p in (archive / "ops_dcnv3").rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and not any(part in GENERATED_PARTS or part.endswith(".egg-info") for part in p.parts)
        and p.suffix not in GENERATED_SUFFIXES
    }
    if archived_paths != upstream_paths:
        raise RuntimeError(
            f"ops_dcnv3 file set differs from pinned upstream: "
            f"missing={sorted(upstream_paths - archived_paths)}, "
            f"extra={sorted(archived_paths - upstream_paths)}"
        )

    records = []
    for path in sorted(archive.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        relative = path.relative_to(archive)
        if any(part in GENERATED_PARTS or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.suffix in GENERATED_SUFFIXES:
            continue
        content = path.read_bytes()
        if b"\0" in content:
            raise ValueError(f"Refusing to include a binary artifact: {relative}")
        records.append(f"{hashlib.sha256(content).hexdigest()}  {relative.as_posix()}")
    (archive / "SHA256SUMS.txt").write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"Archived {len(upstream_paths)} upstream operator files from {UPSTREAM_COMMIT}")
    print(f"Wrote {len(records)} text-file hashes to SHA256SUMS.txt")


if __name__ == "__main__":
    main()
