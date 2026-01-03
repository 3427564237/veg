import argparse
import hashlib
import os
import shutil
from collections import defaultdict

SPLITS = ("train", "val", "test")
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png")


def iter_image_files(root: str):
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(SUPPORTED_EXTS):
                yield os.path.join(dirpath, fn)


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_and_class(dataset_root: str, path: str):
    rel = os.path.relpath(path, dataset_root)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) < 3:
        return None, None
    split = parts[0]
    cls = parts[1]
    return split, cls


def main():
    p = argparse.ArgumentParser(
        description="Remove exact SHA1 leaks by moving TRAIN files that duplicate VAL/TEST."  # noqa: E501
    )
    p.add_argument(
        "--dataset-root",
        default="dataset_64x64",
        help="Dataset root with train/val/test.",
    )
    p.add_argument(
        "--quarantine-root",
        default="leakage_quarantine",
        help="Where to move removed train files (created under workspace).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print what would be moved.",
    )
    args = p.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    quarantine_root = os.path.abspath(args.quarantine_root)

    records = []
    for path in iter_image_files(dataset_root):
        split, cls = split_and_class(dataset_root, path)
        if split not in SPLITS or cls is None:
            continue
        records.append(
            {
                "path": path,
                "rel": os.path.relpath(path, dataset_root).replace("\\", "/"),
                "split": split,
                "class": cls,
                "sha1": sha1_file(path),
            }
        )

    sha_groups = defaultdict(list)
    for r in records:
        sha_groups[r["sha1"]].append(r)

    to_move = []
    for sha, group in sha_groups.items():
        if len(group) < 2:
            continue
        splits = {g["split"] for g in group}
        if "train" not in splits:
            continue
        if not ("val" in splits or "test" in splits):
            continue
        # only move TRAIN copies
        for g in group:
            if g["split"] == "train":
                to_move.append((sha, g))

    if not to_move:
        print("No SHA1 train leaks found ✅")
        return

    print(f"Found {len(to_move)} TRAIN files to move (exact duplicates of val/test) ❌")

    moved = 0
    for sha, g in to_move:
        src = g["path"]
        rel = g["rel"]
        dst = os.path.join(quarantine_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if args.dry_run:
            print(f"DRY: move {rel} -> {os.path.relpath(dst)} sha1={sha}")
            continue
        shutil.move(src, dst)
        moved += 1

    print(f"Moved {moved} files into {quarantine_root}")


if __name__ == "__main__":
    main()
