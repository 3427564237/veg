import argparse
import hashlib
import os
import shutil
from collections import defaultdict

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


def main():
    p = argparse.ArgumentParser(
        description="Remove exact SHA1 leakage between VAL and TEST by moving VAL copies."  # noqa: E501
    )
    p.add_argument(
        "--dataset-root",
        default="dataset_64x64",
        help="Dataset root with val/ and test/.",
    )
    p.add_argument(
        "--quarantine-root",
        default="leakage_quarantine_val",
        help="Where to move removed val files.",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    val_root = os.path.join(dataset_root, "val")
    test_root = os.path.join(dataset_root, "test")
    if not os.path.isdir(val_root) or not os.path.isdir(test_root):
        raise SystemExit("Need dataset_64x64/val and dataset_64x64/test")

    sha_to_val = defaultdict(list)
    sha_to_test = defaultdict(list)

    for path in iter_image_files(val_root):
        sha_to_val[sha1_file(path)].append(path)
    for path in iter_image_files(test_root):
        sha_to_test[sha1_file(path)].append(path)

    overlap = sorted(set(sha_to_val.keys()) & set(sha_to_test.keys()))
    if not overlap:
        print("No exact VAL<->TEST SHA1 overlaps ✅")
        return

    to_move = []
    for sha in overlap:
        for v in sha_to_val[sha]:
            to_move.append((sha, v))

    print(f"Found {len(overlap)} SHA1 groups overlapping; moving {len(to_move)} VAL files ❌")

    quarantine_root = os.path.abspath(args.quarantine_root)
    moved = 0
    for sha, src in to_move:
        rel = os.path.relpath(src, dataset_root).replace("\\", "/")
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
