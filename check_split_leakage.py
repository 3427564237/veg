import argparse
import hashlib
import os
from collections import defaultdict

import cv2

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


def dhash64_bgr(img_bgr) -> int:
    # Difference hash (dHash): resize to 9x8 grayscale, compare adjacent pixels.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    # pack to 64-bit int
    bits = diff.flatten().astype("uint8")
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return int(value)


def split_and_class(dataset_root: str, path: str):
    rel = os.path.relpath(path, dataset_root)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) < 3:
        return None, None
    split = parts[0]
    cls = parts[1]
    return split, cls


def main():
    parser = argparse.ArgumentParser(
        description="Check leakage across dataset_64x64 splits via exact hash + perceptual hash."
    )
    parser.add_argument(
        "--dataset-root",
        default="dataset_64x64",
        help="Dataset root with train/val/test subfolders (default: dataset_64x64)",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=5,
        help="Max example file paths to print per leakage group",
    )
    parser.add_argument(
        "--phash-only",
        action="store_true",
        help="Skip SHA1 and only compute perceptual hash (faster, less strict)",
    )
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    # quick sanity: require split dirs
    for s in SPLITS:
        if not os.path.isdir(os.path.join(dataset_root, s)):
            raise SystemExit(f"Missing split dir: {os.path.join(dataset_root, s)}")

    records = []
    unreadable = 0

    for path in iter_image_files(dataset_root):
        split, cls = split_and_class(dataset_root, path)
        if split not in SPLITS or cls is None:
            continue

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            unreadable += 1
            continue

        dh = dhash64_bgr(img)
        sh = None
        if not args.phash_only:
            sh = sha1_file(path)

        records.append(
            {
                "path": path,
                "rel": os.path.relpath(path, dataset_root).replace("\\", "/"),
                "split": split,
                "class": cls,
                "sha1": sh,
                "dhash": dh,
            }
        )

    print(f"Scanned: {len(records)} images under {dataset_root}")
    if unreadable:
        print(f"Unreadable images (cv2.imread failed): {unreadable}")

    # 1) Exact duplicates across splits (SHA1)
    if not args.phash_only:
        sha_groups = defaultdict(list)
        for r in records:
            sha_groups[r["sha1"]].append(r)

        exact_cross = []
        for sha, group in sha_groups.items():
            if len(group) < 2:
                continue
            splits = {g["split"] for g in group}
            if len(splits) >= 2:
                exact_cross.append((sha, group))

        print("\n=== Exact duplicates across splits (SHA1) ===")
        if not exact_cross:
            print("None ✅")
        else:
            print(f"Found {len(exact_cross)} SHA1 groups crossing splits ❌")
            for sha, group in exact_cross[: args.max_examples]:
                splits = sorted({g["split"] for g in group})
                print(f"- sha1={sha} splits={splits} count={len(group)}")
                for g in group[: args.max_examples]:
                    print(f"  - {g['rel']}")

    # 2) Perceptual duplicates across splits (dHash)
    dh_groups = defaultdict(list)
    for r in records:
        dh_groups[r["dhash"]].append(r)

    phash_cross = []
    for dh, group in dh_groups.items():
        if len(group) < 2:
            continue
        splits = {g["split"] for g in group}
        if len(splits) >= 2:
            phash_cross.append((dh, group))

    print("\n=== Perceptual duplicates across splits (dHash) ===")
    if not phash_cross:
        print("None ✅")
    else:
        print(f"Found {len(phash_cross)} dHash groups crossing splits ⚠️")
        # sort by group size desc
        phash_cross.sort(key=lambda x: len(x[1]), reverse=True)
        for dh, group in phash_cross[: args.max_examples]:
            splits = sorted({g["split"] for g in group})
            classes = sorted({g["class"] for g in group})
            print(f"- dhash=0x{dh:016x} splits={splits} classes={classes} count={len(group)}")
            for g in group[: args.max_examples]:
                print(f"  - {g['rel']}")

    # Summary by split/class
    by_split_class = defaultdict(int)
    for r in records:
        by_split_class[(r["split"], r["class"]) ] += 1
    print("\n=== Counts ===")
    for split in SPLITS:
        classes = sorted({c for (s, c) in by_split_class.keys() if s == split})
        total = sum(by_split_class[(split, c)] for c in classes)
        print(f"{split}: total={total} classes={len(classes)}")


if __name__ == "__main__":
    main()
