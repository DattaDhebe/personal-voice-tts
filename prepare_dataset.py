from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare LJSpeech-style train/validation metadata files from the processed dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("processed_dataset"),
        help="Directory containing metadata.csv and wavs/.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("processed_dataset/metadata.csv"),
        help="Input metadata file in path|text|normalized_text format.",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=Path("processed_dataset/metadata_train.csv"),
        help="Output train metadata file in LJSpeech format.",
    )
    parser.add_argument(
        "--val-out",
        type=Path,
        default=Path("processed_dataset/metadata_val.csv"),
        help="Output validation metadata file in LJSpeech format.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.02,
        help="Fraction of samples to place in validation set.",
    )
    parser.add_argument(
        "--min-val",
        type=int,
        default=24,
        help="Minimum number of validation samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting.",
    )
    return parser.parse_args()


def read_rows(metadata_path: Path, dataset_dir: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="|")
        for line_no, row in enumerate(reader, start=1):
            if len(row) != 3:
                raise ValueError(f"{metadata_path}:{line_no} expected 3 columns, found {len(row)}")
            rel_path, raw_text, normalized_text = row
            wav_path = dataset_dir / rel_path
            if not wav_path.exists():
                raise FileNotFoundError(f"Missing wav for line {line_no}: {wav_path}")
            clip_id = Path(rel_path).stem
            rows.append((clip_id, raw_text.strip(), normalized_text.strip()))
    if not rows:
        raise ValueError(f"No usable rows found in {metadata_path}")
    return rows


def write_rows(output_path: Path, rows: list[tuple[str, str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|", lineterminator="\n")
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    rows = read_rows(args.metadata.resolve(), dataset_dir)

    indices = list(range(len(rows)))
    rng = random.Random(args.seed)
    rng.shuffle(indices)

    val_size = max(args.min_val, int(len(rows) * args.val_ratio))
    val_size = min(val_size, max(1, len(rows) - 1))
    val_indices = set(indices[:val_size])

    train_rows = [rows[i] for i in range(len(rows)) if i not in val_indices]
    val_rows = [rows[i] for i in range(len(rows)) if i in val_indices]

    write_rows(args.train_out.resolve(), train_rows)
    write_rows(args.val_out.resolve(), val_rows)

    print(f"Prepared {len(train_rows)} training rows -> {args.train_out}")
    print(f"Prepared {len(val_rows)} validation rows -> {args.val_out}")


if __name__ == "__main__":
    main()
