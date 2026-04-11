from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a cleaned metadata file for single-speaker VITS training."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("processed_dataset"),
        help="Dataset root containing wav files referenced by the metadata.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("processed_dataset/metadata.csv"),
        help="Source metadata file in path|text|normalized_text format.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("processed_dataset/metadata_clean.csv"),
        help="Output cleaned metadata file.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("processed_dataset/cleaning_report.json"),
        help="JSON report describing removals.",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.2,
        help="Drop clips shorter than this many seconds. Set <= 0 to disable.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=10.5,
        help="Drop clips longer than this many seconds. Set <= 0 to disable.",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=0.0,
        help="Drop clips with RMS below this threshold. Set <= 0 to disable.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    normalized = text.strip()
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def removal_reason(text: str) -> str | None:
    lowered = text.lower().strip()
    if lowered.startswith("title chapter "):
        return "chapter_title"
    if lowered == "ellipsis ellipsis":
        return "ocr_ellipsis"
    if lowered == "code dot dot dot quote.":
        return "ocr_code"
    if lowered == "technology unlocking progress. none.":
        return "system_message"
    if lowered == "technology unlocked. baymax elementary model. completeness 100%.":
        return "system_message"
    if re.fullmatch(r"reputation[, ]+\d+\.?", lowered):
        return "ui_counter"
    if lowered.startswith("remaining reputation "):
        return "ui_counter"
    if lowered.startswith("technology mall") and any(ch.isdigit() for ch in lowered):
        return "ui_counter"
    if lowered.startswith("binding ") and "%" in lowered:
        return "ui_counter"
    if lowered.startswith("ding! the binding is completed"):
        return "system_message"
    if lowered.startswith("ding redemption successful"):
        return "system_message"
    if lowered == "100 percent.":
        return "ui_counter"
    if lowered.startswith("ding! it is detected that the host is online"):
        return "system_dialogue"
    if lowered.startswith("host,"):
        return "system_dialogue"
    if lowered.startswith("host alderez killian"):
        return "system_dialogue"
    if "open black lens bracket" in lowered or "close black lens bracket" in lowered:
        return "ocr_wrapper"
    if "single quote" in lowered or "double quote" in lowered:
        return "ocr_quote"
    if "technology mall" in lowered:
        return "ui_counter"
    if "unlock button" in lowered:
        return "ui_counter"
    if re.fullmatch(r"priced at [\d,]+ reputation points\.?", lowered):
        return "ui_counter"
    return None


def audio_removal_reason(wav_path: Path, min_duration: float, max_duration: float, min_rms: float) -> tuple[str | None, float | None]:
    data, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    duration = len(data) / sample_rate
    if min_duration > 0 and duration < min_duration:
        return "audio_too_short", duration
    if max_duration > 0 and duration > max_duration:
        return "audio_too_long", duration
    if min_rms > 0:
        rms = np.sqrt(np.mean(data**2))
        if rms < min_rms:
            return "audio_too_quiet", duration
    return None, duration


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    rows = list(csv.reader(args.input.open("r", encoding="utf-8"), delimiter="|"))

    kept_rows = []
    removed_rows = []
    normalized_only = 0

    for line_no, row in enumerate(rows, start=1):
        if len(row) != 3:
            removed_rows.append(
                {"line": line_no, "reason": "bad_column_count", "row": row}
            )
            continue

        rel_path, raw_text, normalized_text = row
        raw_text = normalize_text(raw_text)
        normalized_text = normalize_text(normalized_text)
        wav_path = dataset_dir / rel_path

        reason = removal_reason(raw_text)
        if reason is not None:
            removed_rows.append(
                {
                    "line": line_no,
                    "reason": reason,
                    "wav": rel_path,
                    "text": raw_text,
                }
            )
            continue

        if not wav_path.exists():
            removed_rows.append(
                {
                    "line": line_no,
                    "reason": "missing_wav",
                    "wav": rel_path,
                    "text": raw_text,
                }
            )
            continue

        audio_reason, duration = audio_removal_reason(wav_path, args.min_duration, args.max_duration, args.min_rms)
        if audio_reason is not None:
            removed_rows.append(
                {
                    "line": line_no,
                    "reason": audio_reason,
                    "wav": rel_path,
                    "text": raw_text,
                    "duration_sec": round(duration or 0.0, 3),
                }
            )
            continue

        if raw_text != row[1].strip() or normalized_text != row[2].strip():
            normalized_only += 1

        kept_rows.append((rel_path, raw_text, normalized_text))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="|", lineterminator="\n")
        writer.writerows(kept_rows)

    report = {
        "input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "removed_rows": len(removed_rows),
        "normalized_rows": normalized_only,
        "min_duration": args.min_duration,
        "max_duration": args.max_duration,
        "removed": removed_rows,
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Kept rows: {len(kept_rows)}")
    print(f"Removed rows: {len(removed_rows)}")
    print(f"Normalized rows: {normalized_only}")
    print(f"Clean metadata written to {args.output}")


if __name__ == "__main__":
    main()
