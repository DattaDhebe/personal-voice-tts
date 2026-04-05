from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a Coqui-style metadata file and matching WAV dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("processed_dataset"),
        help="Directory containing metadata and wavs.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("processed_dataset/metadata.csv"),
        help="Metadata file in path|text|normalized_text format.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("processed_dataset/dataset_analysis.json"),
        help="Where to write the JSON report.",
    )
    return parser.parse_args()


def detect_text_flags(text: str) -> list[str]:
    lowered = text.lower().strip()
    flags: list[str] = []
    if lowered.startswith("title chapter "):
        flags.append("chapter_title")
    if lowered == "ellipsis ellipsis":
        flags.append("ocr_ellipsis")
    if lowered == "code dot dot dot quote.":
        flags.append("ocr_code")
    if lowered == "technology unlocking progress. none.":
        flags.append("system_message")
    if lowered == "technology unlocked. baymax elementary model. completeness 100%.":
        flags.append("system_message")
    if re.fullmatch(r"reputation[, ]+\d+\.?", lowered):
        flags.append("ui_counter")
    if lowered.startswith("remaining reputation "):
        flags.append("ui_counter")
    if lowered.startswith("technology mall") and any(ch.isdigit() for ch in lowered):
        flags.append("ui_counter")
    if lowered.startswith("binding ") and "%" in lowered:
        flags.append("ui_counter")
    if lowered.startswith("ding! the binding is completed"):
        flags.append("system_message")
    if lowered.startswith("ding redemption successful"):
        flags.append("system_message")
    if lowered == "100 percent.":
        flags.append("ui_counter")
    return flags


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    metadata_path = args.metadata.resolve()

    rows = list(csv.reader(metadata_path.open("r", encoding="utf-8"), delimiter="|"))
    texts = [row[1].strip() for row in rows]
    duplicates = Counter(texts)

    durations = []
    rms_values = []
    peak_values = []
    lead_silence = []
    trail_silence = []
    flagged_rows = []
    missing_files = []

    for line_no, row in enumerate(rows, start=1):
        if len(row) != 3:
            flagged_rows.append({"line": line_no, "reason": "bad_column_count", "text": ""})
            continue
        rel_path, text, _ = row
        wav_path = dataset_dir / rel_path
        if not wav_path.exists():
            missing_files.append(rel_path)
            flagged_rows.append({"line": line_no, "reason": "missing_wav", "text": text})
            continue

        data, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)

        abs_audio = np.abs(data)
        duration = len(data) / sample_rate
        durations.append(duration)
        rms_values.append(float(np.sqrt(np.mean(np.square(data))) + 1e-12))
        peak_values.append(float(abs_audio.max()))
        speech_idx = np.flatnonzero(abs_audio > 0.003)
        if len(speech_idx) > 0:
            lead_silence.append(float(speech_idx[0] / sample_rate))
            trail_silence.append(float((len(data) - 1 - speech_idx[-1]) / sample_rate))

        for reason in detect_text_flags(text):
            flagged_rows.append({"line": line_no, "reason": reason, "text": text, "wav": rel_path})

    report = {
        "rows": len(rows),
        "missing_files": len(missing_files),
        "text": {
            "unique_texts": len(set(texts)),
            "duplicate_entries": sum(count - 1 for count in duplicates.values() if count > 1),
            "chapter_titles": sum(1 for text in texts if text.lower().startswith("title chapter ")),
            "artifact_candidates": len(flagged_rows),
            "min_length": min(map(len, texts)) if texts else 0,
            "avg_length": round(statistics.mean(map(len, texts)), 2) if texts else 0,
            "max_length": max(map(len, texts)) if texts else 0,
        },
        "audio": {
            "duration_min_sec": round(min(durations), 3) if durations else 0,
            "duration_avg_sec": round(statistics.mean(durations), 3) if durations else 0,
            "duration_max_sec": round(max(durations), 3) if durations else 0,
            "rms_min": round(min(rms_values), 6) if rms_values else 0,
            "rms_avg": round(statistics.mean(rms_values), 6) if rms_values else 0,
            "rms_max": round(max(rms_values), 6) if rms_values else 0,
            "peak_min": round(min(peak_values), 6) if peak_values else 0,
            "peak_avg": round(statistics.mean(peak_values), 6) if peak_values else 0,
            "peak_max": round(max(peak_values), 6) if peak_values else 0,
            "lead_silence_avg_sec": round(statistics.mean(lead_silence), 4) if lead_silence else 0,
            "trail_silence_avg_sec": round(statistics.mean(trail_silence), 4) if trail_silence else 0,
        },
        "flagged_rows": flagged_rows,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Rows: {report['rows']}")
    print(f"Flagged rows: {len(flagged_rows)}")
    print(f"Duplicate text entries: {report['text']['duplicate_entries']}")
    print(f"Average duration: {report['audio']['duration_avg_sec']} sec")
    print(f"Report saved to {args.report}")


if __name__ == "__main__":
    main()
