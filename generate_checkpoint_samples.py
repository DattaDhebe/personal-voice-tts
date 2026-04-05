from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import torch
from TTS.utils.synthesizer import Synthesizer


DEFAULT_SENTENCES = [
    "This is a checkpoint sample from the trained personal voice model.",
    "The voice should become cleaner and less noisy as training improves.",
    "We are tracking quality over time with automatic checkpoint previews.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate sample WAV files from training checkpoints."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing config.json and checkpoint_*.pth files.",
    )
    parser.add_argument(
        "--every-steps",
        type=int,
        default=2000,
        help="Generate samples only for checkpoints whose step is a multiple of this value.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep watching for new checkpoints and generate samples automatically.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=30,
        help="Polling interval when --watch is enabled.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='Device to use: "auto", "cpu", or "cuda".',
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> bool:
    if device_arg == "auto":
        return torch.cuda.is_available()
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but PyTorch cannot see a GPU.")
        return True
    return False


def checkpoint_step(checkpoint_path: Path) -> int | None:
    match = re.fullmatch(r"checkpoint_(\d+)\.pth", checkpoint_path.name)
    if not match:
        return None
    return int(match.group(1))


def load_sentences(run_dir: Path) -> list[str]:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return DEFAULT_SENTENCES
    import json

    config = json.loads(config_path.read_text(encoding="utf-8"))
    test_sentences = config.get("test_sentences") or []
    sentences: list[str] = []
    for item in test_sentences:
        if isinstance(item, list) and item:
            sentences.append(str(item[0]))
        elif isinstance(item, str):
            sentences.append(item)
    return sentences or DEFAULT_SENTENCES


def generate_for_checkpoint(
    run_dir: Path, checkpoint_path: Path, sample_dir: Path, use_cuda: bool, sentences: list[str]
) -> None:
    step = checkpoint_step(checkpoint_path)
    if step is None:
        return

    target_dir = sample_dir / f"step_{step}"
    done_marker = target_dir / ".done"
    if done_marker.exists():
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    synthesizer = Synthesizer(
        tts_checkpoint=str(checkpoint_path),
        tts_config_path=str(run_dir / "config.json"),
        use_cuda=use_cuda,
    )

    summary_lines = [f"checkpoint={checkpoint_path.name}", f"step={step}"]
    for idx, sentence in enumerate(sentences, start=1):
        wav = synthesizer.tts(text=sentence, split_sentences=True)
        out_path = target_dir / f"{idx:02d}.wav"
        synthesizer.save_wav(wav, str(out_path))
        summary_lines.append(f"{idx:02d}.wav|{sentence}")

    (target_dir / "sentences.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"Generated samples for step {step} -> {target_dir}")


def process_available_checkpoints(run_dir: Path, every_steps: int, use_cuda: bool) -> None:
    sample_dir = run_dir / "checkpoint_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sentences = load_sentences(run_dir)

    checkpoints = sorted(run_dir.glob("checkpoint_*.pth"), key=lambda path: checkpoint_step(path) or -1)
    for checkpoint in checkpoints:
        step = checkpoint_step(checkpoint)
        if step is None or step == 0 or step % every_steps != 0:
            continue
        generate_for_checkpoint(run_dir, checkpoint, sample_dir, use_cuda, sentences)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    use_cuda = resolve_device(args.device)
    print(f"Watching run: {run_dir}")
    print(f"Sample interval: every {args.every_steps} steps")
    print(f"Using CUDA: {use_cuda}")

    process_available_checkpoints(run_dir, args.every_steps, use_cuda)
    if not args.watch:
        return

    while True:
        process_available_checkpoints(run_dir, args.every_steps, use_cuda)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
