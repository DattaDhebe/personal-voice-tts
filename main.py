from __future__ import annotations

import argparse
from pathlib import Path

import torch
from TTS.api import TTS

DEFAULT_TEXT = "Hello, this is a GPU-powered text to speech demo using Coqui TTS."
DEFAULT_MODEL = "tts_models/en/ljspeech/tacotron2-DDC"
DEFAULT_OUTPUT = Path("output.wav")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert text to speech with Coqui TTS and save it to output.wav."
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="Text to synthesize.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Coqui TTS model name.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to the generated WAV file.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='Device to use: "auto", "cpu", or e.g. "cuda:0".',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested, but PyTorch cannot access a GPU. "
            "Install a CUDA-enabled PyTorch build first."
        )

    print(f"Loading model: {args.model}")
    print(f"Using device: {device}")

    tts = TTS(model_name=args.model, progress_bar=False)
    tts = tts.to(device)

    output_path = args.output.resolve()
    tts.tts_to_file(text=args.text, file_path=str(output_path))

    print(f"Speech saved to {output_path}")


if __name__ == "__main__":
    main()
