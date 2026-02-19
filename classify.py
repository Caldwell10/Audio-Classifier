#!/usr/bin/env python3
"""
Quick zero-shot audio classifier for illegal-logging detection.

Usage:
  python classify.py path/to/audio.wav \
    --labels "chainsaw" "engine/vehicle" "birdsong" "rain" "quiet forest"

Dependencies:
  pip install \"transformers>=4.38\" torch torchaudio soundfile
"""

import argparse
import json
from pathlib import Path
from typing import List

import torch
from transformers import pipeline


DEFAULT_LABELS = [
    "chainsaw",
    "wind",
    "vehicle",
    "people talking",
    "white noise",
    "phone",
    "birds",
    "axe",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot audio classification using a CLAP model."
    )
    parser.add_argument(
        "audio",
        type=Path,
        help="Path to an audio file (wav/flac/mp3).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Candidate labels to score. Provide as space-separated strings.",
    )
    parser.add_argument(
        "--model",
        default="laion/clap-htsat-fused",
        help="Hugging Face model id for zero-shot audio classification.",
    )
    parser.add_argument(
        "--labels-file",
        type=Path,
        help="Optional text file with one label per line. Overrides --labels.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many top predictions to print.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON scores instead of a short decision line.",
    )
    parser.add_argument(
        "--template",
        default="a sound of {}",
        help="Hypothesis template for zero-shot scoring.",
    )
    return parser.parse_args()


def load_labels(args: argparse.Namespace) -> List[str]:
    if args.labels_file:
        if not args.labels_file.exists():
            raise FileNotFoundError(f"Labels file not found: {args.labels_file}")
        return [line.strip() for line in args.labels_file.read_text().splitlines() if line.strip()]
    if args.labels:
        return args.labels
    return DEFAULT_LABELS


def main(audio_path: Path, labels: List[str], top_k: int, template: str, as_json: bool, model_id: str) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    device = 0 if torch.cuda.is_available() else "cpu"

    clf = pipeline(
        task="zero-shot-audio-classification",
        model=model_id,
        device=device,
    )

    result = clf(
        str(audio_path),
        candidate_labels=labels,
        hypothesis_template=template,
        top_k=top_k,
    )

    if as_json:
        print(json.dumps(result, indent=2))
        return

    top = result[0]
    label = top["label"]
    score = float(top["score"])
    print(f"decision: {label}  score={score:.3f}")


if __name__ == "__main__":
    args = parse_args()
    label_list = load_labels(args)
    main(args.audio, label_list, args.top_k, args.template, args.json, args.model)
