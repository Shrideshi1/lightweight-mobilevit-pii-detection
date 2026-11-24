"""Single entry point for the document PII detection project."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(
        description="Lightweight MobileViT vs OCR+NER"
    )

    parser.add_argument(
        "--mode",
        choices=["demo", "evaluate", "results"],
        default="demo"
    )

    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="Optional evaluation smoke-test limit."
    )

    args = parser.parse_args()

    scripts = {
        "demo": ROOT / "app/app.py",
        "evaluate": ROOT / "scripts/evaluate.py",
        "results": ROOT / "scripts/generate_results.py"
    }

    command = [
        sys.executable,
        "-B",
        str(scripts[args.mode])
    ]

    if args.limit_per_dataset is not None:
        if args.mode != "evaluate":
            parser.error(
                "--limit-per-dataset requires evaluate mode"
            )

        command.extend([
            "--limit-per-dataset",
            str(args.limit_per_dataset)
        ])

    return subprocess.call(command, cwd=ROOT)

if __name__ == "__main__":
    raise SystemExit(main())
