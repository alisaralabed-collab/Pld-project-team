"""Command line entry point. Run from the repository root, e.g.:

    python -m src.run_pipeline scrape-comments --urls URL1 URL2 --max 500
    python -m src.run_pipeline clean
    python -m src.run_pipeline text
    python -m src.run_pipeline scrape-images --query "اخبار لبنان" --n 15
    python -m src.run_pipeline vision
    python -m src.run_pipeline speech
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from importlib import metadata

import numpy as np
import pandas as pd

from src.config import DATA, OUT, SEED, SENTIMENT_MODEL, NER_MODEL, YOLO_MODEL, WHISPER_SIZE

log = logging.getLogger("pipeline")


def set_seeds(seed: int = SEED) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def record_versions() -> None:
    """Save the models and library versions used (outputs/versions.json)."""
    libs = ["transformers", "torch", "ultralytics", "faster-whisper", "pandas", "apify-client"]
    versions = {}
    for lib in libs:
        try:
            versions[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versions[lib] = "not installed"
    info = {"models": {"sentiment": SENTIMENT_MODEL, "ner": NER_MODEL,
                       "detector": YOLO_MODEL, "speech": f"faster-whisper {WHISPER_SIZE}"},
            "libraries": versions, "seed": SEED}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "versions.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    """Parse the command and run the matching component."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="PLDS project pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scrape-comments")
    p.add_argument("--urls", nargs="+", required=True)
    p.add_argument("--max", type=int, default=500)
    sub.add_parser("clean")
    sub.add_parser("text")
    p = sub.add_parser("scrape-images")
    p.add_argument("--query", default="اخبار لبنان")
    p.add_argument("--n", type=int, default=15)
    sub.add_parser("vision")
    sub.add_parser("speech")

    args = parser.parse_args()
    set_seeds()
    record_versions()

    if args.cmd == "scrape-comments":
        from src.scraping.scraper import CommentScraper
        CommentScraper().scrape(args.urls, args.max)
    elif args.cmd == "clean":
        from src.text.cleaning import TextCleaner
        raw = pd.read_csv(DATA / "comments_raw.csv")
        TextCleaner().clean(raw).to_csv(DATA / "comments.csv", index=False, encoding="utf-8-sig")
    elif args.cmd == "text":
        from src.text.analyzer import TextAnalyzer
        analyzer = TextAnalyzer()
        result = analyzer.analyze(pd.read_csv(DATA / "comments.csv"))
        analyzer.save(result)
    elif args.cmd == "scrape-images":
        from src.scraping.scraper import ThumbnailScraper
        ThumbnailScraper().scrape(args.query, args.n)
    elif args.cmd == "vision":
        from src.vision.detector import ImageAnalyzer
        ImageAnalyzer().run()
    elif args.cmd == "speech":
        from src.speech.transcriber import SpeechTranscriber
        SpeechTranscriber().run()


if __name__ == "__main__":
    main()
