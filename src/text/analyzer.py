"""Sentiment analysis (AraBERT) and named entity recognition (CAMeLBERT) for comments."""
from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import pipeline

from src.config import NER_MODEL, OUT, SENTIMENT_MODEL

log = logging.getLogger(__name__)


class TextAnalyzer:
    """Adds sentiment, sentiment_score and entities (JSON list) to a table of comments."""

    def __init__(self, batch_size: int = 16, max_length: int = 128) -> None:
        self.batch_size = batch_size
        self.sentiment = pipeline("text-classification", model=SENTIMENT_MODEL,
                                  truncation=True, max_length=max_length)
        self.ner = pipeline("token-classification", model=NER_MODEL,
                            aggregation_strategy="simple")

    def _entities(self, text: str) -> str:
        found = self.ner(text[:500])
        return json.dumps([{"text": e["word"], "type": e["entity_group"]} for e in found],
                          ensure_ascii=False)

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run both models on the column `text`."""
        d = df.copy()
        results = self.sentiment(d["text"].tolist(), batch_size=self.batch_size)
        d["sentiment"] = [r["label"] for r in results]
        d["sentiment_score"] = [r["score"] for r in results]
        d["entities"] = d["text"].apply(self._entities)
        return d

    @staticmethod
    def save(d: pd.DataFrame, out_dir: Path = OUT) -> None:
        """Write outputs/text_results.csv, the sentiment plot and print the top-10 entities per type."""
        out_dir.mkdir(parents=True, exist_ok=True)
        cols = ["comment_id", "text", "sentiment", "sentiment_score", "entities"]
        d[cols].to_csv(out_dir / "text_results.csv", index=False, encoding="utf-8-sig")

        d["sentiment"].value_counts().plot(kind="bar")
        plt.title("Sentiment distribution")
        plt.ylabel("Number of comments")
        plt.tight_layout()
        plt.savefig(out_dir / "sentiment_distribution.png")
        plt.close()

        counts: dict[str, Counter] = {}
        for row in d["entities"]:
            for e in json.loads(row):
                counts.setdefault(e["type"], Counter())[e["text"]] += 1
        top = {t: c.most_common(10) for t, c in counts.items()}
        (out_dir / "top_entities.json").write_text(
            json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
        for etype, items in top.items():
            log.info("%s: %s", etype, items)
