"""Cleaning and anonymisation of the scraped comments."""
from __future__ import annotations

import logging
import re

import pandas as pd

log = logging.getLogger(__name__)

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
_HAS_LETTER = r"[\u0600-\u06FFa-zA-Z]"


class TextCleaner:
    """Removes URLs, empty / emoji-only / duplicate comments, normalises Arabic, anonymises users."""

    @staticmethod
    def normalize_arabic(text: str) -> str:
        """Remove diacritics and tatweel, unify alef forms and yaa."""
        text = _DIACRITICS.sub("", text)
        text = re.sub("[إأآ]", "ا", text)
        return text.replace("ى", "ي")

    def clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Return the cleaned table with columns comment_id, post_id, text, user, date, likes."""
        d = raw.dropna(subset=["comment"]).copy()
        d["text"] = d["comment"].astype(str).str.replace(r"http\S+", "", regex=True)
        d["text"] = d["text"].str.replace(r"\s+", " ", regex=True).str.strip()
        d["text"] = d["text"].apply(self.normalize_arabic)
        d = d[d["text"].str.contains(_HAS_LETTER, regex=True)]
        d = d.drop_duplicates(subset="text")

        users = {a: f"user_{i + 1:03d}" for i, a in enumerate(d["author"].unique())}
        d["user"] = d["author"].map(users)

        post_col = next((c for c in ("videoId", "pageUrl", "videoUrl") if c in d.columns), None)
        d["post_id"] = d[post_col] if post_col else ""

        out = d.rename(columns={"cid": "comment_id", "publishedTimeText": "date", "voteCount": "likes"})
        out = out[["comment_id", "post_id", "text", "user", "date", "likes"]]
        log.info("Cleaned comments: %d -> %d", len(raw), len(out))
        return out.reset_index(drop=True)
