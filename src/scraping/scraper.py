"""Data acquisition from YouTube through Apify (comments and thumbnails)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import requests
from apify_client import ApifyClient
from dotenv import load_dotenv

from src.config import COMMENTS_ACTOR, DATA, VIDEOS_ACTOR

log = logging.getLogger(__name__)


class ApifyBase:
    """Shared Apify client. The token is read from the APIFY_TOKEN variable (.env)."""

    def __init__(self, token: str | None = None) -> None:
        load_dotenv()
        token = token or os.getenv("APIFY_TOKEN")
        if not token:
            raise RuntimeError("APIFY_TOKEN is missing. Copy .env.example to .env first.")
        self.client = ApifyClient(token)

    def _run(self, actor: str, run_input: dict) -> list[dict]:
        log.info("Running actor %s", actor)
        run = self.client.actor(actor).call(run_input=run_input)
        items = list(self.client.dataset(run.default_dataset_id).iterate_items())
        log.info("Actor returned %d items", len(items))
        return items


class CommentScraper(ApifyBase):
    """Scrapes YouTube comments with the Apify actor streamers/youtube-comments-scraper."""

    def scrape(self, urls: list[str], max_comments: int = 500,
               out_path: Path = DATA / "comments_raw.csv") -> pd.DataFrame:
        """Scrape comments of the given video URLs and save the raw CSV."""
        items = self._run(COMMENTS_ACTOR, {
            "startUrls": [{"url": u} for u in urls],
            "maxComments": max_comments,
        })
        df = pd.DataFrame(items)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        log.info("Saved %d raw comments to %s", len(df), out_path)
        return df


class ThumbnailScraper(ApifyBase):
    """Gets video thumbnails (used as images) with the actor streamers/youtube-scraper."""

    def scrape(self, query: str = "اخبار لبنان", n: int = 15,
               out_dir: Path = DATA / "images") -> int:
        """Search regular videos (no Shorts / streams) and download their thumbnails."""
        items = self._run(VIDEOS_ACTOR, {
            "searchQueries": [query],
            "maxResults": n,
            "maxResultsShorts": 0,
            "maxResultStreams": 0,
        })
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        for item in items:
            link = item.get("thumbnailUrl")
            if not link:
                continue
            saved += 1
            resp = requests.get(link, timeout=30)
            (out_dir / f"img_{saved:02d}.jpg").write_bytes(resp.content)
        log.info("Saved %d images to %s", saved, out_dir)
        return saved
