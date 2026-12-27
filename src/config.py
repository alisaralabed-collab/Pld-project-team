"""Central configuration: paths, seeds and model identifiers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

SEED = 42

SENTIMENT_MODEL = "randsalem/arabic-sentiment-compass-arabert"
NER_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
YOLO_MODEL = "yolov8n.pt"
WHISPER_SIZE = "small"
WHISPER_LANGUAGE = "ar"  # language is fixed to Arabic (no auto-detection)

COMMENTS_ACTOR = "streamers/youtube-comments-scraper"
VIDEOS_ACTOR = "streamers/youtube-scraper"
