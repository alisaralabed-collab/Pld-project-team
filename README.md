# PLDS course project: Project 1 (specialised models)

Lebanese University, Programming Languages for Data Science (Dr. Hussein Hazimeh).
Team: Alissar Al Abed (ID 10740), Aseel Al Kawas (ID 10676).
Platform: YouTube. Topic: Lebanese news (Arabic comments).

## What the pipeline does

| Step | Component (class) | Tool |
|------|-------------------|------|
| Scrape comments | `CommentScraper` | Apify actor `streamers/youtube-comments-scraper` |
| Scrape images | `ThumbnailScraper` | Apify actor `streamers/youtube-scraper` (thumbnails) |
| Clean + anonymise | `TextCleaner` | pandas / regex |
| Sentiment + NER | `TextAnalyzer` | `randsalem/arabic-sentiment-compass-arabert`, `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` |
| Objects + 3 attributes | `ImageAnalyzer` | YOLOv8n (ultralytics) |
| Speech to text | `SpeechTranscriber` | faster-whisper (small), language fixed to `ar` |

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # then write your own APIFY_TOKEN in .env
```

ffmpeg is needed for the speech step.

## Run (from the repository root)

```
python -m src.run_pipeline scrape-comments --urls URL1 URL2 --max 500
python -m src.run_pipeline clean
python -m src.run_pipeline text
python -m src.run_pipeline scrape-images --query "اخبار لبنان" --n 15
# copy the 10 chosen images to data/images_selected/ then:
python -m src.run_pipeline vision
# put 5 audio files in data/audio/ then:
python -m src.run_pipeline speech
```

Outputs: `data/comments.csv`, `outputs/text_results.csv`, `outputs/sentiment_distribution.png`,
`outputs/top_entities.json`, `outputs/image_objects.json`, `outputs/annotated/`,
`outputs/transcripts/*.txt`, `outputs/transcripts.csv`, `outputs/versions.json`.

## Reproducibility

Fixed seed (42) and the exact models / library versions are written to `outputs/versions.json`.

## Data and ethics

Only public content. Usernames are replaced by `user_001`, `user_002`, ... The Apify token is kept in `.env` (not in Git).

## Known limits

- Colours are approximate (average colour of the box, background included).
- Most thumbnails contain mainly `person` objects.
- Audio: YouTube blocked downloads from Colab and Apify servers. Status: see report.

## AI assistance (acknowledgement)

An AI assistant (Claude, Anthropic) was used to help write and explain the code and to draft documentation.
Both members reviewed the code and can explain it.



Aseel: reviewed the code and will run the vision and speech parts.
