# Project 1: Specialised models pipeline on Lebanese news comments (DRAFT)

Team: Alissar Al Abed (10740), Aseel Al Kawas (10676). Course: Programming Languages for Data Science.

> Draft written with AI assistance. Items marked [TO FILL] need your real information. Rewrite in your own words.

## 1. Introduction
Goal: collect Arabic content from YouTube (Lebanese news) and analyse text, images and speech with specialised pre-trained models, using Python.

## 2. Data
- Platform and topic: YouTube, Lebanese news.
- Comments: scraped with Apify (`streamers/youtube-comments-scraper`) from [TO FILL: number] news videos (including an MTV Lebanon News video on the presidential election session). Raw: 611 comments.
- Cleaning: removal of URLs, empty / emoji-only / duplicate comments, Arabic normalisation (diacritics, alef forms, yaa). After cleaning: 562 comments.
- Anonymisation: usernames replaced by user_001, user_002...
- Images: 15 video thumbnails scraped with `streamers/youtube-scraper` (query "اخبار لبنان"), 10 selected.
- Audio: [TO FILL: status. YouTube blocked downloads from Colab and Apify servers.]

## 3. Method and architecture
Apify (scraping) -> cleaning -> AraBERT sentiment + CAMeLBERT NER -> YOLO objects (+3 attributes, Python classes) -> Whisper speech to text.

## 4. Implementation
One class per component (`CommentScraper`, `ThumbnailScraper`, `TextCleaner`, `TextAnalyzer`, `ImageAnalyzer`, `SpeechTranscriber`), command line entry point `src/run_pipeline.py`, logging, type hints, fixed seed, versions recorded in `outputs/versions.json`.
- Sentiment: `randsalem/arabic-sentiment-compass-arabert` (AraBERT, 3 classes), batches of 16, truncation to 128 tokens.
- NER: `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` (PERS, LOC, ORG, MISC), text cut at 500 characters.
- Objects: YOLOv8n, top 3 objects by confidence per image. Attributes: colour (nearest of 9 basic colours to the mean colour of the box), size (small/medium/large by relative area), position (left/center/right by box centre). Each detection is an instance of a subclass of `DetectedObject` created dynamically with `type()`.
- Speech: faster-whisper `small`, 16 kHz mono, language fixed to Arabic.

## 5. Results
- Sentiment (562 comments): Negative 320 (57%), Positive 181 (32%), Neutral 61 (11%).
- Most frequent entities: persons (e.g. "بولا" 25, "سليم عون" 21), locations (e.g. "لبنان" 93, "اسرائيل" 10, "العراق" 9, "ايران" 9), organisations (e.g. "حزب الله" 8). [TO FILL: check exact top-10 lists in outputs/top_entities.json]
- Images: 10 images, 3 objects each, saved in `outputs/image_objects.json`, annotated images in `outputs/annotated/`.
- Speech: [TO FILL]

## 6. Limitations
- NER: word-piece artefacts (e.g. "##4"), different spellings of the same person counted separately, some wrong labels.
- Sentiment: a comment made only of symbols was labelled Positive with low confidence (0.60). Sarcasm and dialect are hard.
- Images: thumbnails are mostly people, so little variety of classes; colours are approximate.
- Audio: [TO FILL]
- The sentiment model has few downloads; results were checked on a sample only [TO FILL: describe your manual check].

## 7. Member contributions
- Alissar: [TO FILL]
- Aseel: [TO FILL]

## 8. AI assistance
An AI assistant (Claude) helped write and explain code and documentation. Both members can explain the code.
