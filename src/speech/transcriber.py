"""Speech-to-text with Whisper (faster-whisper)."""
from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

import pandas as pd
from faster_whisper import WhisperModel

from src.config import DATA, OUT, WHISPER_LANGUAGE, WHISPER_SIZE

log = logging.getLogger(__name__)


class SpeechTranscriber:
    """Converts audio to 16 kHz mono, transcribes it and saves one .txt per track."""

    def __init__(self, size: str = WHISPER_SIZE) -> None:
        self.size = size
        self.model = WhisperModel(size, device="cpu", compute_type="int8")

    @staticmethod
    def to_wav(src: Path, dst: Path) -> None:
        """Convert any audio file to 16 kHz mono wav with ffmpeg."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(dst)],
                       capture_output=True, check=True)

    def run(self, in_dir: Path = DATA / "audio", out_dir: Path = OUT) -> pd.DataFrame:
        """Transcribe every file of in_dir (language fixed to Arabic)."""
        (out_dir / "transcripts").mkdir(parents=True, exist_ok=True)
        rows = []
        for path in sorted(p for p in in_dir.iterdir() if p.is_file()):
            track_id = path.stem
            wav = DATA / "audio_16k" / f"{track_id}.wav"
            self.to_wav(path, wav)
            t0 = time.time()
            segments, info = self.model.transcribe(str(wav), language=WHISPER_LANGUAGE)
            text = " ".join(s.text.strip() for s in segments)
            (out_dir / "transcripts" / f"{track_id}.txt").write_text(text, encoding="utf-8")
            rows.append({
                "track_id": track_id,
                "duration_s": round(info.duration, 1),
                "detected_language": info.language,
                "model_size": self.size,
                "processing_time_s": round(time.time() - t0, 1),
            })
            log.info("%s -> %s", track_id, text[:80])
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "transcripts.csv", index=False, encoding="utf-8-sig")
        return df
