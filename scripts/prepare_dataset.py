"""
Dataset Preparation Script for XTTS-v2 Fine-Tuning
===================================================
Takes raw voice recordings, segments them, transcribes with Whisper,
and outputs LJSpeech-format dataset ready for training.

Usage:
    python scripts/prepare_dataset.py \
        --input_dir raw_recordings/ \
        --output_dir processed_data/ \
        --language en \
        --whisper_model large-v3
"""

import os
import sys
import argparse
import csv
import json
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from tqdm import tqdm


def load_and_preprocess(audio_path, target_sr=22050):
    """Load audio, convert to mono, resample, normalize."""
    audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)

    # Normalize volume
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.85

    return audio, target_sr


def segment_audio(audio, sr, min_duration=2.0, max_duration=10.0, silence_thresh_db=25):
    """Split audio into segments based on silence detection."""
    # Find non-silent intervals
    intervals = librosa.effects.split(audio, top_db=silence_thresh_db)

    segments = []
    current_segment = np.array([], dtype=np.float32)
    current_start = 0

    for start, end in intervals:
        chunk = audio[start:end]
        chunk_duration = len(chunk) / sr

        if len(current_segment) == 0:
            current_start = start

        # If adding this chunk would exceed max, save current and start new
        current_duration = len(current_segment) / sr
        if current_duration + chunk_duration > max_duration and current_duration >= min_duration:
            segments.append((current_segment, current_start))
            current_segment = chunk
            current_start = start
        else:
            # Add small silence between chunks for natural feel
            if len(current_segment) > 0:
                silence = np.zeros(int(0.15 * sr), dtype=np.float32)
                current_segment = np.concatenate([current_segment, silence, chunk])
            else:
                current_segment = chunk

    # Don't forget the last segment
    if len(current_segment) / sr >= min_duration:
        segments.append((current_segment, current_start))

    return segments


def transcribe_segments(segments, sr, language="en", whisper_model_name="large-v3"):
    """Transcribe audio segments using Whisper."""
    import whisper
    import tempfile

    print(f"Loading Whisper model: {whisper_model_name}...")
    model = whisper.load_model(whisper_model_name)

    transcriptions = []
    for i, (segment_audio, _) in enumerate(tqdm(segments, desc="Transcribing")):
        # Write segment to temp file for Whisper
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, segment_audio, sr)
            result = model.transcribe(tmp.name, language=language)
            text = result["text"].strip()
            transcriptions.append(text)
            os.unlink(tmp.name)

    return transcriptions


def save_ljspeech_format(segments, transcriptions, sr, output_dir):
    """Save dataset in LJSpeech format."""
    wavs_dir = os.path.join(output_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    metadata_rows = []

    for i, ((segment_audio, _), text) in enumerate(zip(segments, transcriptions)):
        if not text:  # Skip empty transcriptions
            continue

        filename = f"segment_{i:04d}"
        wav_path = os.path.join(wavs_dir, f"{filename}.wav")
        sf.write(wav_path, segment_audio, sr)

        metadata_rows.append({
            "filename": filename,
            "text": text,
            "duration": len(segment_audio) / sr,
        })

    # Write metadata CSV
    metadata_path = os.path.join(output_dir, "metadata.csv")
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        for row in metadata_rows:
            f.write(f"{row['filename']}|{row['text']}|{row['text']}\n")

    # Write dataset info
    total_duration = sum(r["duration"] for r in metadata_rows)
    info = {
        "total_segments": len(metadata_rows),
        "total_duration_seconds": round(total_duration, 1),
        "total_duration_minutes": round(total_duration / 60, 1),
        "avg_segment_duration": round(total_duration / max(len(metadata_rows), 1), 1),
        "sample_rate": sr,
    }
    info_path = os.path.join(output_dir, "dataset_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    return info


def main():
    parser = argparse.ArgumentParser(description="Prepare voice dataset for XTTS-v2 fine-tuning")
    parser.add_argument("--input_dir", type=str, default="raw_recordings",
                        help="Directory containing raw voice recordings (WAV/MP3/FLAC)")
    parser.add_argument("--output_dir", type=str, default="processed_data",
                        help="Output directory for processed dataset")
    parser.add_argument("--language", type=str, default="en",
                        help="Language code for Whisper transcription")
    parser.add_argument("--whisper_model", type=str, default="large-v3",
                        help="Whisper model size (tiny/base/small/medium/large-v3)")
    parser.add_argument("--min_segment", type=float, default=2.0,
                        help="Minimum segment duration in seconds")
    parser.add_argument("--max_segment", type=float, default=10.0,
                        help="Maximum segment duration in seconds")
    parser.add_argument("--target_sr", type=int, default=22050,
                        help="Target sample rate")
    args = parser.parse_args()

    # Find all audio files
    input_dir = Path(args.input_dir)
    audio_files = sorted(
        list(input_dir.glob("*.wav")) +
        list(input_dir.glob("*.mp3")) +
        list(input_dir.glob("*.flac")) +
        list(input_dir.glob("*.m4a"))
    )

    if not audio_files:
        print(f"No audio files found in {args.input_dir}")
        print("Supported formats: WAV, MP3, FLAC, M4A")
        sys.exit(1)

    print(f"Found {len(audio_files)} audio file(s)")

    # Process each file
    all_segments = []
    for audio_file in audio_files:
        print(f"\nProcessing: {audio_file.name}")
        audio, sr = load_and_preprocess(str(audio_file), args.target_sr)
        duration = len(audio) / sr
        print(f"  Duration: {duration:.1f}s")

        segments = segment_audio(audio, sr, args.min_segment, args.max_segment)
        print(f"  Segments: {len(segments)}")
        all_segments.extend(segments)

    print(f"\nTotal segments: {len(all_segments)}")

    # Transcribe
    transcriptions = transcribe_segments(
        all_segments, args.target_sr, args.language, args.whisper_model
    )

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    info = save_ljspeech_format(all_segments, transcriptions, args.target_sr, args.output_dir)

    print(f"\nDataset saved to: {args.output_dir}")
    print(f"  Segments: {info['total_segments']}")
    print(f"  Duration: {info['total_duration_minutes']} minutes")
    print(f"  Avg segment: {info['avg_segment_duration']}s")
    print(f"\nReady for training! Next step:")
    print(f"  python scripts/train_xtts.py --dataset_dir {args.output_dir}")


if __name__ == "__main__":
    main()
