"""Preserve original TTS responses and change only their playback tempo."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import podcast_engine as engine


def probe_audio(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    info = {
        "codec": stream["codec_name"], "sample_rate": int(stream["sample_rate"]),
        "channels": stream["channels"], "sample_format": stream["sample_fmt"],
        "duration_seconds": float(data["format"]["duration"]),
    }
    if not math.isfinite(info["duration_seconds"]) or info["duration_seconds"] <= 0:
        raise ValueError(f"No playable audio in {path.name}.")
    return info


def source_cache_key(text: str, voice: str, mood: str) -> str:
    settings = {"endpoint": engine.API_URL, "payload": engine.speech_payload(text, voice, mood)}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def collect_originals(script_path: Path, cache_dir: Path, manifest_path: Path) -> dict:
    dialogue = engine.load_dialogue(script_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    total = sum(len(engine.split_into_chunks(turn["text"])) for turn in dialogue)
    manifest = {
        "version": 1, "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "expected_clips": total, "complete": False,
        "source_processing": "Original API response bytes, without trimming, resampling, EQ, compression, or normalization.",
        "clips": [],
    }
    expected_format = None
    for turn_index, turn in enumerate(dialogue, 1):
        speaker = turn["speaker"].strip().lower()
        mood = turn.get("mood", "normal").strip().lower()
        voice = turn.get("voice", f"{speaker}_{mood}").strip()
        for chunk_index, text in enumerate(engine.split_into_chunks(turn["text"]), 1):
            path = cache_dir / (source_cache_key(text, voice, mood) + ".wav")
            if path.exists():
                try:
                    info = probe_audio(path)
                except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError):
                    path.unlink()
            if not path.exists():
                print(f"[{len(manifest['clips']) + 1}/{total}] Requesting original ({voice}): {text[:55]}...", flush=True)
                content = engine.request_speech(text, voice, mood)
                pending = path.with_suffix(".pending.wav")
                pending.write_bytes(content)
                info = probe_audio(pending)
                pending.replace(path)
            native_format = (info["codec"], info["sample_rate"], info["channels"], info["sample_format"])
            if expected_format is None:
                expected_format = native_format
            elif native_format != expected_format:
                raise ValueError("The API returned mixed audio formats; original samples cannot be joined without conversion.")
            if not info["codec"].startswith("pcm_"):
                raise ValueError("Original TTS audio must be PCM WAV for lossless joining.")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest["clips"].append({
                "turn": turn_index, "chunk": chunk_index, "speaker": speaker,
                "mood": mood, "voice": voice, "text": text,
                "path": str(path.resolve()), "sha256": digest, **info,
            })
            write_json(manifest_path, manifest)
            print(f"[{len(manifest['clips'])}/{total}] Original saved ({voice}): {info['duration_seconds']:.2f}s", flush=True)
    manifest["complete"] = True
    manifest["source_duration_seconds"] = sum(clip["duration_seconds"] for clip in manifest["clips"])
    write_json(manifest_path, manifest)
    print(f"All {total} original responses saved. Native duration: {manifest['source_duration_seconds']:.2f}s", flush=True)
    return manifest


def measure_loudness(path: Path) -> dict:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    data, _ = json.JSONDecoder().raw_decode(result.stderr[result.stderr.rfind("{"):])
    return {"integrated_lufs": float(data["input_i"]), "true_peak_dbtp": float(data["input_tp"]), "range_lu": float(data["input_lra"])}


def transparent_gain(measurements: dict, target_lufs: float = -16.0, peak_ceiling: float = -1.5) -> float:
    if not all(math.isfinite(measurements[key]) for key in ("integrated_lufs", "true_peak_dbtp")):
        raise ValueError("Audio must contain measurable speech before setting its volume.")
    return min(target_lufs - measurements["integrated_lufs"], peak_ceiling - measurements["true_peak_dbtp"])


def render_episode(script_path: Path, manifest_path: Path, output_dir: Path, speed: float = 0.85, mastering: bool = False) -> dict:
    if not math.isfinite(speed) or not 0.5 <= speed <= 2.0:
        raise ValueError("Speed must be between 0.5 and 2.0.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete") or len(manifest["clips"]) != manifest["expected_clips"]:
        raise ValueError("Finish collecting the original TTS clips before rendering.")
    if manifest["script_sha256"] != hashlib.sha256(script_path.read_bytes()).hexdigest():
        raise ValueError("The script changed after the original clips were collected.")
    clips = manifest["clips"]
    for clip in clips:
        if hashlib.sha256(Path(clip["path"]).read_bytes()).hexdigest() != clip["sha256"]:
            raise ValueError("An original TTS response changed after it was saved.")
    output_dir.mkdir(parents=True, exist_ok=True)
    codec = clips[0]["codec"]
    original_path = output_dir / "tts_original_1x.wav"
    audio_path = output_dir / "audio.wav"
    speed_filter = f"atempo={speed:.8f}"
    applied_filters = [speed_filter]
    gain = 0.0
    before = None
    after = None
    with tempfile.TemporaryDirectory(prefix="talkify_natural_") as temporary:
        temporary = Path(temporary)
        concat = temporary / "concat.txt"
        entries = []
        for clip in clips:
            escaped = str(Path(clip["path"]).resolve()).replace("'", "'\\''")
            entries.append(f"file '{escaped}'")
        concat.write_text("\n".join(entries) + "\n", encoding="utf-8")
        engine.run_ffmpeg(["-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-map", "0:a:0", "-c:a", "copy", str(original_path)])
        source = probe_audio(original_path)
        print(f"Original TTS joined without changing samples: {source['duration_seconds']:.2f}s", flush=True)
        speed_only = temporary / "speed_only.wav" if mastering else audio_path
        engine.run_ffmpeg(["-y", "-i", str(original_path), "-af", speed_filter, "-c:a", codec, str(speed_only)])
        if mastering:
            before = measure_loudness(speed_only)
            gain = transparent_gain(before)
            gain_filter = f"volume={gain:.8f}dB:precision=double"
            applied_filters.append(gain_filter)
            print(f"Speed {speed:.2f}x. Applying requested constant gain {gain:+.2f} dB.", flush=True)
            engine.run_ffmpeg(["-y", "-i", str(speed_only), "-af", gain_filter, "-c:a", codec, str(audio_path)])
        else:
            print(f"Original TTS at {speed:.2f}x. Mastering disabled; source volume retained.", flush=True)
    final = probe_audio(audio_path)
    if (final["sample_rate"], final["channels"], final["sample_format"]) != (source["sample_rate"], source["channels"], source["sample_format"]):
        raise ValueError("The renderer changed the native audio format.")
    engine.run_ffmpeg(["-y", "-i", str(audio_path), "-c:a", "libmp3lame", "-q:a", "0", str(output_dir / "audio.mp3")])
    if mastering:
        after = measure_loudness(audio_path)
        if after["true_peak_dbtp"] > -1.45:
            raise ValueError("The rendered WAV exceeds the requested peak headroom.")
    source_clock = 0.0
    timeline = []
    for clip in clips:
        timeline.append({
            "turn": clip["turn"], "speaker": clip["speaker"], "mood": clip["mood"], "text": clip["text"],
            "start": source_clock, "end": source_clock + clip["duration_seconds"],
        })
        source_clock += clip["duration_seconds"]
    engine.write_captions(timeline, output_dir / "captions.srt", speed, final["duration_seconds"])
    write_json(output_dir / "audio.timeline.json", {
        "source_duration_seconds": source["duration_seconds"], "duration_seconds": final["duration_seconds"],
        "tempo": speed,
        "caption_alignment": "Original TTS clip boundaries; cue timing within each clip is estimated by word count.",
        "segments": [{**segment, "start": segment["start"] / speed, "end": min(final["duration_seconds"], segment["end"] / speed)} for segment in timeline],
    })
    report = {
        "channel": "Talkify English Podcast", "title": "Speak English With Confidence Every Day",
        "speed": speed, "pitch_multiplier": 1.0,
        "duration_seconds": final["duration_seconds"], "native_audio": source, "delivered_wav": final,
        "original_response_count": len(clips), "original_response_hashes_verified": True,
        "script_word_count": sum(len(clip["text"].split()) for clip in clips),
        "mastering": {"enabled": mastering, "mode": "Constant gain" if mastering else "Disabled; original volume",
                      "gain_db": gain,
                      "target_lufs": -16.0, "peak_ceiling_dbtp": -1.5, "before": before, "after": after},
        "applied_audio_filters": applied_filters,
        "tts_reference": original_path.name,
    }
    write_json(output_dir / "production_report.json", report)
    print(f"Finished: {audio_path}, audio.mp3, and synchronized captions ({final['duration_seconds']:.2f}s).", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".tts_originals"))
    parser.add_argument("--render", type=Path, help="Render the completed manifest into this recording folder")
    parser.add_argument("--render-only", action="store_true", help="Use an already completed original-response manifest")
    parser.add_argument("--speed", type=float, default=0.85)
    parser.add_argument("--mastering", action="store_true", help="Opt in to constant-gain mastering; disabled by default")
    args = parser.parse_args()
    try:
        if not args.render_only:
            collect_originals(args.script, args.cache_dir, args.manifest)
        if args.render:
            render_episode(args.script, args.manifest, args.render, args.speed, args.mastering)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")
