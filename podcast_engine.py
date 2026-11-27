import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import wave
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)

API_URL = os.getenv("TTS_API_URL", "https://tts.solyman.me/v1/audio/speech")
API_KEY = os.getenv("TTS_API_KEY", "").strip()
API_TIMEOUT_SECONDS = 300

LAUGHTER_PATTERN = re.compile(
    r"\b(?:ha(?:[\s,.\-]*ha)+h?|he(?:[\s,.\-]*he)+h?|heh|hah|lol|lmao|rofl)\b"
    r"|[\[(]\s*(?:laughs?|laughter|chuckles?|giggles?)\s*[\])]",
    re.IGNORECASE,
)

MOOD_CONFIG = {
    "normal": {"exaggeration": 0.50, "cfg_weight": 0.40},
    "excited": {"exaggeration": 0.65, "cfg_weight": 0.35},
    "calm": {"exaggeration": 0.35, "cfg_weight": 0.45},
}

MASTERING_FILTER = (
    "highpass=f=80,"
    "equalizer=f=150:t=q:w=1.2:g=2.5,"
    "equalizer=f=3200:t=q:w=1.5:g=2.0,"
    "equalizer=f=10000:t=h:w=2000:g=1.5,"
    "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
    "loudnorm=I=-16:TP=-1.5:LRA=11"
)


def split_into_chunks(text: str, max_chars: int = 220) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    sentences = re.split(r"(?<=[.!?।！？])\s+|\n+", text.strip())
    chunks, current = [], ""
    for sentence in sentences:
        sentence = sentence.strip()
        while len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            boundary = sentence.rfind(" ", 0, max_chars + 1)
            if boundary <= 0:
                boundary = max_chars
            chunks.append(sentence[:boundary].strip())
            sentence = sentence[boundary:].lstrip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def run_ffmpeg(args: list[str]) -> None:
    try:
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required. Install it and add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "Unknown audio processing error.").strip()
        raise RuntimeError(f"FFmpeg failed: {detail}") from exc


def generate_silence(output_path: Path, duration: float) -> None:
    run_ffmpeg(
        [
            "-y", "-f", "lavfi",
            "-i", "anullsrc=r=24000:cl=mono",
            "-t", str(duration),
            "-c:a", "pcm_s16le", str(output_path),
        ],
    )


def speech_payload(text: str, voice: str, mood: str) -> dict:
    params = MOOD_CONFIG.get(mood, MOOD_CONFIG["normal"])
    return {
        "text": text,
        "voice": voice,
        "exaggeration": params["exaggeration"],
        "cfg_weight": params["cfg_weight"],
    }


def request_speech(text: str, voice: str, mood: str) -> bytes:
    if not API_KEY:
        raise ValueError("Set TTS_API_KEY in .env or your environment.")
    if LAUGHTER_PATTERN.search(text):
        raise ValueError("Remove written laughter sounds from the dialogue before generating audio.")
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = speech_payload(text, voice, mood)
    try:
        response = requests.post(
            API_URL, headers=headers, json=payload, timeout=(10, API_TIMEOUT_SECONDS),
            allow_redirects=False,
        )
    except requests.Timeout as exc:
        raise RuntimeError("The TTS API timed out. Try again later.") from exc
    except requests.RequestException as exc:
        raise RuntimeError("Could not connect to the TTS API. Check TTS_API_URL and your connection.") from exc
    if response.status_code != 200:
        hints = {
            401: "Check TTS_API_KEY.",
            403: "Check TTS_API_KEY and API access.",
            404: "Check TTS_API_URL and the voice name.",
            422: "Check the speech text and voice settings.",
            429: "The API is busy or rate limited; try again later.",
        }
        hint = hints.get(response.status_code, "Check the TTS server and request settings.")
        raise RuntimeError(f"TTS API returned HTTP {response.status_code}. {hint}")
    content_type = response.headers.get("Content-Type", "").lower()
    if not response.content or content_type.startswith(("application/json", "text/")):
        raise RuntimeError("The TTS API returned no audio. Check the server response.")
    return response.content


def synthesize_chunk(text: str, voice: str, mood: str, output_path: Path) -> None:
    content = request_speech(text, voice, mood)
    raw_path = output_path.with_suffix(".raw")
    raw_path.write_bytes(content)
    try:
        run_ffmpeg(
            [
                "-y", "-i", str(raw_path),
                "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
                "-af", "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-50dB,areverse",
                str(output_path),
            ],
        )
    finally:
        raw_path.unlink(missing_ok=True)


def load_dialogue(script_path: Path) -> list[dict]:
    dialogue = json.loads(script_path.read_text(encoding="utf-8"))
    if not isinstance(dialogue, list) or not dialogue:
        raise ValueError("The script must contain a non-empty JSON array of dialogue turns.")
    for index, turn in enumerate(dialogue, start=1):
        if not isinstance(turn, dict):
            raise ValueError(f"Turn {index} must be a JSON object.")
        for field in ("speaker", "text"):
            if not isinstance(turn.get(field), str) or not turn[field].strip():
                raise ValueError(f"Turn {index} requires a non-empty '{field}' string.")
        if LAUGHTER_PATTERN.search(turn["text"]):
            raise ValueError(f"Turn {index} contains written laughter. Remove it from the script.")
        mood = turn.get("mood", "normal")
        if not isinstance(mood, str) or mood.strip().lower() not in MOOD_CONFIG:
            raise ValueError(f"Turn {index}: mood must be normal, excited, or calm.")
        if "voice" in turn and (not isinstance(turn["voice"], str) or not turn["voice"].strip()):
            raise ValueError(f"Turn {index}: voice must be a non-empty string.")
    return dialogue


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    if duration <= 0:
        raise ValueError(f"No audio samples in {path.name}.")
    return duration


def clip_cache_key(text: str, voice: str, mood: str) -> str:
    settings = {
        "endpoint": API_URL, "text": text, "voice": voice,
        "params": MOOD_CONFIG.get(mood, MOOD_CONFIG["normal"]),
        "format": "mono-24000-pcm-s16le-trim-v1",
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def write_captions(segments: list[dict], path: Path, tempo: float, duration: float) -> None:
    cues = []
    for segment in segments:
        lines = textwrap.wrap(segment["text"], width=42, break_long_words=False, break_on_hyphens=False)
        groups = ["\n".join(lines[index:index + 2]) for index in range(0, len(lines), 2)]
        total_words = sum(len(group.split()) for group in groups)
        clip_seconds = (segment["end"] - segment["start"]) / tempo
        if len(groups) > 1 and clip_seconds * len(groups[-1].split()) / total_words < 1.0:
            words = (groups[-2] + " " + groups[-1]).split()
            for boundary in sorted(range(1, len(words)), key=lambda index: abs(index - len(words) / 2)):
                left = textwrap.wrap(" ".join(words[:boundary]), width=42, break_long_words=False, break_on_hyphens=False)
                right = textwrap.wrap(" ".join(words[boundary:]), width=42, break_long_words=False, break_on_hyphens=False)
                if len(left) <= 2 and len(right) <= 2:
                    groups[-2:] = ["\n".join(left), "\n".join(right)]
                    break
        words_used = 0
        for group in groups:
            start = (segment["start"] + (segment["end"] - segment["start"]) * words_used / total_words) / tempo
            words_used += len(group.split())
            end = (segment["start"] + (segment["end"] - segment["start"]) * words_used / total_words) / tempo
            start_ms = max(0, round(start * 1000))
            end_ms = min(round(duration * 1000), round(end * 1000))
            if end_ms > start_ms:
                cues.append((start_ms, end_ms, group))

    def timestamp(milliseconds: int, separator: str) -> str:
        seconds, milliseconds = divmod(milliseconds, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"

    path.parent.mkdir(parents=True, exist_ok=True)
    srt = []
    vtt = ["WEBVTT\n"]
    for index, (start, end, text) in enumerate(cues, start=1):
        srt.append(f"{index}\n{timestamp(start, ',')} --> {timestamp(end, ',')}\n{text}\n")
        vtt.append(f"{timestamp(start, '.')} --> {timestamp(end, '.')}\n{text}\n")
    path.write_text("\n".join(srt), encoding="utf-8")
    path.with_suffix(".vtt").write_text("\n".join(vtt), encoding="utf-8")


def build_podcast(
    script_path: Path,
    output_mp3: Path,
    target_duration: float | None = None,
    cache_dir: Path | None = None,
    turn_pause_seconds: float = 0.38,
    calm_pause_seconds: float | None = None,
    caption_path: Path | None = None,
) -> None:
    if not API_KEY:
        raise ValueError("Set TTS_API_KEY in .env or your environment.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required. Install it and add it to PATH.")
    if target_duration is not None and (not math.isfinite(target_duration) or target_duration <= 0):
        raise ValueError("Target duration must be a positive number of seconds.")
    if not math.isfinite(turn_pause_seconds) or turn_pause_seconds <= 0:
        raise ValueError("The pause between speakers must be a positive number of seconds.")
    if calm_pause_seconds is not None and (not math.isfinite(calm_pause_seconds) or calm_pause_seconds <= 0):
        raise ValueError("The calm practice pause must be a positive number of seconds.")

    dialogue = load_dialogue(script_path)
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        short_pause = tmp_dir / "pause_short.wav"
        turn_pause = tmp_dir / "pause_turn.wav"
        generate_silence(short_pause, 0.18)
        generate_silence(turn_pause, turn_pause_seconds)
        calm_pause = tmp_dir / "pause_calm.wav"
        if calm_pause_seconds is not None:
            generate_silence(calm_pause, calm_pause_seconds)

        concat_entries = []
        clip_index = 0
        timeline = []
        source_clock = 0.0

        for idx, turn in enumerate(dialogue):
            speaker = turn["speaker"].strip().lower()
            mood = turn.get("mood", "normal").strip().lower()
            voice = turn.get("voice", f"{speaker}_{mood}").strip()
            chunks = split_into_chunks(turn["text"])

            for c_idx, chunk in enumerate(chunks):
                clip_index += 1
                clip_path = tmp_dir / f"clip_{clip_index:04d}.wav"
                cached_path = cache_dir / f"{clip_cache_key(chunk, voice, mood)}.wav" if cache_dir else None
                cached = False
                if cached_path and cached_path.exists():
                    try:
                        wav_duration(cached_path)
                    except (OSError, EOFError, wave.Error, ValueError):
                        cached_path.unlink(missing_ok=True)
                    else:
                        shutil.copyfile(cached_path, clip_path)
                        cached = True
                if not cached:
                    print(f"[{clip_index}] Generating ({voice}): {chunk[:55]}...", flush=True)
                    synthesize_chunk(chunk, voice, mood, clip_path)
                    wav_duration(clip_path)
                    if cached_path:
                        pending_path = cached_path.with_suffix(".pending.wav")
                        shutil.copyfile(clip_path, pending_path)
                        pending_path.replace(cached_path)
                clip_seconds = wav_duration(clip_path)
                print(f"[{clip_index}] {'Cached' if cached else 'Ready'} ({voice}): {clip_seconds:.2f}s", flush=True)
                timeline.append({
                    "turn": idx + 1, "speaker": speaker, "mood": mood,
                    "text": chunk, "start": source_clock, "end": source_clock + clip_seconds,
                })
                source_clock += clip_seconds
                concat_entries.append(f"file '{clip_path}'")

                if c_idx < len(chunks) - 1:
                    concat_entries.append(f"file '{short_pause}'")
                    source_clock += wav_duration(short_pause)

            if idx < len(dialogue) - 1:
                pause_path = calm_pause if mood == "calm" and calm_pause_seconds is not None else turn_pause
                concat_entries.append(f"file '{pause_path}'")
                source_clock += wav_duration(pause_path)

        concat_file = tmp_dir / "concat.txt"
        concat_file.write_text("\n".join(concat_entries), encoding="utf-8")

        merged_wav = tmp_dir / "merged.wav"
        run_ffmpeg(
            ["-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(merged_wav)],
        )

        filters = MASTERING_FILTER
        tempo = 1.0
        source_duration = wav_duration(merged_wav)
        print(f"Narration duration: {source_duration:.2f}s", flush=True)
        if target_duration is not None:
            tempo = source_duration / target_duration
            if not 0.8 <= tempo <= 1.25:
                raise ValueError(
                    f"Narration is {source_duration:.1f}s; target is {target_duration:.1f}s. "
                    "Adjust the script so the required speech tempo stays between 0.8 and 1.25. "
                    "Generated clips remain available when --cache-dir is set."
                )
            target_samples = round(target_duration * 48000)
            filters = (
                f"atempo={tempo:.10f},{filters},aresample=48000,asetpts=N/SR/TB,"
                f"apad=whole_len={target_samples},atrim=end_sample={target_samples}"
            )
            print(f"Fitting to {target_duration:.2f}s with pitch preserved (tempo {tempo:.3f}).", flush=True)

        print("Applying studio broadcast mastering...", flush=True)
        run_ffmpeg(
            [
                "-y", "-i", str(merged_wav),
                "-af", filters,
                "-ar", "48000", "-c:a", "libmp3lame", "-b:a", "192k",
                str(output_mp3),
            ],
        )
        if caption_path is not None:
            final_duration = target_duration if target_duration is not None else source_duration
            write_captions(timeline, caption_path, tempo, final_duration)
            timing = {
                "source_duration_seconds": source_duration, "duration_seconds": final_duration,
                "tempo": tempo,
                "caption_alignment": "Measured clip boundaries; cue timing within each clip is estimated by word count.",
                "segments": [{**segment, "start": segment["start"] / tempo, "end": min(final_duration, segment["end"] / tempo)} for segment in timeline],
            }
            output_mp3.with_suffix(".timeline.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
            print(f"Captions saved to: {caption_path} and {caption_path.with_suffix('.vtt')}")
        print(f"Done! Mastered podcast saved to: {output_mp3}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a mastered podcast with the Solyman TTS API.")
    parser.add_argument("script", type=Path, help="JSON conversation script")
    parser.add_argument("output", type=Path, help="Output MP3 file")
    parser.add_argument("--duration", type=float, help="Target length in seconds; preserves voice pitch")
    parser.add_argument("--cache-dir", type=Path, help="Save completed clips to resume interrupted generation")
    parser.add_argument("--turn-pause", type=float, default=0.38, help="Pause between speakers in seconds (default: 0.38)")
    parser.add_argument("--calm-pause", type=float, help="Pause after calm turns, allowing listeners to repeat")
    parser.add_argument("--captions", type=Path, help="Write SRT and VTT captions plus a clip timing report")
    args = parser.parse_args()
    try:
        build_podcast(args.script, args.output, args.duration, args.cache_dir, args.turn_pause, args.calm_pause, args.captions)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
