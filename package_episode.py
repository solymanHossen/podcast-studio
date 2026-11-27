"""Put a completed Talkify recording and its captions in the Downloads library."""

import argparse
from pathlib import Path
import shutil


def package_episode(source: Path, title: str, root: Path | None = None) -> Path:
    title = title.strip()
    if not title or title in {".", ".."} or "/" in title or "\\" in title:
        raise ValueError("Use a title that fits in one folder name.")
    required = ("audio.mp3", "captions.srt", "captions.vtt", "script.json")
    optional = ("audio.wav", "tts_original_1x.wav", "transcript.txt", "production_report.json")
    for name in required:
        path = source / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Finish generating the recording and captions first: missing {name}.")
    root = root if root is not None else Path.home() / "Downloads" / "Talkify English Podcast"
    destination = root / title
    destination.mkdir(parents=True, exist_ok=True)
    for name in (*required, *optional):
        path = source / name
        if path.is_file() and path.resolve() != (destination / name).resolve():
            shutil.copy2(path, destination / name)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder containing audio.mp3, captions.srt, captions.vtt, and script.json")
    parser.add_argument("--title", required=True, help="Title for this recording's folder")
    parser.add_argument("--root", type=Path, help="Override the channel folder in Downloads")
    args = parser.parse_args()
    try:
        destination = package_episode(args.source, args.title, args.root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Saved recording and captions to: {destination}")
