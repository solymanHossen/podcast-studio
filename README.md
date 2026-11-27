# Podcast Studio

Generate a mastered MP3 from a JSON conversation using the Solyman TTS API.
Python 3.10+ and FFmpeg on PATH are required.

Set up Python dependencies and local credentials first:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Set `TTS_API_KEY` in `.env`. Credentials, generated audio, episode folders, and
caches are ignored by Git and remain local.

The preferred Talkify workflow uses the original TTS output with only a fixed
speed change to `0.85x`. It saves the exact API response bytes, joins the native
audio without trimming or resampling, and applies only FFmpeg's `atempo` filter.
Mastering is disabled and the original volume is retained. The WAV keeps the
service's native sample format; an MP3 and synchronized captions are also
produced. The joined original recording is included for comparison.

Talkify scripts must not include written laughter or laugh directions. The
script loader and TTS request function reject these before generating speech.

```bash
mkdir -p episodes/example
cp example_script.json episodes/example/script.json
.venv/bin/python natural_podcast.py episodes/example/script.json episodes/example/originals.json --render episodes/example --speed 0.85
```

Original responses are cached separately in `.tts_originals/` and can be reused
after interruption. Optional constant-gain mastering requires `--mastering`.
Use `--render-only` with `--render` to render a completed response manifest.
The original mastering workflow below remains available for existing scripts.

```bash
.venv/bin/python podcast_engine.py example_script.json output.mp3
```

The supplied credentials are stored in the local, ignored `.env` file. For a new
installation, copy `.env.example` to `.env` and set `TTS_API_KEY`. Environment
variables override `.env`; the file is loaded beside `podcast_engine.py`, even
when the command runs from another directory.

Scripts contain a non-empty JSON array. Each turn requires `speaker` and `text`;
`mood` defaults to `normal` and accepts `normal`, `excited`, or `calm`. The server
currently provides those three moods for `chris` and `jessica`. See
`example_script.json` for a two-speaker conversation. An optional `voice` field
selects an exact API voice name instead of combining `speaker` and `mood`.

The engine sends `text`, `voice`, `exaggeration`, and `cfg_weight` to
`https://tts.solyman.me/v1/audio/speech` with Bearer authentication. It splits long
turns, normalizes clips to mono 24 kHz WAV, adds pauses, and applies mastering
before exporting a 48 kHz, 192 kbps MP3.

For a five-minute episode, write roughly 650–750 spoken words and use:

```bash
.venv/bin/python podcast_engine.py your_script.json output.mp3 --duration 300 --cache-dir .podcast_cache
```

The engine measures the generated narration and adjusts tempo while preserving
voice pitch. It requires a tempo between 0.8 and 1.25 to keep delivery natural;
if the script is too short or long, adjust the text and run again. Completed
clips are cached by their text, voice, and synthesis settings, so unchanged
segments do not need another API request. Audio requests allow up to five
minutes for the server to respond.

For a more relaxed conversation, use a shorter script and `--turn-pause 0.72`
to leave longer pauses between speakers while keeping the requested duration.

Use `--captions captions.srt` to create SRT and VTT subtitles with an audio
timing report. Caption timing follows the measured generated clips; shorter
cues within a clip use estimated word timing. `--calm-pause 2.6` leaves time
after calm turns for listeners to repeat during shadowing practice.

Channel deliveries belong in `~/Downloads/Talkify English Podcast/`, with a
separate folder for each audio containing its MP3, captions, and JSON script.

Package a completed recording into that channel folder with:

```bash
.venv/bin/python package_episode.py episodes/example --title "Example Recording"
```

The source folder must contain `audio.mp3`, `captions.srt`, `captions.vtt`, and
`script.json`. A transcript and production report are included when available.

Run the local checks without calling the live API:

```bash
.venv/bin/python -m unittest discover -s tests -v
```
