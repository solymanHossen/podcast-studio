import contextlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import requests

import podcast_engine as engine


def audio_response() -> requests.Response:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * n / 24000)))
            for n in range(7200)
        ))
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "audio/wav"
    response._content = buffer.getvalue()
    return response


class ChunkingTests(unittest.TestCase):
    def test_long_sentences_stay_within_limit_without_losing_words(self):
        text = " ".join(["podcast"] * 100)
        chunks = engine.split_into_chunks(text, max_chars=40)
        self.assertTrue(all(0 < len(chunk) <= 40 for chunk in chunks))
        self.assertEqual(" ".join(chunks), text)

    def test_unbroken_text_stays_within_limit(self):
        text = "ক" * 500
        chunks = engine.split_into_chunks(text)
        self.assertTrue(all(len(chunk) <= 220 for chunk in chunks))
        self.assertEqual("".join(chunks), text)

    def test_bengali_sentence_boundaries(self):
        self.assertEqual(
            engine.split_into_chunks("হ্যালো। কেমন আছো? ভালো।", max_chars=12),
            ["হ্যালো।", "কেমন আছো?", "ভালো।"],
        )

    def test_empty_text_and_invalid_limit(self):
        self.assertEqual(engine.split_into_chunks(" \n "), [])
        with self.assertRaises(ValueError):
            engine.split_into_chunks("hello", max_chars=0)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.key_patch = patch.object(engine, "API_KEY", "test-key")
        self.key_patch.start()
        self.addCleanup(self.key_patch.stop)

    def write_script(self, data):
        path = self.directory / "script.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    @patch.object(engine, "run_ffmpeg")
    @patch.object(engine.requests, "post")
    def test_request_uses_the_server_contract(self, post, ffmpeg):
        post.return_value = audio_response()
        engine.synthesize_chunk("Hello!", "chris_excited", "excited", self.directory / "clip.wav")
        args, kwargs = post.call_args
        self.assertEqual(args, (engine.API_URL,))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"], {
            "text": "Hello!", "voice": "chris_excited",
            "exaggeration": 0.65, "cfg_weight": 0.35,
        })
        self.assertFalse(kwargs["allow_redirects"])
        ffmpeg.assert_called_once()
        self.assertFalse((self.directory / "clip.raw").exists())

    @patch.object(engine, "run_ffmpeg")
    @patch.object(engine.requests, "post")
    def test_http_errors_do_not_reach_audio_processing(self, post, ffmpeg):
        for status in (302, 401, 403, 404, 422, 429, 500):
            with self.subTest(status=status):
                response = audio_response()
                response.status_code = status
                post.return_value = response
                with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                    engine.synthesize_chunk("Hello", "chris_normal", "normal", self.directory / "clip.wav")
        ffmpeg.assert_not_called()

    @patch.object(engine.requests, "post")
    def test_connection_and_timeout_errors_are_readable(self, post):
        for error, message in (
            (requests.Timeout(), "timed out"),
            (requests.ConnectionError(), "Could not connect"),
        ):
            with self.subTest(error=type(error).__name__):
                post.side_effect = error
                with self.assertRaisesRegex(RuntimeError, message):
                    engine.synthesize_chunk("Hello", "chris_normal", "normal", self.directory / "clip.wav")

    @patch.object(engine, "run_ffmpeg")
    @patch.object(engine.requests, "post")
    def test_empty_or_json_responses_are_rejected(self, post, ffmpeg):
        for content, content_type in ((b"", "audio/wav"), (b'{"error":"failed"}', "application/json")):
            with self.subTest(content_type=content_type):
                response = audio_response()
                response._content = content
                response.headers["Content-Type"] = content_type
                post.return_value = response
                with self.assertRaisesRegex(RuntimeError, "no audio"):
                    engine.synthesize_chunk("Hello", "chris_normal", "normal", self.directory / "clip.wav")
        ffmpeg.assert_not_called()

    @patch.object(engine, "run_ffmpeg", side_effect=RuntimeError("conversion failed"))
    @patch.object(engine.requests, "post")
    def test_raw_audio_is_cleaned_up_when_conversion_fails(self, post, ffmpeg):
        post.return_value = audio_response()
        with self.assertRaisesRegex(RuntimeError, "conversion failed"):
            engine.synthesize_chunk("Hello", "chris_normal", "normal", self.directory / "clip.wav")
        self.assertFalse((self.directory / "clip.raw").exists())

    def test_invalid_dialogue_is_rejected(self):
        for dialogue in (
            [], {}, [None], [{"speaker": "chris"}],
            [{"speaker": " ", "text": "hello"}],
            [{"speaker": "chris", "text": " "}],
            [{"speaker": "chris", "text": 123}],
            [{"speaker": "chris", "text": "hello", "mood": "unknown"}],
            [{"speaker": "chris", "text": "hello", "mood": None}],
            [{"speaker": "chris", "text": "hello", "voice": ""}],
        ):
            with self.subTest(dialogue=dialogue):
                with self.assertRaises(ValueError):
                    engine.load_dialogue(self.write_script(dialogue))

    @patch.object(engine.requests, "post")
    def test_written_laughter_is_rejected_before_any_api_request(self, post):
        for text in ("Haha, hello!", "Ha ha, exactly.", "Hehe!", "LOL", "[laughs] Hello.", "(chuckles) Hi."):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "laughter"):
                    engine.load_dialogue(self.write_script([{"speaker": "chris", "text": text}]))
                with self.assertRaisesRegex(ValueError, "laughter"):
                    engine.request_speech(text, "chris_normal", "normal")
        post.assert_not_called()

    @patch.object(engine.requests, "post")
    def test_missing_key_is_rejected_before_a_request(self, post):
        with patch.object(engine, "API_KEY", ""):
            with self.assertRaisesRegex(ValueError, "TTS_API_KEY"):
                engine.synthesize_chunk("Hello", "chris_normal", "normal", self.directory / "clip.wav")
        post.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe required")
    @patch.object(engine.requests, "post")
    def test_complete_pipeline_exports_a_playable_mp3(self, post):
        post.return_value = audio_response()
        script = self.write_script([
            {"speaker": " Chris ", "mood": " Excited ", "text": "Hello! " * 40},
            {"speaker": "Host", "voice": "jessica_calm", "mood": "calm", "text": "Welcome."},
        ])
        output = self.directory / "nested" / "podcast.mp3"
        cache_dir = self.directory / "cache"
        with contextlib.redirect_stdout(io.StringIO()):
            engine.build_podcast(script, output, target_duration=1.5, cache_dir=cache_dir)
        self.assertGreater(post.call_count, 2)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["voice"], "chris_excited")
        self.assertEqual(post.call_args_list[-1].kwargs["json"]["voice"], "jessica_calm")
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-show_frames", "-of", "json", str(output)],
            capture_output=True, text=True, check=True,
        )
        metadata = json.loads(result.stdout)
        self.assertEqual(metadata["streams"][0]["codec_name"], "mp3")
        self.assertEqual(metadata["streams"][0]["sample_rate"], "48000")
        self.assertAlmostEqual(float(metadata["format"]["duration"]), 1.5, delta=0.08)
        decoded_samples = sum(frame["nb_samples"] for frame in metadata["frames"])
        self.assertEqual(decoded_samples, 72000)
        self.assertEqual(len(list(cache_dir.glob("*.wav"))), post.call_count)
        calls_before_resume = post.call_count
        with contextlib.redirect_stdout(io.StringIO()):
            engine.build_podcast(script, output, target_duration=1.5, cache_dir=cache_dir)
        self.assertEqual(post.call_count, calls_before_resume)

    @patch.object(engine.requests, "post")
    def test_invalid_target_duration_is_rejected_before_generation(self, post):
        script = self.write_script([{"speaker": "chris", "text": "Hello"}])
        for duration in (0, -1, float("nan"), float("inf")):
            with self.subTest(duration=duration):
                with self.assertRaisesRegex(ValueError, "duration"):
                    engine.build_podcast(script, self.directory / "output.mp3", target_duration=duration)
        post.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    @patch.object(engine.requests, "post")
    def test_unrealistic_duration_is_rejected_and_completed_clips_are_kept(self, post):
        post.return_value = audio_response()
        script = self.write_script([{"speaker": "chris", "text": "Hello"}])
        output = self.directory / "output.mp3"
        cache_dir = self.directory / "cache"
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Adjust the script"):
                engine.build_podcast(script, output, target_duration=300, cache_dir=cache_dir)
        self.assertEqual(len(list(cache_dir.glob("*.wav"))), 1)
        self.assertFalse(output.exists())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    @patch.object(engine.requests, "post")
    def test_captions_follow_audio_and_leave_shadowing_pauses_clear(self, post):
        post.return_value = audio_response()
        script = self.write_script([
            {"speaker": "chris", "mood": "calm", "text": "Give me a second to think."},
            {"speaker": "jessica", "text": "Of course. Take your time."},
        ])
        output = self.directory / "audio.mp3"
        captions = self.directory / "captions.srt"
        with contextlib.redirect_stdout(io.StringIO()):
            engine.build_podcast(script, output, calm_pause_seconds=1.0, caption_path=captions)
        timing = json.loads(output.with_suffix(".timeline.json").read_text())
        first, second = timing["segments"]
        self.assertAlmostEqual(second["start"] - first["end"], 1.0, places=4)
        self.assertIn("Give me a second to think.", captions.read_text())
        self.assertIn("00:00:01,", captions.read_text())
        self.assertTrue(captions.with_suffix(".vtt").read_text().startswith("WEBVTT\n\n"))

    def test_caption_timing_scales_with_tempo_and_preserves_every_word(self):
        text = "A friendly conversation can give you room to listen, think, and find the words you want to say."
        captions = self.directory / "captions.srt"
        engine.write_captions([
            {"text": text, "start": 2.0, "end": 8.0},
        ], captions, tempo=0.5, duration=16.0)
        result = captions.read_text()
        self.assertIn("00:00:04,000", result)
        self.assertIn("00:00:16,000", result)
        spoken_lines = [line for line in result.splitlines() if line and not line.isdigit() and " --> " not in line]
        self.assertEqual(" ".join(spoken_lines), text)
        self.assertTrue(all(len(line) <= 42 for line in spoken_lines))


if __name__ == "__main__":
    unittest.main()
