from array import array
import contextlib
import hashlib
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

import natural_podcast as natural


def native_float_wav() -> bytes:
    rate = 24000
    samples = [0.1 * math.sin(2 * math.pi * 440 * index / rate) if 0.3 <= index / rate < 2.3 else 0.0 for index in range(int(rate * 2.6))]
    data = struct.pack(f"<{len(samples)}f", *samples)
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data


def decode_float(path: Path, audio_filter: str | None = None) -> array:
    command = ["ffmpeg", "-v", "error", "-i", str(path)]
    if audio_filter:
        command += ["-af", audio_filter]
    result = subprocess.run([*command, "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"], capture_output=True, check=True)
    samples = array("f")
    samples.frombytes(result.stdout)
    return samples


class GainTests(unittest.TestCase):
    def test_gain_reaches_the_target_when_peak_headroom_allows(self):
        self.assertAlmostEqual(natural.transparent_gain({"integrated_lufs": -22, "true_peak_dbtp": -10}), 6)

    def test_gain_preserves_peak_headroom_without_compressing(self):
        self.assertAlmostEqual(natural.transparent_gain({"integrated_lufs": -24, "true_peak_dbtp": -5}), 3.5)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe required")
class NaturalAudioTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.script = self.folder / "script.json"
        self.script.write_text(json.dumps([{"speaker": "chris", "mood": "normal", "text": "Let's take our time."}]))
        self.manifest = self.folder / "originals.json"
        self.cache = self.folder / "cache"

    @patch.object(natural.engine, "request_speech")
    def test_capture_preserves_the_exact_response_and_reuses_originals(self, request):
        original = native_float_wav()
        request.return_value = original
        with contextlib.redirect_stdout(io.StringIO()):
            manifest = natural.collect_originals(self.script, self.cache, self.manifest)
            natural.collect_originals(self.script, self.cache, self.manifest)
        request.assert_called_once()
        saved = Path(manifest["clips"][0]["path"])
        self.assertEqual(saved.read_bytes(), original)
        self.assertEqual(manifest["clips"][0]["sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(manifest["clips"][0]["sample_format"], "flt")

    @patch.object(natural.engine, "request_speech")
    def test_render_preserves_native_format_pitch_silence_and_linear_gain(self, request):
        request.return_value = native_float_wav()
        output = self.folder / "recording"
        with contextlib.redirect_stdout(io.StringIO()):
            natural.collect_originals(self.script, self.cache, self.manifest)
            report = natural.render_episode(self.script, self.manifest, output, speed=0.85, mastering=True)
        info = report["delivered_wav"]
        self.assertEqual((info["sample_rate"], info["channels"], info["sample_format"]), (24000, 1, "flt"))
        self.assertAlmostEqual(info["duration_seconds"], 2.6 / 0.85, delta=0.06)
        original = decode_float(output / "tts_original_1x.wav")
        self.assertEqual(original, decode_float(Path(json.loads(self.manifest.read_text())["clips"][0]["path"])))
        rendered = decode_float(output / "audio.wav")
        self.assertLess(max(abs(value) for value in rendered[:3600]), 0.001)
        middle = rendered[19200:43200]
        crossings = sum(left <= 0 < right for left, right in zip(middle, middle[1:]))
        self.assertAlmostEqual(crossings, 440, delta=2)
        speed_only = decode_float(output / "tts_original_1x.wav", "atempo=0.85")
        self.assertEqual(len(rendered), len(speed_only))
        gain = 10 ** (report["mastering"]["gain_db"] / 20)
        self.assertLess(max(abs(actual - sample * gain) for actual, sample in zip(rendered, speed_only)), 0.000001)
        self.assertTrue((output / "audio.mp3").is_file())
        self.assertTrue((output / "captions.srt").is_file())
        self.assertEqual(report["speed"], 0.85)

    @patch.object(natural, "measure_loudness", side_effect=AssertionError("No mastering in the default workflow"))
    @patch.object(natural.engine, "request_speech")
    def test_default_output_matches_only_original_tts_plus_tempo_change(self, request, measure):
        request.return_value = native_float_wav()
        output = self.folder / "recording"
        with contextlib.redirect_stdout(io.StringIO()):
            natural.collect_originals(self.script, self.cache, self.manifest)
            report = natural.render_episode(self.script, self.manifest, output, speed=0.85)
        original_at_requested_speed = decode_float(output / "tts_original_1x.wav", "atempo=0.85")
        self.assertEqual(decode_float(output / "audio.wav"), original_at_requested_speed)
        self.assertFalse(report["mastering"]["enabled"])
        self.assertEqual(report["mastering"]["gain_db"], 0.0)
        measure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
