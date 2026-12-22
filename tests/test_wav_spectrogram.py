"""Qualification of PCM scaling, STFT calibration and the real audio replay."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from opencv_dataflow.audio_spectrogram import WAVSpectrogram, _pcm_normalized
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


class WAVSpectrogramTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "tone.wav"

    def write_pcm16(self, samples, *, rate=8_000, channels=1):
        with wave.open(str(self.path), "wb") as stream:
            stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(np.asarray(samples, dtype="<i2").tobytes())

    def read(self, **parameters):
        tool = WAVSpectrogram(parameters={"path": str(self.path), **parameters})
        result = tool.execute({})
        self.assertIsNotNone(result, tool.error)
        return result.outputs

    def test_bin_centered_tone_has_calibrated_scale_and_time(self):
        samples = np.rint(16384 * np.sin(2 * np.pi * np.arange(768) / 8))
        self.write_pcm16(samples)
        outputs = self.read(window="rectangular", window_samples=256, hop_samples=128)
        report = outputs["report"]
        self.assertEqual(report["image_size"], [5, 129])
        self.assertEqual(report["frequency_at_top_hz"], 4000.0)
        self.assertEqual(report["frequency_step_hz"], 31.25)
        self.assertEqual(report["time_step_seconds"], 0.016)
        self.assertEqual(report["peak_frequency_hz"], 1000.0)
        self.assertAlmostEqual(report["time_at_left_seconds"], 127.5 / 8000)
        np.testing.assert_allclose(outputs["decibels"][96], 20 * np.log10(0.5), atol=5e-4)

    def test_odd_fft_and_channel_selection_match_numpy(self):
        rng = np.random.default_rng(440)
        samples = rng.integers(-20_000, 20_000, (512, 2), dtype=np.int16)
        self.write_pcm16(samples, channels=2)
        outputs = self.read(
            channel="second", window="hamming", window_samples=127,
            hop_samples=31, fft_size=255, maximum_frequency_hz=1250.0,
        )
        frames = np.lib.stride_tricks.sliding_window_view(samples[:, 1] / 32768.0, 127)[::31]
        window = np.hamming(127)
        expected = abs(np.fft.rfft(frames * window, n=255)) / window.sum()
        expected[:, 1:] *= 2
        keep = int(1250 * 255 / 8000) + 1
        expected = (20 * np.log10(np.maximum(expected[:, :keep], 1e-8))).T[::-1]
        np.testing.assert_allclose(outputs["decibels"], expected, atol=5e-4)

    def test_native_pcm_precision_and_cancelled_downmix(self):
        for width, data in (
            (1, b"\x00\x80\xc0"),
            (2, np.array([-32768, 0, 16384], dtype="<i2").tobytes()),
            (3, b"\x00\x00\x80\x00\x00\x00\x00\x00\x40"),
            (4, np.array([-2**31, 0, 2**30], dtype="<i4").tobytes()),
        ):
            with self.subTest(width=width):
                np.testing.assert_array_equal(_pcm_normalized(data, width), [-1.0, 0.0, 0.5])
        a = np.tile([4096, -4096], 128)
        self.write_pcm16(np.column_stack((a, -a)), channels=2)
        outputs = self.read(window_samples=64, hop_samples=32)
        np.testing.assert_array_equal(outputs["decibels"], -160.0)
        self.assertIsNone(outputs["report"]["peak_frequency_hz"])

    def test_truncated_wav_and_resource_limit_withhold_results(self):
        self.write_pcm16(np.zeros(8_192, dtype=np.int16))
        tool = WAVSpectrogram(parameters={
            "path": str(self.path), "window_samples": 64, "hop_samples": 1,
        })
        self.assertIsNone(tool.execute({}))
        self.assertIn("frame budget", tool.error)
        self.assertFalse(tool.current_emissions)

        valid = WAVSpectrogram(parameters={"path": str(self.path)})
        self.assertIsNotNone(valid.execute({}))
        data = self.path.read_bytes()
        self.path.write_bytes(data[:-32])
        self.assertIsNone(valid.execute({}))
        self.assertIn("truncated", valid.error)
        self.assertFalse(valid.current_emissions)

    def test_real_recording_has_calibrated_preview_and_numeric_output(self):
        path = (
            Path(__file__).resolve().parents[1] / "examples" / "OpenCV Python Samples"
            / "wav_spectrogram" / "project.json"
        )
        graph = Graph.load(path, builtin_registry())
        try:
            graph.run()
            results = graph.blocks["spectrogram"].last_result.outputs
            report = results["report"]
            self.assertEqual(report["sample_rate_hz"], 16000)
            self.assertEqual(report["frequency_step_hz"], 15.625)
            self.assertEqual(report["frequency_at_top_hz"], 4000.0)
            self.assertEqual(results["image"].shape[:2], results["decibels"].shape)
            self.assertGreater(report["duration_seconds"], 11.0)
            self.assertEqual(graph.blocks["filmstrip"].state, "pass")
        finally:
            graph.close()
