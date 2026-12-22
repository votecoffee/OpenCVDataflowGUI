"""Turn recorded PCM audio into a time-frequency image with OpenCV DFT."""

import wave
from pathlib import Path

import cv2
import numpy as np

from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .parameters import COLORMAPS

_WINDOWS = {
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "rectangular": np.ones,
}
_MAX_FILE_BYTES = 64 * 1024**2
_MAX_SAMPLES = 4_000_000
_MAX_COLUMNS = 4096
_MAX_DFT_VALUES = 8_388_608
_FLOOR_DBFS = -160.0


def _pcm_normalized(data, width):
    if width == 1:
        return (np.frombuffer(data, np.uint8).astype(np.float32) - 128) / 128
    if width == 3:
        triples = np.frombuffer(data, np.uint8).astype(np.int32).reshape(-1, 3)
        words = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        signed = (words ^ (1 << 23)) - (1 << 23)
    else:
        signed = np.frombuffer(data, "<i2" if width == 2 else "<i4")
    return signed.astype(np.float32) / (1 << (8 * width - 1))


def _read_wave(path, mode):
    if not path.is_file() or not 0 < path.stat().st_size <= _MAX_FILE_BYTES:
        raise ValidationError("Select a local PCM WAV file up to 64 MiB", "path")
    try:
        with wave.open(str(path), "rb") as recording:
            channels = recording.getnchannels()
            width = recording.getsampwidth()
            rate = recording.getframerate()
            count = recording.getnframes()
            if not 1 <= channels <= 8 or width not in (1, 2, 3, 4) or not 1 <= rate <= 192_000:
                raise ValidationError("Use 8-, 16-, 24- or 32-bit PCM with up to eight channels")
            if not 1 <= count <= min(30 * rate, _MAX_SAMPLES):
                raise ValidationError("WAV input must contain up to 30 seconds and 4 million frames")
            if mode == "second" and channels < 2:
                raise ValidationError("Second channel requires a multichannel WAV file", "channel")
            data = recording.readframes(count)
    except (EOFError, wave.Error) as exc:
        raise ValidationError("Unable to read uncompressed PCM WAV audio", "path") from exc
    if len(data) != count * width * channels:
        raise ValidationError("WAV sample data is truncated", "path")
    samples = _pcm_normalized(data, width).reshape(-1, channels)
    signal = samples.mean(axis=1) if mode == "mix" else samples[:, int(mode == "second")]
    return signal, rate, channels, width


class WAVSpectrogram(Block):
    type_id, title, category = "input.wav_spectrogram", "WAV spectrogram", "Input"
    block_type, subtype = "Input", "Audio"
    description = "Read a short PCM WAV file and create a time-frequency image."
    project_path_parameters = ("path",)
    outputs = (Port("image"), Port("decibels"), Port("report", "data"))
    parallel_safe = True
    defaults = {
        "path": "",
        "channel": "mix",
        "window": "hann",
        "window_samples": 1024,
        "hop_samples": 256,
        "fft_size": 0,
        "maximum_frequency_hz": 0.0,
        "display_min_dbfs": -80.0,
        "display_max_dbfs": 0.0,
        "colormap": "inferno",
    }
    parameter_choices = {
        "channel": ("mix", "first", "second"),
        "window": tuple(_WINDOWS),
        "colormap": tuple(COLORMAPS),
    }
    parameter_ranges = {
        "window_samples": NumericRange(8, 8192, whole=True),
        "hop_samples": NumericRange(1, 8192, whole=True),
        "fft_size": NumericRange(8, 8192, whole=True, zero_allowed=True),
        "maximum_frequency_hz": NumericRange(0, 192_000),
        "display_min_dbfs": NumericRange(_FLOOR_DBFS, 20),
        "display_max_dbfs": NumericRange(_FLOOR_DBFS, 20),
    }
    parameter_help = {
        "path": "PCM WAV file path. Relative paths resolve from the saved project.",
        "channel": "Average all stored channels or select the first or second.",
        "window": "Apply this taper to each complete frame before the FFT.",
        "window_samples": "Analysis frame length. Longer windows separate closer frequencies.",
        "hop_samples": "Advance between frame starts. Must be at most the window length.",
        "fft_size": "Zero uses the window length. A larger size zero-pads each frame.",
        "maximum_frequency_hz": "Limit displayed and emitted bins. Zero keeps all positive bins and DC.",
        "display_min_dbfs": "Lower color scale bound. Numerical dBFS values retain their scale.",
        "display_max_dbfs": "Upper color scale bound. Numerical dBFS values retain their scale.",
        "colormap": "OpenCV palette for the preview image.",
    }
    output_help = {
        "image": "Color preview. Time runs left to right and frequency increases upwards.",
        "decibels": "Float32 one-sided amplitude in dBFS, on the same grid as the preview.",
        "report": "Audio format, time and frequency calibration, and the largest retained bin.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str):
            raise ValidationError("WAV path must be text", "path")
        if int(p["hop_samples"]) > int(p["window_samples"]):
            raise ValidationError("Hop must not exceed the window length", "hop_samples")
        if p["fft_size"] and int(p["fft_size"]) < int(p["window_samples"]):
            raise ValidationError("FFT size must be at least the window length", "fft_size")
        if float(p["display_min_dbfs"]) >= float(p["display_max_dbfs"]):
            raise ValidationError("Display maximum must exceed minimum", "display_max_dbfs")

    def process(self, inputs):
        p = self.parameters
        path = Path(p["path"])
        if not path.is_absolute():
            if self.project_dir is None:
                raise ValidationError("Save the project before using a relative WAV path", "path")
            path = self.project_dir / path
        signal, rate, channels, width = _read_wave(path, p["channel"])
        length, hop = int(p["window_samples"]), int(p["hop_samples"])
        nfft = int(p["fft_size"]) or length
        if signal.size < length:
            raise ValidationError("Recording is shorter than the analysis window", "window_samples")
        columns = 1 + (signal.size - length) // hop
        if columns > _MAX_COLUMNS or columns * nfft > _MAX_DFT_VALUES:
            raise ValidationError("Spectrogram exceeds its frame budget. Increase hop or shorten WAV.")

        window = _WINDOWS[p["window"]](length).astype(np.float32)
        frames = np.zeros((columns, nfft), np.float32)
        frames[:, :length] = np.lib.stride_tricks.sliding_window_view(signal, length)[::hop] * window
        spectrum = cv2.dft(frames, flags=cv2.DFT_ROWS | cv2.DFT_COMPLEX_OUTPUT)
        bins = spectrum[:, :nfft // 2 + 1]
        amplitude = cv2.magnitude(bins[:, :, 0], bins[:, :, 1]) / window.sum()
        amplitude[:, 1:] *= 2
        if nfft % 2 == 0:
            amplitude[:, -1] *= 0.5
        bin_hz = rate / nfft
        maximum = float(p["maximum_frequency_hz"])
        top_bin = min(int(maximum / bin_hz), nfft // 2) if maximum else nfft // 2
        retained = amplitude[:, :top_bin + 1]
        dbfs = 20 * np.log10(np.maximum(retained, 1e-8))
        decibels = np.ascontiguousarray(np.maximum(dbfs, _FLOOR_DBFS).T[::-1])
        low, high = float(p["display_min_dbfs"]), float(p["display_max_dbfs"])
        levels = np.rint(np.clip((decibels - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        image = cv2.applyColorMap(levels, COLORMAPS[p["colormap"]])
        top_hz = top_bin * bin_hz
        left_s = (length - 1) / (2 * rate)
        step_s = hop / rate
        row, column = divmod(int(decibels.argmax()), columns)
        peak = float(decibels[row, column])
        has_peak = peak > _FLOOR_DBFS
        return Result(
            {
                "image": ImageArray(image, "bgr"),
                "decibels": ImageArray(decibels, "gray"),
                "report": {
                    "filename": path.name,
                    "sample_rate_hz": rate,
                    "pcm_bits": width * 8,
                    "source_channels": channels,
                    "channel": p["channel"],
                    "duration_seconds": signal.size / rate,
                    "window_samples": length,
                    "fft_size": nfft,
                    "image_size": [columns, top_bin + 1],
                    "time_at_left_seconds": left_s,
                    "time_step_seconds": step_s,
                    "frequency_at_top_hz": top_hz,
                    "frequency_step_hz": bin_hz,
                    "peak_frequency_hz": (top_bin - row) * bin_hz if has_peak else None,
                    "peak_time_seconds": left_s + column * step_s if has_peak else None,
                    "peak_dbfs": peak if has_peak else None,
                },
            },
            message=f"{columns} windows · {bin_hz:g} Hz per row",
        )
