"""Ticketed APNG, GIF and WebP playback on the animation's presentation clock."""

import copy
import hashlib
from itertools import accumulate

from .animation_blocks import DECODE_CHOICES, DECODE_DEFAULTS, DECODE_HELP, DECODE_RANGES, local_path
from .animation_codec import MAX_BYTES, decode
from .core import Port, Result
from .images import format_image
from .paced_video import MediaPacer, PacedVideoFile
from .parameter_validation import ValidationError
from .payloads import NO_VALUE, frame
from .replay import ReplaySource


PACER_FIELDS = ("speed", "late_policy", "maximum_lateness_ms", "maximum_gap_ms")


class PacedAnimationFile(ReplaySource):
    """Release each decoded frame once, at its native presentation time."""

    type_id, title = "input.paced_animation_file", "Paced animation file"
    category, block_type, subtype = "Input", "Input", "Files"
    outputs = (Port("image"), Port("info", "data"), Port("cycle_start", "boolean"))
    defaults = {
        **{name: value for name, value in DECODE_DEFAULTS.items() if name != "preview_frame"},
        **{name: PacedVideoFile.defaults[name] for name in PACER_FIELDS},
        "path": "", "path_base": "project", "repeat": "stop",
    }
    parameter_choices = {
        **DECODE_CHOICES,
        "path_base": ("project", "working_directory"),
        "repeat": ("stop", "loop"),
        "late_policy": PacedVideoFile.parameter_choices["late_policy"],
    }
    parameter_ranges = {
        **{name: bounds for name, bounds in DECODE_RANGES.items() if name != "preview_frame"},
        **{name: PacedVideoFile.parameter_ranges[name] for name in ("speed", "maximum_lateness_ms", "maximum_gap_ms")},
    }
    parameter_help = {
        **{name: value for name, value in DECODE_HELP.items() if name != "preview_frame"},
        **{name: PacedVideoFile.parameter_help[name] for name in PACER_FIELDS},
        "repeat": "Stop after the selected frames or replay them continuously. File loop count is reported.",
    }
    preview_safe = False
    requires_serial_execution = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pacer = MediaPacer()
        self.reset_runtime()

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        if {*PACER_FIELDS, "repeat"} & self.recipe_bindings.keys():
            raise ValidationError("Animation playback controls cannot be recipe-bound")

    def reset_runtime(self):
        self._media = None
        self._selected = None
        self._sequence = {
            "settings": None, "digest": None, "next": 0, "finished": False,
            "cycle": 0, "clock": {},
        }

    def close(self):
        self._media = None
        self._selected = None
        self._sequence["clock"]["resume"] = True

    def configure_replay(self, repeat, *, rewind=False):
        super().configure_replay(repeat, rewind=rewind)
        self._sequence["clock"]["resume"] = True

    def copy_runtime_from(self, other):
        state = other._sequence
        if any(self._sequence[key] != state[key] for key in ("settings", "digest")):
            self._media = None
        self._selected = None
        self._sequence = copy.deepcopy(state)

    @property
    def exhausted(self):
        return (
            self.finite_source and self._sequence["finished"]
            and self._sequence["settings"] == {**self.parameters, **self.last_recipe_parameters}
        )

    def load_media(self):
        p, state = self.parameters, self._sequence
        path = local_path(self)
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        digest = hashlib.sha256(data).hexdigest()
        if state["digest"] is not None and digest != state["digest"]:
            raise ValidationError("Animation changed during playback; rewind before continuing")
        media, details = decode(data, p["start_frame"], p["frame_count"], p["maximum_pixels"])
        offsets = (0, *accumulate(details["durations_ms"]))
        state["digest"] = digest
        return media.frames, details, offsets, path.name

    def issue_source_ticket(self):
        self._selected = None
        p = self.parameters
        if self._sequence["settings"] != p:
            self.reset_runtime()
            self._sequence["settings"] = copy.deepcopy(p)
        state = self._sequence
        if state["finished"] or self._cancelled():
            return None
        try:
            if self._media is None:
                self._media = self.load_media()
            frames, details, offsets, filename = self._media
            index, cycle = state["next"], state["cycle"]
            stamp = cycle * offsets[-1] + offsets[index]
            pacing = {
                **{name: p[name] for name in PACER_FIELDS},
                "timing_policy": "decoder_only", "fallback_fps": 0.0,
            }
            timed = self._pacer.release(
                state["clock"], index, {"decoder_timestamp_ms": stamp, "fps": None},
                pacing, self._cancelled,
            )
            if timed is None:
                return None
            timing = timed["playback"]
            timing.update(cycle=cycle, cycle_start=index == 0, timing_policy="animation_durations")
            if timing["interval_source"] == "decoder_delta":
                timing["interval_source"] = "animation_duration"
            if cycle and index == 0 and timing["action"] == "paced":
                timing["action"] = "loop"
            frame_index = details["start_frame"] + index
            info = {
                "codec": details["codec"], "filename": filename, "frame_index": frame_index,
                "duration_ms": details["durations_ms"][index], "presentation_ms": offsets[index],
                "file_loop_count": details["loop_count"], "playback": timing,
            }
            ticket = super().issue_source_ticket()
            if self.ticket_settings["mode"] == "auto_number":
                ticket.update(
                    kind="string",
                    value=f"{filename}#{frame_index:06d}",
                    session=f"{ticket['session']}:paced-animation:{ticket['sequence']}",
                )
            self._selected = (frames[index], info)
            return ticket
        except Exception:
            state["finished"] = True
            self.close()
            raise

    def process(self, inputs):
        if self._selected is None:
            return Result(dict.fromkeys(("image", "info", "cycle_start"), NO_VALUE))
        pixels, info = self._selected
        self._selected = None
        p, state = self.parameters, self._sequence
        try:
            image = format_image(pixels.copy(), p["color_format"], p["pixel_depth"])
        except Exception:
            state["finished"] = True
            self.close()
            raise
        state["next"] += 1
        if state["next"] == len(self._media[0]):
            if self.finite_source:
                state["finished"] = True
                self.close()
            else:
                state.update(next=0, cycle=state["cycle"] + 1)
        return Result(
            {"image": image, "info": info, "cycle_start": info["playback"]["cycle_start"]},
            payloads={"image": {
                "animation_frame": info,
                "spatial": frame([image.shape[1], image.shape[0]], f"{self.id}:image"),
            }},
            message=f"Frame {info['frame_index']} · {info['duration_ms']} ms",
        )
