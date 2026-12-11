"""Generate a ticketed, repeatable planar target with exact frame geometry."""

import copy
import math

import cv2
import numpy as np

from .core import Port, Result
from .features import overlay_image
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, frame
from .processing import image_value
from .replay import ReplaySource

MAX_IMAGE_PIXELS = 2_097_152


def check_size(width, height, field):
    if min(width, height) < 2 or max(width, height) > 8192 or width * height > MAX_IMAGE_PIXELS:
        raise ValidationError(
            "Use dimensions of 2–8192 pixels and no more than 2,097,152 pixels per image", field
        )


def display_input(value, field):
    source = image_value(value)
    check_size(source.shape[1], source.shape[0], field)
    return overlay_image(value)


def target_texture(width, height):
    rows, cols = np.ogrid[:height, :width]
    tiles = (rows * 6 // height + cols * 8 // width) % 2
    gray = (168 + 66 * tiles).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def target_projection(source_size, scene_size, p, index):
    width, height = source_size
    corners = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    phase = math.tau * (index % int(p["cycle_frames"])) / int(p["cycle_frames"])
    sine, cosine = math.sin(phase), math.cos(phase)
    center = (np.array(scene_size, dtype=np.float64) - 1) / 2
    center += [float(p["travel_x"]) * cosine, float(p["travel_y"]) * sine]
    local = corners.astype(np.float64) - (np.array(source_size) - 1) / 2
    local[:, 0] *= 1 + float(p["keystone"]) * sine * np.array([-1, -1, 1, 1])
    angle = float(p["rotation_degrees"]) * sine
    scale = 1 + float(p["scale_amplitude"]) * cosine
    rotation = cv2.getRotationMatrix2D((0, 0), angle, scale)[:, :2]
    projected = (local @ rotation.T + center).astype(np.float32)
    return cv2.getPerspectiveTransform(corners, projected), projected


class SyntheticPlanarScene(ReplaySource):
    """Render a moving target for repeatable video and inspection tests."""

    type_id, title = "input.synthetic_planar_scene", "Synthetic planar target"
    category = block_type = "Input"
    subtype = "Video"
    inputs = (
        Port("background", required=False, required_when_connected=True),
        Port("target", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("foreground_mask"),
        Port("transform", "data"),
        Port("frame_index", "integer"),
        Port("info", "data"),
    )
    defaults = {
        "width": 208,
        "height": 144,
        "target_width": 88,
        "target_height": 60,
        "background_gray": 40,
        "frame_count": 16,
        "cycle_frames": 16,
        "fps": 20.0,
        "travel_x": 82.0,
        "travel_y": 28.0,
        "rotation_degrees": 22.0,
        "scale_amplitude": 0.12,
        "keystone": 0.18,
        "noise_sigma": 2.0,
        "seed": 69,
        "repeat": "stop",
    }
    parameter_choices = {"repeat": ("stop", "loop")}
    parameter_ranges = {
        **{
            key: NumericRange(2, 8192, whole=True)
            for key in ("width", "height", "target_width", "target_height")
        },
        "background_gray": NumericRange(0, 255, whole=True),
        "frame_count": NumericRange(1, 4096, whole=True),
        "cycle_frames": NumericRange(2, 4096, whole=True),
        "fps": NumericRange(0.01, 1000),
        "travel_x": NumericRange(0, 4096),
        "travel_y": NumericRange(0, 4096),
        "rotation_degrees": NumericRange(0, 180),
        "scale_amplitude": NumericRange(0, 0.8),
        "keystone": NumericRange(0, 0.7),
        "noise_sigma": NumericRange(0, 80),
        "seed": NumericRange(0, 2**32 - 1, whole=True),
    }
    parameter_help = {
        "width": "Generated background width when no background image is connected.",
        "height": "Generated background height when no background image is connected.",
        "target_width": "Generated checkerboard width when no target image is connected.",
        "target_height": "Generated checkerboard height when no target image is connected.",
        "background_gray": "Generated background intensity on a 0–255 scale.",
        "frame_count": "Frames in the clip before stopping or repeating from its first pose.",
        "cycle_frames": "Frames per complete revolution of the elliptical motion.",
        "fps": "Nominal frame rate for simulated timestamps. No wall-clock pacing is applied.",
        "travel_x": "Horizontal distance from the center to the path extremum in pixels.",
        "travel_y": "Vertical distance from the center to the path extremum in pixels.",
        "rotation_degrees": "Maximum rotation in either direction, in degrees.",
        "scale_amplitude": "Scale varies from 1 minus this value to 1 plus this value.",
        "keystone": "Opposite fractional changes in width at the top and bottom target edges.",
        "noise_sigma": "Standard deviation of independent noise in 8-bit channel samples.",
        "seed": "Random seed. The same clip index produces the same noise after rewind or loop.",
        "repeat": "Stop after Frame count or loop. Run All and Continuous can override this.",
    }
    input_help = {
        "background": "Optional fixed backdrop. Sets the scene size and converts to display BGR8.",
        "target": "Optional opaque texture. Sets the target size and converts to display BGR8.",
    }
    output_help = {
        "image": "BGR8 synthetic video frame.",
        "foreground_mask": "Binary uint8 mask of the visible opaque target in the scene grid.",
        "transform": "3×3 source_to_target homography from texture pixels into the scene.",
        "frame_index": "Zero-based clip index. It repeats when looping.",
        "info": "Clip and sequence indices, nominal time, projected corners and visible pixels.",
    }
    preview_safe = False
    requires_serial_execution = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        check_size(int(p["width"]), int(p["height"]), "width")
        check_size(int(p["target_width"]), int(p["target_height"]), "target_width")
        if "repeat" in self.recipe_bindings:
            raise ValidationError("Repeat is a run setting and cannot be recipe-bound", "repeat")

    def reset_runtime(self):
        self._sequence = {"settings": None, "emitted": 0, "finished": False}

    def copy_runtime_from(self, other):
        self._sequence = copy.deepcopy(other._sequence)

    @property
    def exhausted(self):
        return (
            self.finite_source and self._sequence["finished"]
            and self._sequence["settings"] == {**self.parameters, **self.last_recipe_parameters}
        )

    def issue_source_ticket(self):
        if self._sequence["settings"] != self.parameters:
            self.reset_runtime()
            self._sequence["settings"] = self.parameters.copy()
        if self._sequence["finished"] or self._cancelled():
            return None
        return super().issue_source_ticket()

    def process(self, inputs):
        if self._source_ticket is None:
            return Result({port.name: NO_VALUE for port in self.outputs})

        p, state = self.parameters, self._sequence
        loop, index = divmod(state["emitted"], int(p["frame_count"]))
        if "background" in inputs:
            scene = display_input(inputs["background"], "background")
        else:
            scene = np.full(
                (int(p["height"]), int(p["width"]), 3), int(p["background_gray"]), np.uint8
            )
        if "target" in inputs:
            texture = display_input(inputs["target"], "target")
        else:
            texture = target_texture(int(p["target_width"]), int(p["target_height"]))
        scene_size = scene.shape[1::-1]
        source_size = texture.shape[1::-1]
        matrix, corners = target_projection(source_size, scene_size, p, index)

        mask = cv2.warpPerspective(
            np.full(texture.shape[:2], 255, np.uint8), matrix, scene_size,
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
        )
        warped = cv2.warpPerspective(
            texture, matrix, scene_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        cv2.copyTo(warped, mask, scene)
        sigma = float(p["noise_sigma"])
        if sigma:
            seed = np.random.SeedSequence([int(p["seed"]), index])
            rng = np.random.default_rng(seed)
            samples = rng.standard_normal(scene.shape, dtype=np.float32)
            samples *= sigma
            samples += scene
            scene = np.rint(np.clip(samples, 0, 255)).astype(np.uint8)

        transform = {
            "model": "image_transform_v1",
            "source_size": list(source_size),
            "target_size": list(scene_size),
            "source_to_target": matrix.tolist(),
        }
        fps = float(p["fps"])
        info = {
            "source": "synthetic_planar_scene",
            "frame_index": index,
            "sequence_index": state["emitted"],
            "loop_index": loop,
            "timestamp_ms": 1000 * state["emitted"] / fps,
            "timestamp_source": "synthetic_nominal",
            "fps": fps,
            "target_corners_xy": corners.tolist(),
            "visible_pixels": cv2.countNonZero(mask),
        }
        context = {
            "spatial": frame(scene_size, f"{self.id}:image"),
            "video_frame": info,
        }
        state["emitted"] += 1
        state["finished"] = self.finite_source and index + 1 == int(p["frame_count"])
        return Result(
            {
                "image": scene, "foreground_mask": mask, "transform": transform,
                "frame_index": index, "info": info,
            },
            payloads=dict.fromkeys((port.name for port in self.outputs), context),
            message=f"Frame {index + 1} of {int(p['frame_count'])} · {info['visible_pixels']} px",
        )
