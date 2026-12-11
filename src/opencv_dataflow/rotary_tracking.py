"""Sequence-aware constant-velocity Kalman tracking for periodic image angles."""

import math

import cv2
import numpy as np

from .core import Port
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .image_tracking import angle_delta
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .poses import local_offset, make_pose
from .processing import finite
from .sequence import SEQUENCE_CHOICES, SEQUENCE_DEFAULTS, SEQUENCE_HELP, SequenceBlock, SequenceStep
from .tickets import ticket_key


class TrackRotaryAngle(SequenceBlock):
    type_id, title, subtype = "sequence.track_rotary_angle", "Track rotary angle (Kalman)", "Object tracking"
    description = "Smooth angle measurements, estimate angular velocity and predict through brief misses."
    inputs = (
        Port("image"), Port("observation", "data"),
        Port("dt", "number", required=False, required_when_connected=True),
        Port("reset", "data", required=False), Port("stream", "data", required=False),
    )
    data_outputs = (
        Port("angle_degrees", "number"), Port("predicted_angle_degrees", "number"),
        Port("forecast_angle_degrees", "number"), Port("velocity_deg_s", "number"),
        Port("pose", "data", visual_type="pose"), Port("overlay"), Port("report", "data"),
    )
    defaults = {
        **SEQUENCE_DEFAULTS,
        "observation_format": "centroid",
        "period": "360",
        "pivot": [100.0, 100.0],
        "dt_seconds": 0.1,
        "measurement_sigma_degrees": 5.0,
        "acceleration_sigma_deg_s2": 12.0,
        "initial_velocity_deg_s": 0.0,
        "initial_velocity_sigma_deg_s": 100.0,
        "maximum_innovation_degrees": 0.0,
        "max_missed": 3,
        "display_radius": 70.0,
    }
    parameter_choices = {
        **SEQUENCE_CHOICES, "observation_format": ("centroid", "angle_degrees"), "period": ("360", "180"),
    }
    parameter_ranges = {
        "dt_seconds": NumericRange(0.0001, 60),
        "measurement_sigma_degrees": NumericRange(0.001, 360),
        "acceleration_sigma_deg_s2": NumericRange(0, 100000),
        "initial_velocity_deg_s": NumericRange(-100000, 100000),
        "initial_velocity_sigma_deg_s": NumericRange(0.001, 100000),
        "maximum_innovation_degrees": NumericRange(0, 180),
        "max_missed": NumericRange(0, 1000, whole=True),
        "display_radius": NumericRange(1, 4096),
    }
    parameter_help = {
        **SEQUENCE_HELP,
        "observation_format": "Read a single image centroid or a counterclockwise angle in degrees.",
        "period": "360 for a directed marker. 180 for an axis with twofold symmetry.",
        "pivot": "Image-grid [x, y] rotary center. Used to read a centroid and anchor the resulting pose.",
        "dt_seconds": "Elapsed seconds per sample when Dt is unwired.",
        "measurement_sigma_degrees": "Observation standard deviation in degrees. Also seeds angle uncertainty.",
        "acceleration_sigma_deg_s2": "Per-interval acceleration standard deviation in degrees per second squared.",
        "initial_velocity_deg_s": "Angular velocity prior on the first observation.",
        "initial_velocity_sigma_deg_s": "Uncertainty of the initial velocity prior.",
        "maximum_innovation_degrees": "Reject larger wrapped residuals as misses. Zero disables rejection.",
        "max_missed": "Maximum consecutive missed or rejected observations to predict through.",
        "display_radius": "Length in pixels of the overlay's longest ray. Does not change the model.",
    }
    input_help = {
        "observation": "Counterclockwise angle or one [x, y] centroid. Use null or [] for a missed observation.",
        "dt": "Elapsed seconds since the last sample. The same interval is used for the next-step forecast.",
    }
    output_help = {
        "angle_degrees": "Current posterior angle, wrapped to [0, Period).",
        "predicted_angle_degrees": "Prior angle at the current sample time, before correction.",
        "forecast_angle_degrees": "Posterior extrapolated one sample ahead, wrapped to [0, Period).",
        "velocity_deg_s": "Signed estimate in degrees per second, positive counterclockwise.",
        "pose": "Filtered image pose with the configured pivot as origin.",
        "report": "Measurements, unwrapped estimate, uncertainty, residual and current tracking mode.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        pivot = np.asarray(p["pivot"], float)
        if pivot.shape != (2,) or not np.isfinite(pivot).all() or np.abs(pivot).max() > 100000:
            raise ValidationError("Pivot must contain finite [x, y] within 100,000 pixels", "pivot")
        if p["maximum_innovation_degrees"] > int(p["period"]) / 2:
            raise ValidationError(
                "Innovation limit must be at most half the period", "maximum_innovation_degrees"
            )

    def read_angle(self, inputs, pivot):
        value = inputs["observation"]
        image_data, obs_data = (self.input_payloads[key] for key in ("image", "observation"))
        if (
            "ticket" in image_data and "ticket" in obs_data
            and ticket_key(image_data["ticket"]) != ticket_key(obs_data["ticket"])
        ):
            raise ValidationError("Image and observation must belong to the same ticket", "observation")
        if value is None or (isinstance(value, (list, tuple)) and not value):
            return None
        if self.parameters["observation_format"] == "angle_degrees":
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                raise ValidationError("Supply a numeric angle or null for a miss", "observation")
            return finite(value, "Measured angle")
        require_same_frame(
            (ValuePacket(inputs["image"], image_data), ValuePacket(value, obs_data)),
            message="Centroid must use the image's coordinate grid",
        )
        point = np.asarray(value, float)
        if point.shape == (1, 2):
            point = point[0]
        limits = np.asarray(inputs["image"].shape[:2][::-1])
        if point.shape != (2,) or not np.isfinite(point).all() or not np.all((point >= 0) & (point < limits)):
            raise ValidationError("Supply one finite [x, y] centroid inside the image", "observation")
        dx, dy = point - pivot
        return math.degrees(math.atan2(-dy, dx)) if dx or dy else None

    def step(self, inputs, state, mask):
        p = self.parameters
        pivot = np.asarray(p["pivot"], float)
        period = int(p["period"])
        dt = finite(inputs.get("dt", p["dt_seconds"]), "Sample interval")
        if not 0.0001 <= dt <= 60:
            raise ValidationError("Sample interval must be 0.0001..60 seconds", "dt")
        measured = self.read_angle(inputs, pivot)
        posterior = state.get("posterior")
        observed = measured is not None
        residual = None
        variance = float(p["measurement_sigma_degrees"]) ** 2
        if posterior is None:
            if not observed:
                return SequenceStep(
                    dict.fromkeys(self.flow_primary, NO_VALUE), ready=False, learned=False,
                    details={"mode": "uninitialized", "observed": False},
                )
            angle = predicted = measured % period
            velocity = float(p["initial_velocity_deg_s"])
            covariance = np.diag([variance, float(p["initial_velocity_sigma_deg_s"]) ** 2])
            mode = "initialized"
        else:
            native = cv2.KalmanFilter(2, 1, 0, cv2.CV_64F)
            native.transitionMatrix = np.array([[1.0, dt], [0.0, 1.0]])
            native.measurementMatrix = np.array([[1.0, 0.0]])
            native.measurementNoiseCov = np.array([[variance]])
            response = np.array([0.5 * dt**2, dt])
            native.processNoiseCov = float(p["acceleration_sigma_deg_s2"]) ** 2 * np.outer(response, response)
            native.statePost = posterior[0].reshape(2, 1).copy()
            native.errorCovPost = posterior[1].copy()
            predicted = float(native.predict()[0, 0])
            if observed:
                residual = angle_delta(measured, predicted, period)
                limit = float(p["maximum_innovation_degrees"])
                observed = not limit or abs(residual) <= limit
            if observed:
                native.correct(np.array([[predicted + residual]], dtype=np.float64))
            angle, velocity = map(float, native.statePost[:, 0])
            covariance = native.errorCovPost.copy()
            mode = "corrected" if observed else ("missing" if measured is None else "outlier")
        missed = 0 if observed else state["missed"] + 1
        if missed > p["max_missed"]:
            state.pop("posterior")
            state["learning"] = 0
            return SequenceStep(
                dict.fromkeys(self.flow_primary, NO_VALUE), ready=False, learned=False,
                details={"mode": "lost", "observed": False, "missed": missed},
            )
        state["posterior"] = (np.array([angle, velocity]), covariance)
        state["missed"] = missed

        forecast = angle + dt * velocity
        image = inputs["image"]
        report = {
            "mode": mode, "observed": observed, "missed": missed, "period_degrees": period,
            "measured_degrees": None if measured is None else measured % period,
            "innovation_degrees": residual, "unwrapped_degrees": angle,
            "angle_sigma_degrees": math.sqrt(max(float(covariance[0, 0]), 0.0)),
            "dt_seconds": dt,
        }
        overlay, drawings = self.render_overlay(image, pivot, measured, predicted, angle, forecast)
        pose = make_pose(local_offset(*pivot, angle), list(image.shape[:2][::-1]), self.input_payloads["image"])
        return SequenceStep(
            {
                "angle_degrees": angle % period, "predicted_angle_degrees": predicted % period,
                "forecast_angle_degrees": forecast % period, "velocity_deg_s": velocity,
                "pose": pose, "overlay": overlay, "report": report,
            },
            learned=observed, details={"mode": mode, "observed": observed, "missed": missed},
            drawings=drawings,
        )

    def render_overlay(self, image, pivot, measured, predicted, angle, forecast):
        overlay = ImageArray(overlay_image(image), "bgr")
        if not self.generate_graphics:
            return overlay, {}
        radius = self.parameters["display_radius"]
        rays = (
            (measured, 1.0, (40, 55, 245)), (predicted, 0.86, (30, 205, 250)),
            (angle, 0.72, (65, 235, 80)), (forecast, 0.58, (245, 225, 75)),
        )
        objects = []
        for value, length, color in rays:
            if value is None:
                continue
            a = math.radians(value % 360)
            endpoint = pivot + radius * length * np.array([math.cos(a), -math.sin(a)])
            objects.append(graphic_object("arrow", (pivot, endpoint), color, thickness=2))
        identity = np.eye(3)
        for graphic in objects:
            draw_object(overlay, graphic, identity)
        return overlay, {"Rotary estimates": GraphicDrawing(tuple(objects))}
