"""Map estimated conveyor crossings into a calibrated belt plane."""

from copy import deepcopy

import numpy as np

from .calibration import PLANAR_REGISTRATION, map_points, require_planar_grid
from .core import Block, Port, Result
from .outcomes import failed_input
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, check_spatial
from .selection import region_size


def _qualified_bounds(value):
    try:
        bounds = np.asarray(value, dtype=float)
    except TypeError, ValueError, OverflowError:
        bounds = np.empty((0, 0))
    if bounds.shape == (0,):
        return None
    if (
        bounds.shape != (4,)
        or not np.isfinite(bounds).all()
        or np.max(np.abs(bounds)) > 1e7
        or np.any(bounds[:2] >= bounds[2:])
    ):
        raise ValidationError(
            "Enter [left, top, right, bottom] with finite, increasing bounds",
            "qualified_bounds",
        )
    return bounds


class MapConveyorCrossings(Block):
    type_id, title = "calibration.map_conveyor_crossings", "Map conveyor crossings"
    category = block_type = "Calibration"
    subtype = "Grid and coordinates"
    description = "Map inspection-line crossings or individual due arrivals to belt coordinates."
    process_inputs_readonly = True
    inputs = (Port("crossings", "data"), Port("mapping", "data"))
    outputs = (Port("mapped", "data", required=False), Port("report", "data"))
    payload_reference = "crossings"
    defaults = {
        "registration": "same_frame",
        "plane_frame": "conveyor_belt",
        "maximum_rms": 1.0,
        "qualified_bounds": [],
    }
    parameter_choices = {"registration": PLANAR_REGISTRATION}
    parameter_ranges = {"maximum_rms": NumericRange(0.0, None)}
    parameter_help = {
        "registration": "Require matching spatial frames or explicitly use a saved fixed grid.",
        "plane_frame": "Name of the physical plane in the mapping, such as conveyor_belt.",
        "maximum_rms": "Largest accepted fit RMS in the mapping's physical units.",
        "qualified_bounds": (
            "Leave empty for the image raster. Enter independently verified camera-plane bounds "
            "as [left, top, right, bottom] to narrow the domain or include offscreen points."
        ),
    }
    input_help = {
        "crossings": "Crossing batch or one Arrival record from Unpack conveyor arrivals.",
        "mapping": "Planar calibration for the same camera raster.",
    }
    output_help = {
        "mapped": "Qualified crossing batch or individual arrival in the named physical plane.",
        "report": "Qualification bounds and retained or withheld crossings for this batch.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        _qualified_bounds(p["qualified_bounds"])
        if not isinstance(p["plane_frame"], str) or not p["plane_frame"].strip():
            raise ValidationError("Enter a physical plane name", "plane_frame")

    @staticmethod
    def _result(report, mapped, reason=None, *, arrival=False):
        report["mapped_count"] = len(mapped)
        report["withheld_count"] = report["input_count"] - len(mapped)
        report["status"] = (
            "held" if not mapped else "partial" if report["withheld_count"] else "mapped"
        )
        value = NO_VALUE
        if mapped:
            plane = {"plane_frame": report["plane_frame"], "units": report["units"]}
            if arrival:
                value = {**mapped[0], **plane, "model": "conveyor_plane_arrival_v1"}
            else:
                value = {
                    "model": "conveyor_plane_crossings_v1",
                    **plane,
                    "count": len(mapped),
                    "items": mapped,
                }
        return Result(
            {"mapped": value, "report": report},
            payloads={"mapped": {}},
            passed=bool(mapped),
            message=f"{len(mapped)} mapped · {report['withheld_count']} withheld",
            fail_reasons=[reason or "conveyor_plane_no_qualified_crossings"] if not mapped else [],
        )

    def process(self, inputs):
        p = self.parameters
        crossings = inputs["crossings"]
        mapping = inputs["mapping"]
        source_payload = self.input_payloads["crossings"]
        model = crossings.get("model") if isinstance(crossings, dict) else None
        arrival = model == "conveyor_due_arrival_v1"
        if arrival:
            events = [crossings]
            source_spatial = crossings.get("camera_spatial")
            if not isinstance(source_spatial, dict) or not source_spatial.get("root_id"):
                raise ValidationError(
                    "The arrival needs its original named camera grid", "crossings"
                )
            image_size = source_spatial.get("image_size")
        elif model == "conveyor_crossings_v1":
            events = crossings.get("items")
            if (
                not isinstance(events, list)
                or not 1 <= len(events) <= 128
                or crossings.get("count") != len(events)
                or any(not isinstance(event, dict) for event in events)
            ):
                raise ValidationError(
                    "Crossing batch must contain between 1 and 128 events", "crossings"
                )
            source_spatial = source_payload.get("spatial")
            image_size = crossings.get("image_size")
        else:
            raise ValidationError(
                "Connect a conveyor crossing batch or due arrival record", "crossings"
            )
        size = region_size({"model": "image_region_v1", "image_size": image_size})
        bounds = _qualified_bounds(p["qualified_bounds"])
        if bounds is None:
            bounds = np.array([0, 0, size[0] - 1, size[1] - 1])
        report = {
            "model": "conveyor_plane_report_v1",
            "plane_frame": p["plane_frame"].strip(),
            "image_size": list(size),
            "qualified_bounds": bounds.tolist(),
            "input_count": len(events),
            "units": None,
            "fit_rms": None,
            "withheld": [],
        }

        def hold(code, detail):
            report["reason"] = code
            report["detail"] = detail
            report["withheld"] = [{**deepcopy(event), "reason": code} for event in events]
            return self._result(report, [], code, arrival=arrival)

        if arrival:
            if failed_input(ValuePacket(crossings, source_payload)):
                return hold("conveyor_plane_failed_arrival", "The arrival input failed")
            ticket = source_payload.get("ticket")
            if ticket is None or crossings.get("arrival_ticket") != ticket:
                return hold("conveyor_plane_arrival_ticket_mismatch", "The arrival ticket differs")
        try:
            check_spatial({"spatial": source_spatial}, size)
            if p["registration"] == "same_frame" and not (
                source_spatial and source_spatial.get("root_id")
            ):
                raise ValidationError("Crossings need a named camera coordinate frame")
            if isinstance(mapping, dict) and not isinstance(mapping.get("units"), str):
                raise ValidationError("The planar calibration must name its physical units")
            require_planar_grid(
                mapping,
                size[::-1],
                source_spatial,
                self.input_payloads["mapping"].get("spatial"),
                p["registration"],
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return hold("conveyor_plane_grid_or_mapping", str(exc))

        report["units"] = mapping["units"]
        report["fit_rms"] = float(mapping["rms_error"])
        if report["fit_rms"] > float(p["maximum_rms"]):
            return hold("conveyor_plane_rms_exceeds_limit", "Fit RMS exceeds the configured limit")

        left, top, right, bottom = bounds
        corners = [[left, top], [right, top], [right, bottom], [left, bottom]]
        try:
            map_points(mapping, [mapping["origin_pixel"], *corners], require_single_side=True)
        except ValueError as exc:
            return hold("conveyor_plane_horizon", str(exc))

        mapped, pixels = [], []
        for event in events:
            event = deepcopy(event)
            try:
                point = np.asarray(event.get("point_pixels"), dtype=float)
            except TypeError, ValueError, OverflowError:
                point = np.empty(0)
            if point.shape != (2,) or not np.isfinite(point).all():
                report["withheld"].append({**event, "reason": "invalid_pixel_point"})
            elif np.any(point < bounds[:2]) or np.any(point > bounds[2:]):
                report["withheld"].append({**event, "reason": "outside_qualified_bounds"})
            else:
                pixels.append(point)
                mapped.append(event)
        if mapped:
            physical = map_points(mapping, pixels)
            for event, point in zip(mapped, physical, strict=True):
                event["point_physical"] = point.tolist()
        result = self._result(report, mapped, arrival=arrival)
        if arrival and mapped and "parent_ticket" in source_payload:
            result.payloads["mapped"]["parent_ticket"] = source_payload["parent_ticket"]
        return result
