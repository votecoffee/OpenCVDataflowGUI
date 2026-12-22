"""Segmentation and region preparation in the input image's coordinate frame."""

import cv2
import numpy as np

from .core import Block, Port, Result
from .images import image_format, label_color_map
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, require_same_frame
from .processing import ImageTool, encoded_result, image_value, integer
from .selection import SELECTION_INPUTS, RegionalOperation, selection_mask


def bgr8(source):
    image = image_value(source, (np.uint8,), canonical=True)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


class MeanShiftFilter(RegionalOperation, ImageTool):
    type_id, title, subtype = "cv.mean_shift_filter", "Pyramid mean-shift filter", "Filtering"
    defaults = {
        "spatial_radius": 10.0,
        "color_radius": 20.0,
        "pyramid_level": 1,
        "max_iterations": 5,
        "epsilon": 1.0,
    }
    parameter_ranges = {
        "spatial_radius": NumericRange(1, 64),
        "color_radius": NumericRange(0, 442),
        "pyramid_level": NumericRange(0, 8, whole=True),
        "max_iterations": NumericRange(1, 100, whole=True),
        "epsilon": NumericRange(0),
    }
    parameter_help = {
        "spatial_radius": "Search radius in source pixels.",
        "color_radius": "Euclidean distance in the three 8-bit color channels.",
        "pyramid_level": "Highest pyramid level. Zero processes the original resolution directly.",
        "max_iterations": "Maximum mean-shift iterations per evaluated pixel.",
        "epsilon": "Stop when the change is small enough, using OpenCV's convergence criterion.",
    }
    input_help = {"image": "8-bit grayscale, RGB, BGR, RGBA or BGRA. Alpha is preserved."}

    def process(self, inputs):
        source = inputs["image"]
        image = image_value(source, (np.uint8,))
        if image_format(source) not in ("gray", "rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Mean shift requires grayscale or RGB/BGR channel encoding")
        if image.ndim == 2:
            colors = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            colors = np.ascontiguousarray(image[..., :3])
        p = self.parameters
        filtered = cv2.pyrMeanShiftFiltering(
            colors,
            float(p["spatial_radius"]),
            float(p["color_radius"]),
            maxLevel=int(p["pyramid_level"]),
            termcrit=(
                cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS,
                int(p["max_iterations"]),
                float(p["epsilon"]),
            ),
        )
        if image.ndim == 2:
            filtered = filtered[..., 0].copy()
        elif image.shape[2] == 4:
            filtered = np.concatenate((filtered, image[..., 3:]), axis=2)
        return encoded_result(filtered, source)


class FloodFill(Block):
    type_id, title = "inspect.flood_fill", "Seeded flood fill"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = SELECTION_INPUTS
    outputs = (Port("mask"), Port("area", "number"), Port("bounds", "data"))
    defaults = {
        "seed_x": 0,
        "seed_y": 0,
        "lower_difference": 0.0,
        "upper_difference": 0.0,
        "connectivity": "4",
        "range_mode": "fixed",
    }
    parameter_choices = {"connectivity": ("4", "8"), "range_mode": ("fixed", "floating")}
    parameter_help = {
        "lower_difference": "Nonnegative tolerance below the reference value. Number or BGR list.",
        "upper_difference": "Nonnegative tolerance above the reference value. Number or BGR list.",
        "range_mode": "Compare with the seed (fixed) or an accepted adjacent pixel (floating).",
    }

    def process(self, inputs):
        source = inputs["image"]
        image = image_value(source, (np.uint8, np.float32), canonical=True)
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        height, width = image.shape[:2]
        x = integer(self.parameters["seed_x"], "Seed x", 0, width - 1)
        y = integer(self.parameters["seed_y"], "Seed y", 0, height - 1)
        channels = 1 if image.ndim == 2 else 3
        tolerances = []
        for key in ("lower_difference", "upper_difference"):
            values = np.asarray(self.parameters[key], dtype=np.float64).reshape(-1)
            if values.size == 1:
                values = np.repeat(values, channels)
            if values.size != channels or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"{key} needs one or {channels} finite nonnegative values")
            tolerances.append(tuple(values))
        selection = selection_mask(inputs, image)
        mask = np.zeros((height + 2, width + 2), np.uint8)
        interior = mask[1:-1, 1:-1]
        if selection is not None:
            interior[selection == 0] = 1
        flags = int(self.parameters["connectivity"]) | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        if self.parameters["range_mode"] == "fixed":
            flags |= cv2.FLOODFILL_FIXED_RANGE
        area, _, _, bounds = cv2.floodFill(
            np.ascontiguousarray(image), mask, (x, y), 0, *tolerances, flags
        )
        filled = cv2.compare(interior, 255, cv2.CMP_EQ)
        return Result({"mask": filled, "area": area, "bounds": list(bounds)})


class Watershed(Block):
    type_id, title = "inspect.watershed", "Marker-controlled watershed"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = (Port("image"), Port("markers"))
    outputs = (
        Port("labels"), Port("boundaries"), Port("mask"), Port("count", "number"),
        Port("preview"), Port("regions", "data"),
    )
    defaults = {
        "marker_mode": "binary_components",
        "connectivity": "8",
        "output_label": 0,
        "background_label": 0,
    }
    parameter_choices = {"marker_mode": ("binary_components", "labels"), "connectivity": ("4", "8")}
    parameter_ranges = {
        "output_label": NumericRange(0, 2**31 - 1, whole=True),
        "background_label": NumericRange(0, 2**31 - 1, whole=True),
    }
    parameter_help = {
        "marker_mode": "Label connected uint8 seeds or use an int32 map with 0 for unknown.",
        "connectivity": "Connectivity used to label binary seeds.",
        "output_label": "Label to output as a mask. Zero includes all foreground labels.",
        "background_label": "Label excluded from the count and default mask. Zero disables this.",
    }

    def process(self, inputs):
        image = bgr8(inputs["image"])
        markers = inputs["markers"]
        require_same_frame((inputs["image"], markers))
        if markers.shape != image.shape[:2]:
            raise ValidationError("Watershed markers must be monochrome and match the image size")
        if self.parameters["marker_mode"] == "binary_components":
            if markers.dtype != np.uint8:
                raise ValidationError("Binary watershed markers must be uint8")
            _, labels = cv2.connectedComponentsWithAlgorithm(
                cv2.compare(markers, 0, cv2.CMP_NE),
                int(self.parameters["connectivity"]),
                cv2.CV_32S,
                cv2.CCL_SAUF,
            )
        else:
            if markers.dtype != np.int32 or (markers < 0).any():
                raise ValidationError("Watershed label markers must be nonnegative int32")
            labels = np.array(markers, copy=True, order="C")
        if not np.any(labels > 0):
            raise ValidationError("Watershed requires at least one positive seed")
        labels = cv2.watershed(image, labels)
        boundaries = cv2.compare(labels, -1, cv2.CMP_EQ)
        background = int(self.parameters["background_label"])
        unique, areas = np.unique(labels, return_counts=True)
        regions = [
            {"label": int(label), "area_pixels": int(area)}
            for label, area in zip(unique, areas, strict=True)
            if label > 0 and label != background
        ]
        output_label = int(self.parameters["output_label"])
        mask = cv2.compare(labels, output_label, cv2.CMP_EQ if output_label else cv2.CMP_GT)
        if background and not output_label:
            mask[labels == background] = 0
        return Result(
            {
                "labels": labels, "boundaries": boundaries, "mask": mask, "count": len(regions),
                "preview": label_color_map(labels, background), "regions": regions,
            },
            message=f"{len(regions)} foreground regions",
        )


GRABCUT_CLASSES = {
    "background": cv2.GC_BGD,
    "foreground": cv2.GC_FGD,
    "probable_background": cv2.GC_PR_BGD,
    "probable_foreground": cv2.GC_PR_FGD,
}
GRABCUT_COLORS = np.array([(120, 60, 28), (70, 225, 95), (85, 85, 85), (36, 195, 245)], np.uint8)


class GrabCutMaskSeeds(Block):
    type_id, title = "inspect.grabcut_mask_seeds", "GrabCut seeds from masks"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = (
        Port("image"),
        *(
            Port(name, required=False, required_when_connected=True, visual_type="mask")
            for name in GRABCUT_CLASSES
        ),
    )
    outputs = (
        Port("markers"),
        Port("counts", "data"),
        Port("preview", required=False),
    )
    defaults = {"unmarked": "probable_background", "emit_preview": True}
    parameter_choices = {"unmarked": ("probable_background", "probable_foreground")}
    parameter_help = {
        "unmarked": "Initial class for pixels outside all supplied masks.",
        "emit_preview": (
            "Show definite background in blue and foreground in green, with "
            "gray and amber for the probable classes."
        ),
    }
    input_help = {
        "image": "Sets the size, coordinate frame, and ticket of the marker image.",
        "background": "Definite background. Overrides either probable class.",
        "foreground": "Definite foreground. Overrides either probable class.",
        "probable_background": "A background hint that GrabCut may change.",
        "probable_foreground": "A foreground hint that GrabCut may change.",
    }
    process_inputs_readonly = True
    parallel_safe = True

    def process(self, inputs):
        image = inputs["image"]
        shape = image.shape[:2]
        markers = np.full(shape, GRABCUT_CLASSES[self.parameters["unmarked"]], np.uint8)
        for pair in (("probable_background", "probable_foreground"), ("background", "foreground")):
            selected = {}
            for name in pair:
                if name not in inputs:
                    continue
                mask = inputs[name]
                if mask.dtype != np.uint8 or mask.shape != shape:
                    raise ValidationError("Use a matching uint8 monochrome seed mask", name)
                try:
                    require_same_frame((image, mask))
                except ValueError as exc:
                    raise ValidationError(
                        "Seed mask must use the image coordinate frame", name
                    ) from exc
                selected[name] = np.asarray(mask) != 0
            first, second = pair
            if len(selected) == 2 and np.any(selected[first] & selected[second]):
                raise ValidationError(
                    "Foreground and background seeds of equal certainty overlap", first, second
                )
            for name, mask in selected.items():
                markers[mask] = GRABCUT_CLASSES[name]

        counts = {
            name: int(np.count_nonzero(markers == code)) for name, code in GRABCUT_CLASSES.items()
        }
        background = counts["background"] + counts["probable_background"]
        foreground = counts["foreground"] + counts["probable_foreground"]
        if not background or not foreground:
            raise ValidationError("GrabCut needs both foreground and background samples")
        preview = GRABCUT_COLORS[markers] if self.parameters["emit_preview"] else NO_VALUE
        return Result(
            {"markers": markers, "counts": counts, "preview": preview},
            message=f"{foreground:,} foreground seeds · {background:,} background seeds",
        )


class GrabCut(Block):
    type_id, title = "inspect.grabcut", "GrabCut foreground"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = (Port("image"), Port("markers", required=False))
    outputs = (Port("mask"), Port("labels"))
    defaults = {"mode": "rectangle", "rectangle": [10, 10, 100, 100], "iterations": 3}
    parameter_choices = {"mode": ("rectangle", "binary_mask", "labels")}
    parameter_ranges = {"iterations": NumericRange(1, 100, whole=True)}
    parameter_help = {
        "rectangle": "Initial foreground rectangle [x, y, width, height] in image pixels.",
        "mode": "Use a rectangle, a probable-foreground binary mask, or GrabCut labels 0–3.",
    }

    def process(self, inputs):
        source = inputs["image"]
        image = bgr8(source)
        height, width = image.shape[:2]
        mode = self.parameters["mode"]
        iterations = integer(self.parameters["iterations"], "Iterations", 1, 100)
        rect = None
        markers = np.zeros((height, width), np.uint8)
        flag = cv2.GC_INIT_WITH_RECT
        if mode == "rectangle":
            x, y, w, h = self.parameters["rectangle"]
            x = integer(x, "Rectangle x", 0, width - 1)
            y = integer(y, "Rectangle y", 0, height - 1)
            w = integer(w, "Rectangle width", 1, width - x)
            h = integer(h, "Rectangle height", 1, height - y)
            if w * h == width * height:
                raise ValueError("GrabCut rectangle must leave some background pixels")
            rect = x, y, w, h
        else:
            supplied = inputs.get("markers")
            if supplied is None or supplied.shape != markers.shape or supplied.dtype != np.uint8:
                raise ValueError("GrabCut requires a matching uint8 monochrome marker image")
            require_same_frame((source, supplied))
            if mode == "binary_mask":
                markers[supplied != 0] = cv2.GC_PR_FGD
            else:
                if supplied.max() > cv2.GC_PR_FGD:
                    raise ValueError("GrabCut marker labels must be 0, 1, 2, or 3")
                markers = np.array(supplied, copy=True, order="C")
            foreground = (markers & 1) != 0
            if not foreground.any() or foreground.all():
                raise ValueError("GrabCut requires foreground and background samples")
            flag = cv2.GC_INIT_WITH_MASK
        labels, _, _ = cv2.grabCut(image, markers, rect, None, None, iterations, flag)
        return Result({"mask": (labels & 1) * np.uint8(255), "labels": labels})


class ThinMask(Block):
    type_id, title = "inspect.thin_mask", "Thin binary mask"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = SELECTION_INPUTS
    outputs = (Port("mask"),)
    defaults = {"method": "zhang_suen"}
    parameter_choices = {"method": ("zhang_suen", "guo_hall")}

    def process(self, inputs):
        source = inputs["image"]
        if source.ndim != 2 or source.dtype != np.uint8:
            raise ValueError("Thinning requires a uint8 monochrome mask")
        mask = cv2.compare(np.asarray(source), 0, cv2.CMP_NE)
        selection = selection_mask(inputs, mask)
        if selection is not None:
            mask = cv2.bitwise_and(mask, selection)
        method = {
            "zhang_suen": cv2.ximgproc.THINNING_ZHANGSUEN,
            "guo_hall": cv2.ximgproc.THINNING_GUOHALL,
        }[self.parameters["method"]]
        # Padding gives components that touch the image edge a background border.
        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        result = cv2.ximgproc.thinning(padded, thinningType=method)[1:-1, 1:-1].copy()
        return Result({"mask": result})


class FillMaskHoles(Block):
    type_id, title = "inspect.fill_mask_holes", "Fill holes in a binary mask"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = (Port("image"),)
    outputs = (Port("mask"), Port("holes"), Port("count", "number"))
    defaults = {"background_connectivity": "4", "maximum_area": 0}
    parameter_choices = {"background_connectivity": ("4", "8")}
    parameter_help = {
        "maximum_area": "Largest hole to fill, in pixels. Zero fills all enclosed holes.",
        "background_connectivity": "Connectivity of background paths to the image edge.",
    }

    def process(self, inputs):
        source = inputs["image"]
        if source.ndim != 2 or source.dtype != np.uint8:
            raise ValueError("Hole fill requires a uint8 monochrome mask")
        background = cv2.compare(np.asarray(source), 0, cv2.CMP_EQ)
        maximum = integer(self.parameters["maximum_area"], "Maximum area", 0, 2**31 - 1)
        count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
            background, int(self.parameters["background_connectivity"]), cv2.CV_32S, cv2.CCL_SAUF
        )
        enclosed = np.ones(count, dtype=bool)
        enclosed[0] = False
        for edge in (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]):
            enclosed[edge] = False
        if maximum:
            enclosed &= stats[:, cv2.CC_STAT_AREA] <= maximum
        holes = enclosed[labels]
        return Result(
            {
                "mask": ((background == 0) | holes).astype(np.uint8) * 255,
                "holes": holes.astype(np.uint8) * 255,
                "count": int(enclosed.sum()),
            }
        )


class DistancePeakMarkers(Block):
    type_id, title = "inspect.distance_markers", "Watershed seeds from distance peaks"
    category, block_type, subtype = "Inspection", "Inspection", "Segmentation"
    inputs = SELECTION_INPUTS
    outputs = (
        Port("markers"), Port("seeds"), Port("distance"), Port("count", "number"), Port("preview")
    )
    defaults = {
        "distance_type": "l2",
        "l2_mask_size": "precise",
        "minimum_distance": 2.0,
        "peak_radius": 3,
        "background_gap": 1,
        "connectivity": "8",
    }
    parameter_choices = {
        "distance_type": ("l2", "l1", "chessboard"),
        "l2_mask_size": ("precise", "3", "5"),
        "connectivity": ("4", "8"),
    }
    parameter_ranges = {
        "minimum_distance": NumericRange(0),
        "peak_radius": NumericRange(1, 63, whole=True),
        "background_gap": NumericRange(0, 255, whole=True),
    }
    parameter_help = {
        "minimum_distance": "Minimum distance from a peak to the background, in pixels.",
        "peak_radius": "Compare each peak with neighbors in a square of this radius.",
        "background_gap": "Number of pixel layers to leave unlabeled outside the foreground.",
        "connectivity": "Connectivity used to group adjacent peak pixels into one seed.",
    }

    def process(self, inputs):
        source = inputs["image"]
        if source.ndim != 2 or source.dtype != np.uint8:
            raise ValidationError("Distance seeds require a uint8 monochrome foreground mask")
        foreground = cv2.compare(np.asarray(source), 0, cv2.CMP_NE)
        selection = selection_mask(inputs, foreground)
        if selection is not None:
            foreground = cv2.bitwise_and(foreground, selection)
        distance_type = self.parameters["distance_type"]
        mode = {"l1": cv2.DIST_L1, "l2": cv2.DIST_L2, "chessboard": cv2.DIST_C}[distance_type]
        mask_size = (
            {"3": 3, "5": 5, "precise": cv2.DIST_MASK_PRECISE}[self.parameters["l2_mask_size"]]
            if distance_type == "l2"
            else 3
        )
        padded = cv2.copyMakeBorder(foreground, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        distance = cv2.distanceTransform(padded, mode, mask_size)[1:-1, 1:-1].copy()
        radius = int(self.parameters["peak_radius"])
        threshold = float(self.parameters["minimum_distance"])
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1,) * 2)
        local_maximum = cv2.dilate(distance, kernel)
        peaks = (foreground != 0) & (distance >= threshold) & (distance == local_maximum)
        seeds = peaks.astype(np.uint8) * 255
        count, labels = cv2.connectedComponentsWithAlgorithm(
            seeds, int(self.parameters["connectivity"]), cv2.CV_32S, cv2.CCL_SAUF
        )
        gap = int(self.parameters["background_gap"])
        expanded = cv2.dilate(foreground, None, iterations=gap) if gap else foreground
        markers = np.where(peaks, labels + 1, expanded == 0).astype(np.int32)
        return Result(
            {
                "markers": markers, "seeds": seeds, "distance": distance, "count": count - 1,
                "preview": label_color_map(markers, 1),
            }
        )


class MorphologicalReconstruction(Block):
    type_id, title = "cv.morph_reconstruct", "Morphological reconstruction"
    category, block_type, subtype = "Image processing", "Image processing", "Morphology"
    inputs = (Port("image"), Port("marker"))
    outputs = (Port("image"), Port("iterations", "number"), Port("info", "data"))
    defaults = {"method": "dilation", "connectivity": "8", "maximum_iterations": 1024}
    parameter_choices = {"method": ("dilation", "erosion"), "connectivity": ("4", "8")}
    parameter_ranges = {"maximum_iterations": NumericRange(1, 100_000, whole=True)}
    input_help = {
        "image": "Monochrome constraint image. For binary dilation, the allowed growth area.",
        "marker": "Initial plane on the same grid. For binary dilation, the confirmed seed mask.",
    }
    output_help = {
        "image": "Stable reconstruction. No image is emitted when the iteration limit is reached.",
        "iterations": "Number of geodesic steps applied to the marker.",
        "info": "Whether the reconstruction converged.",
    }
    parameter_help = {
        "method": "Dilation requires marker <= image; erosion requires marker >= image.",
        "maximum_iterations": "Maximum geodesic steps. The image is emitted only on convergence.",
    }

    def process(self, inputs):
        source, marker = inputs["image"], inputs["marker"]
        require_same_frame((source, marker))
        mask = image_value(source)
        current = image_value(marker)
        if mask.ndim != 2 or current.shape != mask.shape or current.dtype != mask.dtype:
            raise ValueError("Reconstruction requires matching monochrome image and marker planes")
        dilation = self.parameters["method"] == "dilation"
        if np.any(current > mask if dilation else current < mask):
            raise ValueError("Marker values must respect the reconstruction image bounds")
        operation = cv2.dilate if dilation else cv2.erode
        constrain = cv2.min if dilation else cv2.max
        shape = cv2.MORPH_CROSS if self.parameters["connectivity"] == "4" else cv2.MORPH_RECT
        kernel = cv2.getStructuringElement(shape, (3, 3))
        maximum = integer(self.parameters["maximum_iterations"], "Maximum iterations", 1, 100_000)
        steps, reason = 0, "reconstruction_iteration_limit"
        while steps <= maximum:
            if self._cancelled():
                reason = "reconstruction_cancelled"
                break
            following = constrain(operation(current, kernel), mask)
            if np.array_equal(current, following):
                return Result({"image": current, "iterations": steps, "info": {"converged": True}})
            if steps == maximum:
                break
            current = following
            steps += 1
        return Result(
            {"image": NO_VALUE, "iterations": steps, "info": {"converged": False}},
            passed=False,
            message=reason.replace("_", " "),
            fail_reasons=[reason],
        )


SEGMENTATION_BLOCKS = (
    MeanShiftFilter,
    FloodFill,
    Watershed,
    GrabCut,
    GrabCutMaskSeeds,
    ThinMask,
    FillMaskHoles,
    DistancePeakMarkers,
    MorphologicalReconstruction,
)
