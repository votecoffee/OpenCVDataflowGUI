"""Align georeferenced raster samples and validity to an explicit target grid."""

import hashlib
import math

import numpy as np

from .core import Block, Port, Result
from .geotiff import (
    _DEPTHS,
    _MAX_BYTES,
    _REFERENCE,
    _backend,
    _band_first,
    _band_image,
    _check_grid,
    _output_grid,
    _versions,
)
from .images import DepthArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import frame, metadata, require_same_frame
from .tickets import ticket_key


def _require_horizontal(crs):
    if crs is None or not (crs.is_projected or crs.is_geographic):
        raise ValidationError("Source and target need geographic or projected coordinates")
    wkt = crs.to_wkt(version="WKT2_2019")
    if "COMPOUNDCRS[" in wkt or any(
        token in wkt for token in ("CS[ellipsoidal,3]", "CS[Cartesian,3]")
    ):
        raise ValidationError("Use a two-dimensional horizontal CRS for raster reprojection")
    return wkt


def _target_grid(rio, target, parameters):
    if parameters["grid_mode"] == "reference":
        if target is None:
            raise ValidationError("Wire a reference image with a GeoTIFF grid")
        _, transform, crs = _output_grid(rio, target)
        height, width = target.shape[:2]
        spatial = metadata(target)["spatial"]
        root_transform = metadata(target)["geotiff"]["root_transform"]
        return width, height, transform, crs, spatial, root_transform

    width, height = parameters["target_size"]
    transform = rio.Affine(*parameters["target_transform"])
    if transform.is_degenerate:
        raise ValidationError("Target affine must be invertible", "target_transform")
    crs = rio.crs.CRS.from_string(parameters["target_crs"])
    wkt = _require_horizontal(crs)
    signature = (wkt, tuple(transform), width, height)
    root_id = "geotiff-grid:" + hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()
    return width, height, transform, crs, frame([width, height], root_id), list(transform)[:6]


class ReprojectGeoTiff(Block):
    type_id = "cv.reproject_geotiff"
    title = "Reproject GeoTIFF to grid (Rasterio)"
    category, block_type, subtype = "Image Processing", "Image processing", "Geospatial"
    inputs = (
        Port("image"), Port("mask"),
        Port("target", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"), Port("mask", visual_type="region"), Port("band_masks"), Port("info", "data"),
    )
    defaults = {
        "grid_mode": "manual",
        "target_crs": "EPSG:32610",
        "target_size": [],
        "target_transform": [],
        "resampling": "nearest",
        "minimum_valid_fraction": 0.0,
    }
    parameter_choices = {
        "grid_mode": ("manual", "reference"),
        "resampling": ("nearest", "bilinear", "cubic", "average", "mode"),
    }
    parameter_ranges = {"minimum_valid_fraction": NumericRange(0, 1)}
    parameter_help = {
        "grid_mode": "Enter a target grid or copy the grid of the connected reference image.",
        "target_crs": "Target authority code, such as EPSG:32610, in manual mode.",
        "target_size": "[Width, height] in pixels in manual mode.",
        "target_transform": "[a, b, c, d, e, f] corner-based affine in manual mode.",
        "resampling": "Use nearest or mode for labels and bilinear or cubic for continuous data.",
        "minimum_valid_fraction": "Fraction valid in every band. Zero still requires overlap.",
    }
    input_help = {
        "image": "Source samples with GeoTIFF CRS and affine provenance.",
        "mask": "Same-grid uint8 validity. Connect Band masks to keep each band's coverage.",
        "target": "Optional georeferenced image supplying the exact target grid in reference mode.",
    }
    output_help = {
        "image": "Samples in their original numeric depth on the target grid.",
        "mask": "Intersection of valid target pixels over all bands.",
        "band_masks": "Separate validity of each output band, in image channel order.",
        "info": "Target georeference, resampling and measured coverage.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["grid_mode"] == "reference":
            return
        size = p["target_size"]
        if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int for v in size):
            raise ValidationError("Enter target [width, height]", "target_size")
        _check_grid(*size, 1, np.dtype(np.uint8))
        affine = p["target_transform"]
        if (
            not isinstance(affine, list) or len(affine) != 6
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in affine)
        ):
            raise ValidationError("Enter six finite target affine coefficients", "target_transform")
        crs = p["target_crs"]
        if not isinstance(crs, str) or not crs.strip() or len(crs) > 256:
            raise ValidationError("Enter a target CRS such as EPSG:32610", "target_crs")

    def process(self, inputs):
        rio = _backend()
        from rasterio import warp
        image, mask = inputs["image"], inputs["mask"]
        if isinstance(image, DepthArray) or image.dtype.name not in _DEPTHS:
            raise ValidationError("Use a supported numeric raster image")
        require_same_frame((image, mask), message="Raster validity must use the source image grid")
        first = self.input_payloads["image"].get("ticket")
        second = self.input_payloads["mask"].get("ticket")
        if first is not None and second is not None and ticket_key(first) != ticket_key(second):
            raise ValidationError("Raster validity must belong to the source image ticket")
        if mask.dtype != np.uint8 or mask.shape[:2] != image.shape[:2]:
            raise ValidationError("Raster validity must be a same-size uint8 mask")

        values, masks = _band_first(image), _band_first(mask)
        if len(masks) not in (1, len(values)):
            raise ValidationError("Use a shared mask or one mask for each source band")
        _check_grid(image.shape[1], image.shape[0], len(values), image.dtype)
        source, source_transform, source_crs = _output_grid(rio, image)
        _require_horizontal(source_crs)
        if len(source["band_info"]) != len(values):
            raise ValidationError("Raster bands differ from the source GeoTIFF reference")
        width, height, affine, crs, spatial, root_transform = _target_grid(
            rio, inputs.get("target"), self.parameters,
        )
        crs_wkt = _require_horizontal(crs)
        _check_grid(width, height, len(values), image.dtype)
        if 8 * (height * width + values[0].size) > _MAX_BYTES:
            raise ValidationError("Raster reprojection workspace exceeds 128 MiB")

        shape = (len(values), height, width)
        result, valid = np.empty(shape, image.dtype), np.empty(shape, bool)
        destination = np.empty((height, width), dtype=np.float64)
        resampling = self.parameters["resampling"]
        integral = image.dtype.kind in "iu"
        limits = np.iinfo(image.dtype) if integral else np.finfo(image.dtype)
        for i, (band, validity) in enumerate(zip(values, np.broadcast_to(masks, values.shape))):
            samples = band.astype(np.float64)
            samples[(validity == 0) | ~np.isfinite(samples)] = np.nan
            warp.reproject(
                samples, destination,
                src_transform=source_transform, src_crs=source_crs, src_nodata=np.nan,
                dst_transform=affine, dst_crs=crs, dst_nodata=np.nan,
                resampling=rio.enums.Resampling[resampling], warp_mem_limit=32,
            )
            valid[i] = np.isfinite(destination)
            destination[~valid[i]] = 0
            if integral:
                np.rint(destination, out=destination)
            if integral or image.dtype.itemsize < 8:
                np.clip(destination, limits.min, limits.max, out=destination)
            result[i] = destination

        color_names = {
            1: ("gray",), 3: ("red", "green", "blue"), 4: ("red", "green", "blue", "alpha"),
        }[len(values)]
        band_info = [
            {
                "index": i + 1, "dtype": image.dtype.name, "nodata": None,
                "mask_flags": ["explicit_warp_validity"],
                "description": band.get("description"), "unit": band.get("unit"),
                "color_interpretation": name,
            }
            for i, (band, name) in enumerate(zip(source["band_info"], color_names, strict=True))
        ]
        reference = {
            "model": _REFERENCE, "root_id": spatial["root_id"], "root_transform": root_transform,
            "crs_wkt": crs_wkt, "band_info": band_info,
        }
        common = np.all(valid, axis=0)
        fraction = float(common.mean())
        passed = fraction > 0 and fraction >= self.parameters["minimum_valid_fraction"]
        reasons = [] if passed else [{
            "code": "raster_coverage",
            "message": "Common valid target coverage is below the requirement",
        }]
        return Result(
            {
                "image": _band_image(result),
                "mask": _band_image(common[None].astype(np.uint8) * 255),
                "band_masks": _band_image(valid.astype(np.uint8) * 255),
                "info": {
                    **reference, **_versions(rio), "crs": crs.to_string(),
                    "size": [width, height], "transform": list(affine)[:6],
                    "resampling": resampling, "valid_fraction": fraction,
                    "band_valid_fractions": valid.mean(axis=(1, 2)).tolist(),
                    "passed": passed, "fail_reasons": reasons,
                },
            },
            payloads={
                "image": {"spatial": spatial, "geotiff": reference},
                "mask": {"spatial": spatial}, "band_masks": {"spatial": spatial},
                "info": {"spatial": spatial},
            },
            passed=passed, fail_reasons=reasons, score=fraction,
            message=f"{fraction:.1%} of target valid in every band",
        )
