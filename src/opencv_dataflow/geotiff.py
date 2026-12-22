"""Windowed GeoTIFF input and georeferenced output with Rasterio."""

import hashlib
import math
from pathlib import Path

import numpy as np

from .core import Block, Port, Result
from .geometry_fileio import exclusive_output
from .images import DepthArray, ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import frame, metadata, require_same_frame
from .tiff_page_access import file_stamp

_DEPTHS = {"uint8", "uint16", "int16", "float32", "float64"}
_FORMATS = {1: "gray", 3: "rgb", 4: "rgba"}
_MAX_AXIS = 16384
_MAX_PIXELS = 8_400_000
_MAX_BYTES = 128 * 1024**2
_REFERENCE = "geotiff_reference_v1"


def _backend():
    try:
        import rasterio
    except (ImportError, OSError) as exc:
        raise RuntimeError('Install Rasterio with python -m pip install ".[rasterio]"') from exc
    return rasterio


def _versions(rio):
    return {
        "backend": "rasterio",
        "backend_version": rio.__version__,
        "gdal_version": rio.__gdal_version__,
        "proj_version": rio.__proj_version__,
    }


def _check_grid(width, height, band_count, depth):
    if (
        not 0 < width <= _MAX_AXIS
        or not 0 < height <= _MAX_AXIS
        or width * height > _MAX_PIXELS
        or width * height * band_count * (depth.itemsize + 1) > _MAX_BYTES
    ):
        raise ValidationError("GeoTIFF grid exceeds the axis, pixel or decoded byte limit")


def _nodata_label(value):
    if value is None or math.isfinite(value):
        return value
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def _source_files(dataset, path):
    return {name: file_stamp(name.stat()) for name in {path, *map(Path, dataset.files)}}


def _check_destination(path):
    companions = (
        *(Path(str(path) + suffix) for suffix in (".msk", ".aux.xml", ".ovr")),
        *(path.with_suffix(suffix) for suffix in (".tfw", ".tifw", ".tiffw", ".wld", ".tab")),
    )
    if any(candidate.exists() or candidate.is_symlink() for candidate in (path, *companions)):
        raise FileExistsError("Choose a new GeoTIFF path without existing raster companions")


def _band_first(image):
    values, encoding = np.asarray(image), image_format(image)
    if values.ndim == 2 and encoding == "gray":
        return values[None, ...]
    if values.ndim == 3 and encoding == _FORMATS.get(values.shape[2]):
        return np.moveaxis(values, -1, 0)
    if values.ndim == 3 and encoding == ("bgr" if values.shape[2] == 3 else "bgra"):
        if values.shape[2] in (3, 4):
            order = (2, 1, 0) if values.shape[2] == 3 else (2, 1, 0, 3)
            return np.moveaxis(values[..., order], -1, 0)
    raise ValidationError("Use grayscale, RGB/BGR, or RGBA/BGRA images")


def _band_image(values):
    channels = len(values)
    samples = values[0] if channels == 1 else np.moveaxis(values, 0, -1)
    return ImageArray(samples, _FORMATS[channels])


class _GeoTiffFile(Block):
    defaults = {"path": "", "path_base": "project"}
    parameter_choices = {"path_base": ("project", "working_directory")}

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        value = p["path"]
        if not isinstance(value, str) or Path(value).suffix.lower() not in (".tif", ".tiff"):
            raise ValidationError("Choose a local .tif or .tiff file", "path")

    def file_path(self):
        path = Path(self.parameters["path"])
        if not path.is_absolute() and self.parameters["path_base"] == "project":
            if self.project_dir is None:
                raise ValidationError("Save or open the program to resolve a project path", "path")
            path = self.project_dir / path
        return path.parent.resolve() / path.name


class ReadGeoTiff(_GeoTiffFile):
    type_id, title, category = "input.geotiff", "Read GeoTIFF window (Rasterio)", "Input"
    block_type, subtype = "Input", "Geospatial"
    description = "Load native raster bands with a CRS, affine grid and validity masks."
    outputs = (
        Port("image"),
        Port("mask", visual_type="region"),
        Port("band_masks"),
        Port("info", "data"),
    )
    defaults = {**_GeoTiffFile.defaults, "bands": [1], "window": [0, 0, 0, 0]}
    parameter_help = {
        "bands": "One 1-based source band for gray. Enter three for RGB or four for RGBA in order.",
        "window": "[Column, row, width, height] in source pixels. Four zeros reads the full grid.",
    }
    output_help = {
        "image": "Selected samples with native depth and projected coordinates in the payload.",
        "mask": "Intersection of the selected bands' nonzero validity masks.",
        "band_masks": "Binary validity per band in the same channel order as Image.",
        "info": "Current window affine, CRS, source band declarations and native versions.",
    }
    preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        bands, window = p["bands"], p["window"]
        if (
            not isinstance(bands, list)
            or len(bands) not in _FORMATS
            or any(type(index) is not int or not 1 <= index <= 65535 for index in bands)
            or len(set(bands)) != len(bands)
        ):
            raise ValidationError("Enter one, three or four distinct 1-based band numbers", "bands")
        if (
            not isinstance(window, list)
            or len(window) != 4
            or any(type(value) is not int or not 0 <= value <= 2**31 - 1 for value in window)
            or (window != [0, 0, 0, 0] and min(window[2:]) == 0)
        ):
            raise ValidationError("Enter a positive raster window or four zeros", "window")

    def issue_source_ticket(self):
        ticket = super().issue_source_ticket()
        if self.ticket_settings["mode"] == "auto_number":
            name = Path(self.parameters["path"]).name
            window = self.parameters["window"]
            suffix = "#" + ",".join(map(str, window)) if any(window) else ""
            ticket.update(
                kind="string",
                value=name + suffix,
                session=f"{ticket['session']}:geotiff:{ticket['sequence']}",
            )
        return ticket

    def process(self, inputs):
        rio, path = _backend(), self.file_path()
        if not path.is_file():
            raise ValidationError("Choose an existing local GeoTIFF file", "path")
        before = file_stamp(path.stat())
        indexes = self.parameters["bands"]
        with rio.open(path, driver="GTiff", sharing=False) as source:
            column, row, width, height = self.parameters["window"]
            if width == 0:
                width, height = source.width, source.height
            if max(indexes) > source.count:
                raise ValidationError(f"The file has {source.count} raster bands", "bands")
            if column + width > source.width or row + height > source.height:
                raise ValidationError("The selected window extends outside the raster", "window")
            dtypes = {source.dtypes[index - 1] for index in indexes}
            if len(dtypes) != 1 or not dtypes <= _DEPTHS:
                raise ValidationError(
                    "Select raster bands with one supported numeric depth", "bands"
                )
            dtype = np.dtype(next(iter(dtypes)))
            _check_grid(width, height, len(indexes), dtype)
            for index in indexes:
                block_h, block_w = source.block_shapes[index - 1]
                if block_h * block_w * len(indexes) * (dtype.itemsize + 1) > _MAX_BYTES:
                    raise ValidationError("A native GeoTIFF tile or strip exceeds the decode limit")
            affine = source.transform
            if not np.isfinite(tuple(affine)).all() or affine.is_degenerate:
                raise ValidationError("GeoTIFF needs a finite invertible affine transform")
            if source.gcps[0] or source.rpcs is not None:
                raise ValidationError("Warp GCP/RPC rasters to an affine grid before reading")
            mask_flags = source.mask_flag_enums
            files = _source_files(source, path)
            window = rio.windows.Window(column, row, width, height)
            values = source.read(indexes, window=window)
            valid = source.read_masks(indexes, window=window) != 0
            root_size = [source.width, source.height]
            bands = [
                {
                    "index": index,
                    "dtype": source.dtypes[index - 1],
                    "description": source.descriptions[index - 1],
                    "unit": source.units[index - 1],
                    "color_interpretation": source.colorinterp[index - 1].name,
                    "nodata": _nodata_label(source.nodatavals[index - 1]),
                    "mask_flags": [flag.name for flag in mask_flags[index - 1]],
                }
                for index in indexes
            ]
            window_affine = list(source.window_transform(window))[:6]
            crs = source.crs
            crs_wkt = crs.to_wkt() if crs is not None else None
            if files[path] != before or _source_files(source, path) != files:
                raise ValidationError("GeoTIFF changed during the read; retry with a stable file")

        root_id = (
            "geotiff:"
            + hashlib.sha256(
                repr((str(path), sorted(files.items()), tuple(affine), crs_wkt)).encode("utf-8")
            ).hexdigest()
        )
        spatial = frame(root_size, root_id)
        spatial["image_size"] = [width, height]
        spatial["to_root"][0][2], spatial["to_root"][1][2] = column, row
        reference = {
            "model": _REFERENCE,
            "root_id": root_id,
            "root_transform": list(affine)[:6],
            "crs_wkt": crs_wkt,
            "band_info": bands,
        }
        common = {"spatial": spatial}
        return Result(
            {
                "image": _band_image(values),
                "mask": ImageArray(np.all(valid, axis=0).astype(np.uint8) * 255, "gray"),
                "band_masks": _band_image(valid.astype(np.uint8) * 255),
                "info": {
                    **reference,
                    **_versions(rio),
                    "crs": crs.to_string() if crs is not None else None,
                    "window": [column, row, width, height],
                    "transform": window_affine,
                },
            },
            payloads={
                "image": {**common, "geotiff": reference},
                "mask": common,
                "band_masks": common,
            },
            message=f"Read {width} × {height}, {len(indexes)} bands",
        )


def _output_grid(rio, image):
    payload = metadata(image)
    reference, spatial = payload.get("geotiff", {}), payload.get("spatial", {})
    if (
        not isinstance(reference, dict)
        or reference.get("model") != _REFERENCE
        or not reference.get("root_id")
        or reference["root_id"] != spatial.get("root_id")
    ):
        raise ValidationError("Image needs GeoTIFF reference and matching spatial provenance")
    matrix = np.asarray(spatial["to_root"], dtype=float)
    if np.any(matrix[2, :2] != 0):
        raise ValidationError("A perspective grid needs reprojection before GeoTIFF export")
    matrix = matrix / matrix[2, 2]
    root = rio.Affine(*reference["root_transform"])
    # Graph geometry uses pixel centers. GeoTIFF affine transforms use pixel corners.
    shift = rio.Affine.translation(0.5, 0.5)
    target = root @ (shift @ rio.Affine(*matrix[:2].ravel()) @ ~shift)
    if not np.isfinite(tuple(target)).all() or target.is_degenerate:
        raise ValidationError("The output GeoTIFF affine is invalid")
    crs = rio.crs.CRS.from_wkt(reference["crs_wkt"]) if reference["crs_wkt"] else None
    return reference, target, crs


def _output_nodata(p, reference, dtype):
    mode = p["nodata_mode"]
    if mode == "none":
        return None
    if mode == "inherit":
        values = {band["nodata"] for band in reference["band_info"]}
        if len(values) != 1:
            raise ValidationError("Choose a uniform nodata value for GeoTIFF output", "nodata_mode")
        value = values.pop()
    else:
        value = "nan" if mode == "nan" else p["nodata_value"]
    if value is None:
        return value
    number = float(value)
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        valid = math.isfinite(number) and number.is_integer() and limits.min <= number <= limits.max
    else:
        valid = not math.isfinite(number) or abs(number) <= np.finfo(dtype).max
    if not valid:
        raise ValidationError(f"Nodata is outside the {dtype} range", "nodata_mode")
    return dtype.type(number).item()


class SaveGeoTiff(_GeoTiffFile):
    type_id, title, category = "output.geotiff", "Save GeoTIFF (Rasterio)", "Output"
    block_type, subtype = "Output", "Geospatial"
    description = "Save an affine raster with its CRS, nodata and optional wired validity."
    payload_reference = "image"
    inputs = (Port("image"), Port("mask", required=False, required_when_connected=True))
    outputs = (Port("info", "data"),)
    defaults = {
        **_GeoTiffFile.defaults,
        "compression": "deflate",
        "nodata_mode": "inherit",
        "nodata_value": 0.0,
    }
    parameter_choices = {
        **_GeoTiffFile.parameter_choices,
        "compression": ("deflate", "lzw", "none"),
        "nodata_mode": ("inherit", "none", "value", "nan"),
    }
    parameter_ranges = {"nodata_value": NumericRange()}
    parameter_help = {
        "path": "Write a new local GeoTIFF. Existing files remain untouched.",
        "nodata_mode": "Use source nodata, an explicit value, NaN, or no nodata.",
        "nodata_value": "Numeric nodata when Mode is value, in output sample units.",
    }
    input_help = {
        "image": "Image with the original raster reference and current affine spatial provenance.",
        "mask": "Same-grid uint8 validity. Wire Mask for a shared mask or Band masks for per-band.",
    }

    def process(self, inputs):
        rio, path = _backend(), self.file_path()
        _check_destination(path)
        image = inputs["image"]
        if (
            isinstance(image, DepthArray)
            or image.dtype.name not in _DEPTHS
            or image.ndim not in (2, 3)
        ):
            raise ValidationError("Choose a supported numeric raster image")
        height, width = image.shape[:2]
        count = image.shape[2] if image.ndim == 3 else 1
        if count not in _FORMATS:
            raise ValidationError("Choose an image with one, three or four bands")
        _check_grid(width, height, count, image.dtype)
        values = _band_first(image)
        reference, affine, crs = _output_grid(rio, image)
        nodata = _output_nodata(self.parameters, reference, values.dtype)
        masks = None
        if "mask" in inputs:
            selection = inputs["mask"]
            require_same_frame([image, selection])
            if selection.dtype != np.uint8 or selection.shape[:2] != image.shape[:2]:
                raise ValidationError("Validity must be uint8 on the output image grid", "mask")
            channel_masks = _band_first(selection)
            if len(channel_masks) not in (1, count):
                raise ValidationError("Use one mask or one per output band", "mask")
            masks = np.broadcast_to(channel_masks != 0, values.shape)
        else:
            source_bands = reference["band_info"]
            implicit = {"all_valid", "nodata"}
            if (
                count == len(source_bands) == 4
                and source_bands[-1]["color_interpretation"] == "alpha"
            ):
                implicit.add("alpha")
            if any(not implicit.intersection(band["mask_flags"]) for band in source_bands):
                raise ValidationError("Wire the source validity mask for export", "mask")

        profile = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": count,
            "dtype": values.dtype.name,
            "transform": affine,
            "crs": crs,
            "nodata": nodata,
            "compress": self.parameters["compression"],
        }
        band_info = reference["band_info"]
        units = (None,) * count
        matching_depth = all(band.get("dtype") == values.dtype.name for band in band_info)
        if len(band_info) == count and matching_depth:
            units = tuple(band.get("unit") or None for band in band_info)
        names = {1: ("gray",), 3: ("red", "green", "blue"), 4: ("red", "green", "blue", "alpha")}
        options = rio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_PAM_ENABLED=False)
        with options, rio.io.MemoryFile() as mem:
            with mem.open(**profile) as dataset:
                dataset.write(values)
                dataset.colorinterp = tuple(rio.enums.ColorInterp[name] for name in names[count])
                for index, unit in enumerate(units, 1):
                    if unit:
                        dataset.set_band_unit(index, unit)
                if masks is not None and np.all(masks == masks[0]):
                    dataset.write_mask(masks[0])
            with mem.open() as check:
                if check.crs != crs or check.transform != affine:
                    raise ValidationError("GeoTIFF output failed CRS or affine verification")
                if tuple(unit or None for unit in check.units) != units:
                    raise ValidationError("GeoTIFF output failed band unit verification")
                if _nodata_label(check.nodata) != _nodata_label(nodata):
                    raise ValidationError("GeoTIFF output failed nodata verification")
                if masks is not None and not np.array_equal(check.read_masks() != 0, masks):
                    raise ValidationError(
                        "Band masks need a common validity grid or nodata/alpha-derived validity",
                        "mask",
                    )
            mem.seek(0)
            _check_destination(path)
            output_file = exclusive_output(path, ".geotiff-", _MAX_BYTES, "GeoTIFF exceeds 128 MiB")
            with output_file as stream:
                while chunk := mem.read(1024**2):
                    stream.write(chunk)
        return Result(
            {
                "info": {
                    **_versions(rio),
                    "filename": path.name,
                    "size": [width, height],
                    "transform": list(affine)[:6],
                    "crs": crs.to_string() if crs is not None else None,
                    "crs_wkt": reference["crs_wkt"],
                    "nodata": _nodata_label(nodata),
                    "dtype": values.dtype.name,
                }
            },
            message=f"Saved {path.name}",
        )
