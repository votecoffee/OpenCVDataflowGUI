"""Medical I/O, physical metadata, OpenCV bridges and a focused SimpleITK baseline."""

import copy
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, frame
from .simpleitk_affine import medical_affine, medical_affine_transform
from .simpleitk_coordinates import (
    MEDICAL_COORDINATE_MODEL,
    medical_coordinate_rows,
    medical_coordinates_in_frame,
    medical_frame_id,
    nearest_medical_voxels,
)
from .simpleitk_deformable import MedicalBSplineRegistration
from .simpleitk_demons import ApplyMedicalDisplacement, MedicalDemonsRegistration
from .simpleitk_derivatives import MedicalGradient, MedicalLaplacian
from .simpleitk_dicom import ReadDicomSeries
from .simpleitk_diffusion import MedicalAnisotropicDiffusion
from .simpleitk_displacement import displacement_transform
from .simpleitk_fast_marching import MedicalEdgeSpeed, MedicalFastMarching
from .simpleitk_fiducials import MeasureMedicalSphere, MedicalCanny
from .simpleitk_geodesic import MedicalGeodesicContour
from .simpleitk_image import (
    MAX_BYTES,
    MedicalImage,
    check_allocation,
    from_opencv,
    geometry,
    image_metadata,
    inside_medical_grid,
    pixel_types,
    require_medical,
    same_geometry,
    set_information,
    sitk_module,
    to_opencv,
    transform_medical_rows,
    validate_metadata,
)
from .simpleitk_inverse import InvertMedicalDisplacement
from .simpleitk_jacobian import MedicalDisplacementQuality
from .simpleitk_label_boundaries import MedicalLabelBoundaries
from .simpleitk_label_composition import MedicalLabelCompose
from .simpleitk_label_selection import MedicalLabelSelect
from .simpleitk_label_statistics import MedicalLabelStatistics
from .simpleitk_label_voting import MedicalLabelVote
from .simpleitk_landmarks import MedicalLandmarkRegistration
from .simpleitk_masking import MedicalApplyMask
from .simpleitk_morphology import MedicalConnectedComponents, MedicalMorphology
from .simpleitk_multi_otsu import MedicalMultiOtsu
from .simpleitk_n4 import MedicalN4BiasCorrection
from .simpleitk_neighborhood import MedicalBilateral, MedicalMedian
from .simpleitk_planes import (
    ORTHOGONAL_AXES,
    draw_review_landmarks,
    review_landmark_drawing,
    review_landmark_pixels,
    review_plane_geometry,
    sample_review_plane,
    validate_review_labels,
)
from .simpleitk_point_mapping import MapMedicalPoints
from .simpleitk_region_growing import MedicalRegionGrow
from .simpleitk_registration import (
    MedicalAffineRegistration,
    MedicalRigidRegistration,
    MedicalSimilarityRegistration,
    MedicalTranslationRegistration,
)
from .simpleitk_replay import ReadMedicalCases
from .simpleitk_sidecars import (
    medical_file_reader,
    medical_file_suffix,
    publish_medical_pair,
    read_medical_pair,
)
from .simpleitk_staple import MedicalStaple
from .simpleitk_tile_assembly import AssembleMedicalTiles, TrimMedicalTile
from .simpleitk_tiles import ReadMedicalTiles
from .simpleitk_time import ReadMedicalFrames
from .simpleitk_transforms import (
    ComposeMedicalTransforms,
    LoadMedicalTransform,
    SaveMedicalTransform,
    read_transform_record,
    transform_for_images,
)
from .simpleitk_vector_growing import ComposeMedicalChannels, MedicalVectorConfidenceGrow
from .simpleitk_watershed import MedicalWatershed, MedicalWatershedMarkers


class MedicalTool(Block):
    category, block_type, subtype = "SimpleITK", "Image processing", "Processing"
    inputs = (Port("image", "sitk"),)
    outputs = (Port("image", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True

    def wrapped_result(self, image, **kwargs):
        output = MedicalImage(image, copy.deepcopy(self.input_payloads.get("image", {})))
        return Result({"image": output, "info": output.describe()}, **kwargs)


def file_path(block):
    path = Path(block.parameters["path"])
    if not block.parameters["path"]:
        raise ValidationError("Choose a medical image path", "path")
    if not path.is_absolute() and block.parameters["path_base"] == "project":
        if block.project_dir is None:
            raise ValidationError("Save/open the project before using project-relative files")
        path = block.project_dir / path
    return path


class ReadMedicalImage(MedicalTool):
    type_id, title, block_type, subtype = "input.simpleitk", "Read medical image", "Input", "I/O"
    inputs = ()
    defaults = {"path": "", "path_base": "project", "metadata_sidecar": "ignore"}
    parameter_choices = {
        "path_base": ("project", "working_directory"),
        "metadata_sidecar": ("ignore", "require"),
    }
    parameter_help = {
        "path": "Single 2D/3D medical image, such as NIfTI, MetaImage or NRRD. "
        "Use Read DICOM series for a folder of single-frame slices.",
        "metadata_sidecar": "Require a matching .sitk.json file and restore its exact metadata.",
    }
    preview_safe = False

    def process(self, inputs):
        sitk = sitk_module()
        path = file_path(self)
        if self.parameters["metadata_sidecar"] == "require":
            native, receipt = read_medical_pair(sitk, path)
            result = self.wrapped_result(native)
            result.outputs["info"]["sidecar"] = receipt
            return result
        return self.wrapped_result(medical_file_reader(sitk, path).Execute())


class WriteMedicalImage(MedicalTool):
    type_id, title, block_type, subtype = "output.simpleitk", "Write medical image", "Output", "I/O"
    defaults = {"path": "", "path_base": "project", "compression": True, "metadata_sidecar": False}
    parameter_choices = {"path_base": ("project", "working_directory")}
    parameter_help = {
        "path": "New single-file .nii/.nii.gz/.mha/.nrrd destination; existing "
        "files are preserved. Physical geometry is written by SimpleITK.",
        "metadata_sidecar": "Also save exact geometry and string tags bound to the image SHA-256.",
    }
    preview_safe = parallel_safe = False

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["metadata_sidecar"]) is not bool:
            raise ValidationError("Metadata sidecar must be a checkbox value", "metadata_sidecar")

    def process(self, inputs):
        sitk = sitk_module()
        image = require_medical(inputs["image"])
        path = file_path(self)
        suffix = medical_file_suffix(path)
        if path.exists():
            raise FileExistsError(f"Destination already exists: {path}")
        metadata = None
        if self.parameters["metadata_sidecar"]:
            metadata = image_metadata(image)
            image = sitk.Image(image)
            # Preserve string tags in JSON instead of asking the file codec to encode them.
            for key in image.GetMetaDataKeys():
                image.EraseMetaData(key)
        temporary = None
        info = {"path": str(path), "written": True}
        try:
            with NamedTemporaryFile(
                dir=path.parent, prefix=".simpleitk-", suffix=suffix, delete=False
            ) as stream:
                temporary = Path(stream.name)
            sitk.WriteImage(image, str(temporary), bool(self.parameters["compression"]))
            if temporary.stat().st_size > MAX_BYTES:
                raise ValidationError("Encoded medical image exceeded 256 MiB")
            if metadata is not None:
                info["sidecar"] = publish_medical_pair(sitk, temporary, path, metadata)
            else:
                os.link(temporary, path)  # Atomic exclusive publication.
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return Result({"image": inputs["image"], "info": info})


class MedicalToOpenCV(MedicalTool):
    type_id, title, subtype = "sitk.to_opencv", "SimpleITK to OpenCV", "Converters"
    outputs = (Port("image"), Port("metadata", "data"), Port("info", "data"))
    defaults = {"axis": "z", "slice_index": 0, "component_mode": "scalar_only", "component": 0}
    parameter_choices = {
        "axis": ("x", "y", "z"),
        "component_mode": ("scalar_only", "rgb", "rgba", "component"),
    }
    parameter_ranges = {
        "slice_index": NumericRange(0, 65535, whole=True),
        "component": NumericRange(0, 15, whole=True),
    }
    parameter_help = {
        "axis": "3D slice normal in native XYZ index space; both remaining axes keep their order.",
        "slice_index": "Zero-based source slice; 2D images require zero.",
        "component_mode": "Scalar samples retain depth/units. Color vectors require explicit "
        "RGB/RGBA interpretation; arbitrary vectors require component selection.",
    }

    def process(self, inputs):
        supplied = inputs["image"]
        value = MedicalImage(
            supplied.image, copy.deepcopy(self.input_payloads["image"]), supplied.identity
        )
        p = self.parameters
        image, bridge, payload = to_opencv(
            value,
            axis=p["axis"],
            index=int(p["slice_index"]),
            component_mode=p["component_mode"],
            component=int(p["component"]),
        )
        return Result(
            {
                "image": image,
                "metadata": bridge,
                "info": {
                    "shape": list(image.shape),
                    "dtype": str(image.dtype),
                    "slice_axis": bridge["slice_axis"],
                    "slice_index": bridge["slice_index"],
                },
            },
            payloads={"image": payload, "metadata": {}, "info": {}},
            message="Raw samples; physical geometry and tags attached to image payload",
        )


class OpenCVToMedical(MedicalTool):
    type_id, title, subtype = "sitk.from_opencv", "OpenCV to SimpleITK", "Converters"
    inputs = (Port("image"), Port("metadata", "data", required=False, required_when_connected=True))
    defaults = {"assume_same_grid": False}
    parameter_help = {
        "assume_same_grid": "Explicitly reattach metadata when spatial provenance "
        "is absent and dimensions are unchanged. Leave off when "
        "crop/resize/warp provenance is available."
    }

    def process(self, inputs):
        output = from_opencv(
            inputs["image"],
            inputs.get("metadata"),
            assume_same_grid=self.parameters["assume_same_grid"],
        )
        return Result(
            {"image": output, "info": output.describe()},
            payloads={"image": output.metadata, "info": {}},
            message="Physical geometry recomputed from pixel-center mapping; tags copied",
        )


class ReadMedicalMetadata(MedicalTool):
    type_id, title, subtype = "sitk.read_metadata", "Read medical metadata", "Metadata"
    outputs = (Port("image", "sitk"), Port("metadata", "data"))

    def process(self, inputs):
        return Result(
            {
                "image": inputs["image"],
                "metadata": image_metadata(require_medical(inputs["image"])),
            },
            payloads={"metadata": {}},
        )


class ApplyMedicalMetadata(MedicalTool):
    type_id, title, subtype = "sitk.apply_metadata", "Apply medical metadata", "Metadata"
    inputs = (
        Port("image", "sitk"),
        Port("metadata", "data", required=False, required_when_connected=True),
    )
    defaults = {"tag_updates": {}, "remove_tags": [], "apply_geometry": False}
    parameter_help = {
        "apply_geometry": "Explicitly copy geometry from metadata input; actual "
        "image dimensions must match. Does not resample pixels.",
        "tag_updates": "String key/value dictionary; overrides copied tags.",
        "remove_tags": "Tag keys to erase after merging metadata.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        tags, removed = p["tag_updates"], p["remove_tags"]
        probe = {
            "model": "simpleitk_metadata_v1",
            "dimension": 2,
            "size_xyz": [1, 1],
            "origin_xyz": [0, 0],
            "spacing_xyz": [1, 1],
            "direction_xyz": [1, 0, 0, 1],
            "tags": tags,
        }
        validate_metadata(probe)
        if not isinstance(removed, list) or any(not isinstance(k, str) for k in removed):
            raise ValidationError("Remove tags must be a list of string keys", "remove_tags")

    def process(self, inputs):
        native = require_medical(inputs["image"])
        output = sitk_module().Image(native)
        document = copy.deepcopy(inputs.get("metadata", image_metadata(native)))
        validate_metadata(document)
        document["tags"].update(self.parameters["tag_updates"])
        set_information(output, document, copy_geometry=self.parameters["apply_geometry"])
        for key in self.parameters["remove_tags"]:
            if output.HasMetaDataKey(key):
                output.EraseMetaData(key)
        image_metadata(output)  # Validate the merged dictionary's total size.
        return self.wrapped_result(output)


class InsertMedicalSlice(MedicalTool):
    type_id, title, subtype = "sitk.insert_slice", "Reinsert processed medical slice", "Converters"
    inputs = (Port("image", "sitk"), Port("slice", "sitk"))

    def process(self, inputs):
        sitk = sitk_module()
        reference, plane = require_medical(inputs["image"]), require_medical(inputs["slice"])
        bridge = self.input_payloads["slice"].get("simpleitk", {})
        source = bridge.get("image", {})
        if (
            reference.GetDimension() != 3
            or bridge.get("model") != "simpleitk_bridge_v1"
            or bridge.get("source_id") != inputs["image"].identity
            or source.get("dimension") != 3
            or bridge.get("selected_component") is not None
        ):
            raise ValidationError("Slice must come from this reference volume's converter")
        if any(source.get(key) != value for key, value in geometry(reference).items()):
            raise ValidationError("Reference volume geometry differs from the slice's source")
        axis, index = bridge["slice_axis"], bridge["slice_index"]
        size, start = list(reference.GetSize()), [0] * 3
        size[axis], start[axis] = 1, index
        expected = sitk.Extract(reference, size, start)
        if not same_geometry(expected, plane) or expected.GetPixelID() != plane.GetPixelID():
            raise ValidationError(
                "Reinsertion requires a full unchanged slice grid and pixel type; "
                "cropped/resized slices need explicit resampling"
            )
        result = sitk.Paste(reference, plane, size, [0, 0, 0], start)
        set_information(result, image_metadata(reference))
        return self.wrapped_result(result, message=f"Replaced axis {axis} slice {index}")


class MedicalWindow(MedicalTool):
    type_id, title = "sitk.window", "Medical intensity window"
    defaults = {
        "lower": 0.0,
        "upper": 1000.0,
        "output_min": 0.0,
        "output_max": 255.0,
        "output_type": "float32",
    }
    parameter_choices = {"output_type": ("float32", "float64", "uint8", "uint16")}
    parameter_ranges = {
        key: NumericRange() for key in ("lower", "upper", "output_min", "output_max")
    }
    parameter_help = {
        "lower": "Raw sample lower limit; clipped values map to output_min.",
        "upper": "Raw sample upper limit; clipped values map to output_max.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["lower"] >= p["upper"] or p["output_min"] >= p["output_max"]:
            raise ValidationError(
                "Window and output bounds must increase",
                "lower",
                "upper",
                "output_min",
                "output_max",
            )
        if p["output_type"] in ("uint8", "uint16"):
            maximum = np.iinfo(p["output_type"]).max
            if p["output_min"] < 0 or p["output_max"] > maximum:
                raise ValidationError(
                    "Output range exceeds selected unsigned type",
                    "output_min",
                    "output_max",
                    "output_type",
                )
        elif max(abs(p["output_min"]), abs(p["output_max"])) > float(
            np.finfo(p["output_type"]).max
        ):
            raise ValidationError("Output range exceeds selected floating type", "output_type")

    def process(self, inputs):
        sitk, image = sitk_module(), require_medical(inputs["image"])
        p = self.parameters
        if image.GetNumberOfComponentsPerPixel() != 1:
            raise ValidationError("Intensity window expects a scalar image")
        pixel_id = {
            "float32": sitk.sitkFloat32,
            "float64": sitk.sitkFloat64,
            "uint8": sitk.sitkUInt8,
            "uint16": sitk.sitkUInt16,
        }[p["output_type"]]
        output = sitk.IntensityWindowing(
            sitk.Cast(image, sitk.sitkFloat64),
            p["lower"],
            p["upper"],
            p["output_min"],
            p["output_max"],
        )
        output = sitk.Cast(output, pixel_id)
        set_information(output, image_metadata(image))
        return self.wrapped_result(output)


class MedicalGaussian(MedicalTool):
    type_id, title = "sitk.gaussian", "Physical Gaussian smoothing"
    defaults = {"sigma": 1.0, "normalize_across_scale": False}
    parameter_ranges = {"sigma": NumericRange(0.000001, 10000)}
    parameter_help = {
        "sigma": "Gaussian standard deviation in the image's physical units; "
        "not pixels. SimpleITK does not infer the unit name."
    }

    def process(self, inputs):
        image = require_medical(inputs["image"])
        if min(image.GetSize()) < 4 or image.GetNumberOfComponentsPerPixel() != 1:
            raise ValidationError("Recursive Gaussian needs scalar images with >=4 voxels per axis")
        output = sitk_module().SmoothingRecursiveGaussian(
            image, float(self.parameters["sigma"]), bool(self.parameters["normalize_across_scale"])
        )
        set_information(output, image_metadata(image))
        return self.wrapped_result(output)


class _MedicalCoordinateTransform(MedicalTool):
    subtype = "Geometry"
    inputs = (
        Port("image", "sitk"),
        Port("coordinates", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("coordinates", "data"),
        Port("inside", "data"),
        Port("inside_count", "integer"),
    )
    input_help = {
        "image": "Native reference image supplying the physical grid.",
        "coordinates": "Wired coordinate rows or a SimpleITK coordinate document. Overrides rows.",
    }
    defaults = {"rows": [], "frame_id": "", "fail_if_outside": False}
    parameter_help = {
        "rows": "XY or XYZ coordinate rows to use when the Coordinates input is unwired.",
        "frame_id": "Shared physical frame name. Blank scopes coordinates to the supplied image.",
        "fail_if_outside": "Fail if any point is outside the image footprint. Still report it.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_coordinate_rows(p["rows"], "rows")
        medical_frame_id(None, p["frame_id"])
        if type(p["fail_if_outside"]) is not bool:
            raise ValidationError("Fail if outside must be a checkbox value", "fail_if_outside")

    def process(self, inputs):
        reference = inputs["image"]
        image = require_medical(reference)
        grid = geometry(image)
        frame_id = medical_frame_id(reference, self.parameters["frame_id"])
        field = "coordinates" if "coordinates" in inputs else "rows"
        supplied = inputs.get("coordinates", self.parameters["rows"])
        points = medical_coordinates_in_frame(supplied, field, self.space, frame_id, grid)

        if self.space == "index":
            indices = points
            converted = transform_medical_rows(
                image.TransformContinuousIndexToPhysicalPoint, points
            )
            coordinates = {"space": "physical", "points_xyz": converted.tolist()}
        else:
            indices = transform_medical_rows(image.TransformPhysicalPointToContinuousIndex, points)
            index_mode = self.parameters["index_mode"]
            converted = indices.tolist()
            if index_mode == "nearest":
                rounded = nearest_medical_voxels(indices)
                converted = [[int(x) for x in row] for row in rounded]
            coordinates = {
                "space": "index",
                "points_xyz": converted,
                "grid": grid,
                "index_mode": index_mode,
            }

        inside = inside_medical_grid(indices, grid["size_xyz"])
        count = int(inside.sum())
        passed = not self.parameters["fail_if_outside"] or bool(inside.all())
        message = f"{count} of {len(points)} points inside the image"
        coordinates.update(model=MEDICAL_COORDINATE_MODEL, frame_id=frame_id)
        payload = {
            key: value
            for key, value in self.input_payloads["image"].items()
            if key not in ("spatial", "pyramid", "simpleitk")
        }
        return Result(
            {"coordinates": coordinates, "inside": inside.tolist(), "inside_count": count},
            payloads={port.name: payload for port in self.outputs},
            message=message,
            passed=passed,
            fail_reasons=[] if passed else [{"code": "outside_medical_grid", "message": message}],
        )


class IndexToMedicalPoint(_MedicalCoordinateTransform):
    type_id, title = "sitk.index_to_physical", "Voxel index to physical point"
    space = "index"
    process_inputs_readonly = True


class MedicalPointToIndex(_MedicalCoordinateTransform):
    type_id, title = "sitk.physical_to_index", "Physical point to voxel index"
    space = "physical"
    defaults = {**_MedicalCoordinateTransform.defaults, "index_mode": "continuous"}
    parameter_choices = {"index_mode": ("continuous", "nearest")}
    parameter_help = {
        **_MedicalCoordinateTransform.parameter_help,
        "index_mode": "Return subvoxel indices or round to the nearest voxel with ties toward +∞.",
    }
    process_inputs_readonly = True


def _review_axes(rows):
    axes = medical_coordinate_rows(rows, "oblique_axes")
    if axes.shape == (2, 3):
        magnitudes = np.max(np.abs(axes), axis=1)
        if np.all(magnitudes > 0):
            axes = axes / magnitudes[:, None]
            u, v = axes / np.linalg.norm(axes, axis=1)[:, None]
            projection = float(u @ v)
            if abs(projection) <= 1e-6:
                v = v - projection * u
                return np.array([u, v / np.linalg.norm(v)])
    raise ValidationError(
        "Oblique axes require two perpendicular, nonzero XYZ directions", "oblique_axes"
    )


class MedicalPlaneReview(MedicalTool):
    type_id, title, subtype = "sitk.review_plane", "Review a medical volume plane", "Geometry"
    plugin_review_dialog_label = "Review linked volume slices…"
    description = (
        "Sample a 3D medical volume and review labels and physical landmarks on the plane."
    )
    inputs = (
        Port("image", "sitk"),
        Port("center", "data", required=False, required_when_connected=True),
        Port("labels", "sitk", required=False, required_when_connected=True),
        Port("points", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("preview", "image"),
        Port("image", "image"),
        Port("mask", "image", required=False),
        Port("plane", "data"),
    )
    input_help = {
        "center": "One physical XYZ row or a one-point medical coordinate document.",
        "labels": "Optional scalar integer labels on the same physical grid as the volume.",
        "points": "Physical XYZ rows or a coordinate document in the reviewed volume's frame.",
    }
    defaults = {
        "orientation": "xy",
        "oblique_axes": [[1, 0, 0], [0, 1, 0]],
        "center_xyz": [],
        "frame_id": "",
        "width": 256,
        "height": 256,
        "pixel_spacing": 1.0,
        "interpolation": "linear",
        "window": "auto",
        "window_lower": 0.0,
        "window_upper": 255.0,
        "label": 1,
        "label_opacity": 0.45,
        "point_tolerance": 0.5,
    }
    parameter_choices = {
        "orientation": (*ORTHOGONAL_AXES, "oblique"),
        "interpolation": ("linear", "nearest"),
        "window": ("auto", "manual"),
    }
    parameter_ranges = {
        "width": NumericRange(1, 2048, whole=True),
        "height": NumericRange(1, 2048, whole=True),
        "pixel_spacing": NumericRange(1e-9),
        "window_lower": NumericRange(),
        "window_upper": NumericRange(),
        "label": NumericRange(1, 65535, whole=True),
        "label_opacity": NumericRange(0, 1),
        "point_tolerance": NumericRange(0),
    }
    parameter_help = {
        "orientation": "XY, XZ or YZ follows the native voxel axes. Oblique uses physical axes.",
        "oblique_axes": "Perpendicular XYZ directions for increasing columns and rows.",
        "center_xyz": "Physical XYZ center. Empty uses the volume center. A wired center wins.",
        "frame_id": "Physical frame name used to check wired coordinate documents.",
        "pixel_spacing": "Square pixel spacing in the native physical units.",
        "window": "Auto scales the sampled range. Manual uses the lower and upper intensities.",
        "label": "Integer value highlighted when a labels volume is wired.",
        "label_opacity": "Strength of the amber label tint in the color preview.",
        "point_tolerance": "Maximum landmark distance from the plane in physical units.",
    }
    process_inputs_readonly = True

    def create_plugin_review_dialog(self, parent, context):
        from .simpleitk_volume_review import MedicalVolumeReviewDialog

        snapshot = context.snapshot_processed_execution(output_ports=("plane",))
        return MedicalVolumeReviewDialog(parent, snapshot)

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_frame_id(None, p["frame_id"])
        center = p["center_xyz"]
        if center != [] and medical_coordinate_rows([center], "center_xyz").shape != (1, 3):
            raise ValidationError("Center must be a physical XYZ vector", "center_xyz")
        if p["orientation"] == "oblique":
            _review_axes(p["oblique_axes"])
        if p["window"] == "manual" and float(p["window_lower"]) >= float(p["window_upper"]):
            raise ValidationError("Window bounds must increase", "window_lower", "window_upper")

    def process(self, inputs):
        reference = inputs["image"]
        volume = require_medical(reference)
        if volume.GetDimension() != 3 or volume.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Plane review requires a scalar 3D volume")
        grid = geometry(volume)
        p = self.parameters
        frame_id = medical_frame_id(reference, p["frame_id"])
        center = self._center(inputs, volume, grid, frame_id)
        direction = np.array(grid["direction_xyz"]).reshape(3, 3)
        if p["orientation"] == "oblique":
            u, v = _review_axes(p["oblique_axes"])
        else:
            u, v = direction[:, ORTHOGONAL_AXES[p["orientation"]]].T
        size = [int(p["width"]), int(p["height"])]
        spacing = float(p["pixel_spacing"])
        window = None
        if p["window"] == "manual":
            window = [float(p["window_lower"]), float(p["window_upper"])]
        display = {
            "window": window,
            "interpolation": p["interpolation"],
            "label": int(p["label"]),
            "label_opacity": float(p["label_opacity"]),
        }
        plane = {
            **review_plane_geometry(center, u, v, size, spacing),
            "model": "simpleitk_review_plane_v1",
            "frame_id": frame_id,
            "grid": grid,
            "orientation": p["orientation"],
            "display": display,
        }
        drawings = {}
        if "points" in inputs:
            points = medical_coordinates_in_frame(
                inputs["points"], "points", "physical", frame_id, grid
            )
            tolerance = float(p["point_tolerance"])
            pixels = review_landmark_pixels(points, plane, tolerance)
            plane["landmarks"] = {
                "input_count": len(points),
                "visible_count": len(pixels),
                "tolerance": tolerance,
            }
            if self.generate_graphics and len(pixels):
                drawings["Physical landmarks"] = review_landmark_drawing(pixels)
        labels = require_medical(inputs["labels"]) if "labels" in inputs else None
        validate_review_labels(labels, volume)
        samples, color, mask = sample_review_plane(volume, labels, plane, display)
        graphics = {}
        if drawings and self.capture_graphics:
            annotated = color.copy()
            draw_review_landmarks(annotated, drawings["Physical landmarks"])
            graphics["Physical landmarks"] = annotated
        key = np.array([*plane["origin_xyz"], *u, *v, spacing, *size], dtype="<f8")
        signature = hashlib.sha256(key.tobytes()).hexdigest()[:24]
        payload = {
            name: value
            for name, value in self.input_payloads["image"].items()
            if name not in ("spatial", "pyramid", "simpleitk")
        }
        payload.update(
            spatial=frame(size, f"medical-review:{reference.identity}:{signature}"),
            medical_review_plane=plane,
        )
        return Result(
            {
                "preview": ImageArray(color, "bgr", payload),
                "image": ImageArray(samples, "gray", payload),
                "mask": NO_VALUE if mask is None else ImageArray(mask, "gray", payload),
                "plane": plane,
            },
            # Graphics resolve their source frame before image payload finalization.
            payloads={"preview": payload, "plane": {}},
            drawings=drawings,
            graphics=graphics,
        )

    def _center(self, inputs, volume, grid, frame_id):
        if "center" in inputs:
            points = medical_coordinates_in_frame(
                inputs["center"], "center", "physical", frame_id, grid
            )
            if len(points) != 1:
                raise ValidationError("Wire exactly one physical XYZ point", "center")
            center = points[0]
        elif self.parameters["center_xyz"]:
            center = np.array(self.parameters["center_xyz"], np.float64)
        else:
            middle = [(size - 1) / 2 for size in grid["size_xyz"]]
            center = np.array(volume.TransformContinuousIndexToPhysicalPoint(middle))
        index = np.array(volume.TransformPhysicalPointToContinuousIndex(center.tolist()))
        if not np.all((index >= -0.5) & (index < np.array(grid["size_xyz"]) - 0.5)):
            raise ValidationError("Review center must be inside the volume", "center", "center_xyz")
        return center


class MedicalThreshold(MedicalTool):
    type_id, title, subtype = "sitk.threshold", "Medical binary threshold", "Segmentation"
    defaults = {"lower": 0.0, "upper": 1000.0, "inside": 1, "outside": 0}
    parameter_ranges = {
        "lower": NumericRange(),
        "upper": NumericRange(),
        "inside": NumericRange(0, 255, whole=True),
        "outside": NumericRange(0, 255, whole=True),
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["lower"] > p["upper"]:
            raise ValidationError("Lower threshold must not exceed upper", "lower", "upper")

    def process(self, inputs):
        image = require_medical(inputs["image"])
        p = self.parameters
        if image.GetNumberOfComponentsPerPixel() != 1:
            raise ValidationError("Threshold expects a scalar image")
        # Floating work preserves noninteger threshold bounds for integer inputs.
        sitk = sitk_module()
        output = sitk.BinaryThreshold(
            sitk.Cast(image, sitk.sitkFloat64),
            p["lower"],
            p["upper"],
            int(p["inside"]),
            int(p["outside"]),
        )
        set_information(output, image_metadata(image))
        return self.wrapped_result(output)


class MedicalOtsu(MedicalTool):
    type_id, title, subtype = "sitk.otsu", "Medical Otsu threshold", "Segmentation"
    outputs = (*MedicalTool.outputs, Port("threshold", "number"))
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    defaults = {
        "bins": 128,
        "inside": 0,
        "outside": 1,
        "return_bin_midpoint": True,
        "mask_value": 1,
        "mask_output": True,
    }
    parameter_ranges = {
        "bins": NumericRange(2, 65536, whole=True),
        "inside": NumericRange(0, 255, whole=True),
        "outside": NumericRange(0, 255, whole=True),
        "mask_value": NumericRange(0, 255, whole=True),
    }
    parameter_help = {
        "mask_value": "Only this uint8 mask label contributes to the histogram.",
        "mask_output": "When a mask is supplied, zero output outside its selection.",
    }

    def process(self, inputs):
        image = require_medical(inputs["image"])
        if image.GetNumberOfComponentsPerPixel() != 1:
            raise ValidationError("Otsu threshold expects a scalar image")
        operator = sitk_module().OtsuThresholdImageFilter()
        operator.SetNumberOfHistogramBins(int(self.parameters["bins"]))
        operator.SetInsideValue(int(self.parameters["inside"]))
        operator.SetOutsideValue(int(self.parameters["outside"]))
        operator.SetReturnBinMidpoint(bool(self.parameters["return_bin_midpoint"]))
        if "mask" in inputs:
            mask = require_medical(inputs["mask"])
            if mask.GetPixelID() != sitk_module().sitkUInt8 or not same_geometry(image, mask):
                raise ValidationError(
                    "Otsu mask must be scalar uint8 on the same physical voxel grid"
                )
            operator.SetMaskValue(int(self.parameters["mask_value"]))
            operator.SetMaskOutput(bool(self.parameters["mask_output"]))
            output = operator.Execute(image, mask)
        else:
            output = operator.Execute(image)
        set_information(output, image_metadata(image))
        result = self.wrapped_result(output)
        result.outputs["threshold"] = float(operator.GetThreshold())
        return result


_RESAMPLE_INTERPOLATION = {
    "nearest": "sitkNearestNeighbor",
    "linear": "sitkLinear",
    "bspline": "sitkBSpline",
}


class MedicalResample(MedicalTool):
    type_id, title = "sitk.resample", "Resample medical image to reference"
    subtype = "Geometry"
    description = "Sample a moving medical image on a reference image's physical grid."
    inputs = (
        Port("image", "sitk"),
        Port("reference", "sitk"),
        Port("transform", "data", required=False, required_when_connected=True),
        Port("displacement", "sitk", required=False, required_when_connected=True),
    )
    input_help = {
        "image": "Moving image to sample.",
        "reference": "Defines output size, spacing, origin and direction.",
        "transform": "Output-to-input matrix or verified affine, B-spline or chain record.",
        "displacement": "Physical fixed-to-moving vectors on the exact reference grid.",
    }
    defaults = {
        "interpolation": "linear",
        "output_type": "source",
        "outside": "constant",
        "outside_value": 0.0,
        "output_to_input": [],
        "resampling_settings": "block",
    }
    parameter_choices = {
        "interpolation": tuple(_RESAMPLE_INTERPOLATION),
        "output_type": ("source", "float32", "float64"),
        "outside": ("constant", "nearest_edge"),
        "resampling_settings": ("block", "record"),
    }
    parameter_ranges = {"outside_value": NumericRange()}
    parameter_help = {
        "interpolation": "Use nearest for discrete labels. Linear and cubic B-spline mix values.",
        "output_type": "Keep the moving image's sample type or use floats for fractional values.",
        "outside": "Fill outside the moving image with a constant or nearest edge samples.",
        "outside_value": "Constant background in output sample units.",
        "output_to_input": "Homogeneous affine matrix from reference physical coordinates to "
        "moving image physical coordinates, or a transform record. Empty uses identity.",
        "resampling_settings": "Use these parameters or replay the intensity settings in a record.",
    }
    process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if isinstance(p["output_to_input"], dict):
            read_transform_record(p["output_to_input"])
        else:
            medical_affine(p["output_to_input"], "output_to_input")

    def process(self, inputs):
        sitk = sitk_module()
        moving = require_medical(inputs["image"])
        reference = require_medical(inputs["reference"])
        dimension = moving.GetDimension()
        if dimension != reference.GetDimension():
            raise ValidationError("Moving and reference images must have the same dimension")

        p = self.parameters
        matrix_field = "transform" if "transform" in inputs else "output_to_input"
        supplied = inputs.get("transform", p["output_to_input"])
        record = matrix = None
        field = require_medical(inputs["displacement"]) if "displacement" in inputs else None
        if field is not None:
            if "transform" in inputs or p["resampling_settings"] == "record":
                raise ValidationError(
                    "Use either a displacement field or a transform record/matrix"
                )
            transform = displacement_transform(
                sitk,
                field,
                reference,
                moving,
                self.input_payloads["displacement"].get("medical_displacement"),
            )
        else:
            record = supplied if isinstance(supplied, dict) else None
            if record is None:
                matrix = medical_affine(supplied, matrix_field)
                transform = medical_affine_transform(sitk, matrix, dimension, matrix_field)
            else:
                transform, matrix = transform_for_images(sitk, record, reference, moving)
            if p["resampling_settings"] == "record":
                if record is None or record["resampling"] is None:
                    raise ValidationError(
                        "Intensity replay needs a record with resampling settings"
                    )
                p = {**p, **record["resampling"]}

        pixel_id = moving.GetPixelID()
        components = moving.GetNumberOfComponentsPerPixel()
        if p["output_type"] != "source":
            vector = moving.GetPixelIDTypeAsString().startswith("vector")
            prefix = "sitkVector" if vector else "sitk"
            pixel_id = getattr(sitk, prefix + p["output_type"].capitalize())
        dtype = pixel_types()[pixel_id]
        check_allocation(reference.GetSize(), components, dtype.itemsize)
        # ITK samples through a double accumulator, even in nearest-neighbor mode.
        if dtype.kind in "iu" and dtype.itemsize == 8:
            values = sitk.GetArrayViewFromImage(moving)
            if int(values.min()) < -(2**53) or int(values.max()) > 2**53:
                raise ValidationError("Use integer samples within ±2^53 for exact resampling")

        raw_fill = p["outside_value"]
        fill = float(raw_fill)
        if p["outside"] == "constant":
            if dtype.kind in "iu":
                limits = np.iinfo(dtype)
                integer = raw_fill if type(raw_fill) is int else int(fill)
                valid = fill.is_integer() and limits.min <= integer <= limits.max
                if dtype.itemsize == 8:
                    valid = valid and abs(integer) <= 2**53
            else:
                valid = abs(fill) <= np.finfo(dtype).max
            if not valid:
                raise ValidationError(
                    "Outside value cannot be represented by the output type", "outside_value"
                )

        operator = sitk.ResampleImageFilter()
        operator.SetReferenceImage(reference)
        operator.SetTransform(transform)
        operator.SetInterpolator(getattr(sitk, _RESAMPLE_INTERPOLATION[p["interpolation"]]))
        operator.SetOutputPixelType(pixel_id)
        operator.SetDefaultPixelValue(fill)
        operator.SetUseNearestNeighborExtrapolator(p["outside"] == "nearest_edge")
        payload = copy.deepcopy(self.input_payloads["image"])
        for key in ("spatial", "pyramid", "simpleitk"):
            payload.pop(key, None)
        output = MedicalImage(operator.Execute(moving), payload)
        info = output.describe()
        if field is not None:
            info.update(transform_model="displacement", transform_direction="fixed_to_moving")
        elif record is not None and matrix is None:
            info.update(transform_model=record["model"], transform_direction=record["direction"])
        else:
            info["output_to_input"] = (np.eye(dimension + 1) if matrix is None else matrix).tolist()
        info["interpolation"] = p["interpolation"]
        if record is not None:
            info["transform_revision"] = record["revision"]
        return Result({"image": output, "info": info}, payloads={"image": payload, "info": {}})


class MedicalLabelOverlap(MedicalTool):
    type_id, title, subtype = "sitk.label_overlap", "Medical label overlap / Dice", "Measurements"
    inputs = (Port("image", "sitk"), Port("reference", "sitk"))
    outputs = (*MedicalTool.outputs, Port("metrics", "data"))
    defaults = {
        "label": 1,
        "minimum_dice": 0.0,
        "geometry_tolerance": 0.000001,
        "allow_integral_float": True,
    }
    parameter_ranges = {
        "label": NumericRange(1, 65535, whole=True),
        "minimum_dice": NumericRange(0, 1),
        "geometry_tolerance": NumericRange(0, 0.001),
    }
    parameter_help = {
        "label": "Nonzero label measured against reference; background excluded.",
        "geometry_tolerance": "Absolute tolerance for spacing/origin/direction. "
        "No implicit registration or resampling is performed.",
        "allow_integral_float": "Accept floating label files only when every voxel is finite "
        "and exactly a whole number. Probability maps are rejected.",
    }

    def process(self, inputs):
        sitk = sitk_module()
        image, reference = require_medical(inputs["image"]), require_medical(inputs["reference"])
        if image.GetDimension() != reference.GetDimension() or not same_geometry(
            image, reference, tolerance=float(self.parameters["geometry_tolerance"])
        ):
            raise ValidationError("Prediction/reference must share the same physical voxel grid")
        for value in (image, reference):
            kind = pixel_types()[value.GetPixelID()].kind
            if value.GetNumberOfComponentsPerPixel() != 1:
                raise ValidationError("Label overlap needs scalar label images")
            if kind == "f" and self.parameters["allow_integral_float"]:
                flat = sitk.GetArrayViewFromImage(value).reshape(-1)
                for start in range(0, flat.size, 1_000_000):
                    chunk = flat[start : start + 1_000_000]
                    if not np.isfinite(chunk).all() or not np.equal(chunk, np.rint(chunk)).all():
                        raise ValidationError(
                            "Floating label images must contain finite whole "
                            "numbers; probability maps are not labels"
                        )
            elif kind not in "iu":
                raise ValidationError("Enable integral floating labels or supply integer labels")
        label = int(self.parameters["label"])
        # Binary masks bound the filter's label table even for high-valued uint64 labels.
        predicted, truth = sitk.Equal(image, label), sitk.Equal(reference, label)
        statistics = sitk.StatisticsImageFilter()
        statistics.Execute(predicted)
        predicted_count = int(statistics.GetSum())
        statistics.Execute(truth)
        reference_count = int(statistics.GetSum())
        if predicted_count == reference_count == 0:
            raise ValidationError("Selected label is absent in both inputs; Dice is undefined")
        # Treat explicitly tolerated geometry differences as rounding, without resampling.
        truth.CopyInformation(predicted)
        operator = sitk.LabelOverlapMeasuresImageFilter()
        operator.Execute(predicted, truth)
        dice, jaccard = (
            float(operator.GetDiceCoefficient()),
            float(operator.GetJaccardCoefficient()),
        )
        passed = dice >= float(self.parameters["minimum_dice"])
        metrics = {
            "label": label,
            "dice": dice,
            "jaccard": jaccard,
            "predicted_voxels": predicted_count,
            "reference_voxels": reference_count,
            "false_negative_error": (
                float(operator.GetFalseNegativeError()) if reference_count else None
            ),
            "false_positive_error": (
                float(operator.GetFalsePositiveError()) if predicted_count else None
            ),
        }
        return Result(
            {"image": inputs["image"], "info": inputs["image"].describe(), "metrics": metrics},
            passed=passed,
            score=dice,
            message=f"Label {label}: Dice {dice:.6f}, Jaccard {jaccard:.6f}",
            fail_reasons=[]
            if passed
            else [{"code": "label_dice", "message": "Label overlap below minimum Dice"}],
        )


SIMPLEITK_BLOCKS = (
    ReadMedicalImage,
    ReadMedicalCases,
    ReadDicomSeries,
    ReadMedicalTiles,
    ReadMedicalFrames,
    TrimMedicalTile,
    AssembleMedicalTiles,
    WriteMedicalImage,
    MedicalToOpenCV,
    OpenCVToMedical,
    ReadMedicalMetadata,
    ApplyMedicalMetadata,
    InsertMedicalSlice,
    MedicalWindow,
    MedicalGaussian,
    MedicalAnisotropicDiffusion,
    MedicalBilateral,
    MedicalMedian,
    MedicalGradient,
    MedicalLaplacian,
    MedicalN4BiasCorrection,
    MedicalThreshold,
    MedicalOtsu,
    MedicalMultiOtsu,
    MedicalLabelSelect,
    MedicalApplyMask,
    MedicalLabelCompose,
    MedicalWatershedMarkers,
    MedicalWatershed,
    MedicalFastMarching,
    MedicalGeodesicContour,
    MedicalRegionGrow,
    MedicalMorphology,
    MedicalConnectedComponents,
    MedicalLabelVote,
    MedicalStaple,
    ComposeMedicalChannels,
    MedicalVectorConfidenceGrow,
    MedicalEdgeSpeed,
    MedicalCanny,
    MeasureMedicalSphere,
    MedicalDemonsRegistration,
    ApplyMedicalDisplacement,
    MedicalLabelOverlap,
    MedicalLabelBoundaries,
    MedicalLabelStatistics,
    MedicalResample,
    MedicalLandmarkRegistration,
    MedicalTranslationRegistration,
    MedicalRigidRegistration,
    MedicalSimilarityRegistration,
    MedicalAffineRegistration,
    MedicalBSplineRegistration,
    MedicalDisplacementQuality,
    IndexToMedicalPoint,
    MedicalPointToIndex,
    MapMedicalPoints,
    MedicalPlaneReview,
    InvertMedicalDisplacement,
    ComposeMedicalTransforms,
    LoadMedicalTransform,
    SaveMedicalTransform,
)
