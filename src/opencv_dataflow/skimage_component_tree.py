"""Source-bound max-trees and grayscale area opening."""

from dataclasses import dataclass, field
from math import prod

import numpy as np

from .active_contours import _boundary_drawing
from .core import Block, Port, Result
from .label_measurement import raster_digest
from .parameter_validation import NumericRange, ValidationError
from .payloads import ValuePacket, require_same_frame
from .processing import image_value
from .selection import selection_mask
from .skimage_morphology import _IMAGE_SELECTION_INPUTS, _morphology_module

_MAX_PIXELS = 2_100_000
_CONNECTIVITY = {"4": 1, "8": 2}
_TREE = Port("tree", "any", required=False, required_when_connected=True)


def _check_grid(shape):
    if len(shape) != 2 or min(shape) < 3 or max(shape) > 8192 or prod(shape) > _MAX_PIXELS:
        raise ValidationError(
            "Component trees need a 2D image with axes of 3–8192 and up to 2.1M pixels"
        )


def _samples(image):
    _check_grid(image.shape)
    values = image_value(image, require_finite=True, allow_labels=True)
    work = np.ascontiguousarray(values)
    # The native routines request writable buffers even for read-only operands.
    return work if work.flags.writeable else work.copy()


@dataclass(frozen=True, slots=True)
class ComponentTree:
    """Immutable, bounded parent and traversal buffers with source identity."""

    shape: tuple[int, int]
    connectivity: str
    polarity: str
    source_sha256: str
    _parent_bytes: bytes = field(repr=False)
    _traversal_bytes: bytes = field(repr=False)

    def __post_init__(self):
        if type(self.shape) is not tuple or any(type(size) is not int for size in self.shape):
            raise ValidationError("Component tree shape must contain integer dimensions")
        _check_grid(self.shape)
        if (
            type(self.connectivity) is not str
            or self.connectivity not in _CONNECTIVITY
            or type(self.polarity) is not str
            or self.polarity not in ("bright", "dark")
            or type(self.source_sha256) is not str
            or len(self.source_sha256) != 64
            or not all(char in "0123456789abcdef" for char in self.source_sha256)
        ):
            raise ValidationError("Invalid component tree source identity")
        size = prod(self.shape)
        for buffer in (self._parent_bytes, self._traversal_bytes):
            if type(buffer) is not bytes or len(buffer) != size * np.dtype(np.int64).itemsize:
                raise ValidationError("Component tree buffers must match the image size")

        parent, order = self.parent.ravel(), self.traversal
        if parent.min() < 0 or parent.max() >= size or order.min() < 0 or order.max() >= size:
            raise ValidationError("Component tree contains pixel indices outside its image")
        positions = np.full(size, -1, dtype=np.int32)
        positions[order] = np.arange(size, dtype=np.int32)
        if np.any(positions == -1):
            raise ValidationError("Component tree traversal must contain every pixel exactly once")
        root, children = order[0], order[1:]
        if parent[root] != root or np.any(positions[parent[children]] >= positions[children]):
            raise ValidationError(
                "Component tree traversal must place each parent before its child"
            )

    @property
    def parent(self):
        return np.frombuffer(self._parent_bytes, dtype=np.int64).reshape(self.shape)

    @property
    def traversal(self):
        return np.frombuffer(self._traversal_bytes, dtype=np.int64)

    def __deepcopy__(self, memo):
        # Graph branches can share these immutable buffers.
        return self

    def describe(self):
        return {
            "model": "skimage_max_tree_v1",
            "image_size": list(reversed(self.shape)),
            "connectivity": self.connectivity,
            "polarity": self.polarity,
            "source_sha256": self.source_sha256,
            "root_index": int(self.traversal[0]),
            "storage_bytes": len(self._parent_bytes) + len(self._traversal_bytes),
        }


class MaxTree(Block):
    type_id, title = "skimage.max_tree", "Build component tree"
    category = block_type = "Image processing"
    subtype = "Morphology"
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    inputs = (Port("image"),)
    outputs = (Port("tree", "any"), Port("parent"), Port("info", "data"))
    defaults = {"connectivity": "4", "polarity": "bright"}
    parameter_choices = {"connectivity": tuple(_CONNECTIVITY), "polarity": ("bright", "dark")}
    parameter_help = {
        "connectivity": "4 connects edge neighbors. 8 includes diagonals.",
        "polarity": "Bright builds a max-tree on the source. Dark uses scikit-image's inversion.",
    }
    input_help = {"image": "A finite 2D grayscale intensity image."}

    def process(self, inputs):
        samples = _samples(inputs["image"])
        p = self.parameters
        morphology = _morphology_module()
        work = samples
        if p["polarity"] == "dark":
            from skimage.util import invert

            work = invert(samples)
        parent, traversal = morphology.max_tree(work, connectivity=_CONNECTIVITY[p["connectivity"]])
        tree = ComponentTree(
            samples.shape,
            p["connectivity"],
            p["polarity"],
            raster_digest(samples),
            parent.tobytes(),
            traversal.tobytes(),
        )
        return Result(
            {"tree": tree, "parent": parent.astype(np.int32), "info": tree.describe()},
            message=f"{p['polarity'].capitalize()} component tree for {samples.size} pixels",
        )


class AreaOpening(Block):
    type_id, title = "skimage.area_opening", "Grayscale area opening"
    category = block_type = "Image processing"
    subtype = "Morphology"
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    inputs = (*_IMAGE_SELECTION_INPUTS, _TREE)
    outputs = (Port("image"), Port("changed", visual_type="mask"), Port("info", "data"))
    defaults = {"area_threshold": 64, "connectivity": "4"}
    parameter_choices = {"connectivity": tuple(_CONNECTIVITY)}
    parameter_ranges = {"area_threshold": NumericRange(0, _MAX_PIXELS, whole=True)}
    parameter_help = {
        "area_threshold": "Keep bright components of this area or larger at each intensity level.",
        "connectivity": "4 joins edges and 8 also joins diagonals. Match any wired tree.",
    }
    input_help = {
        "image": "A finite 2D grayscale intensity image.",
        "tree": "Optional bright tree built from the same source and connectivity.",
        "mask": "Optional output selection. Component area is evaluated on the full image.",
        "region": "Optional output selection, intersected with a wired mask.",
    }

    def _reuse(self, inputs, samples):
        tree = inputs["tree"]
        if type(tree) is not ComponentTree:
            raise ValidationError("Connect a tree from Build component tree")
        if tree.polarity != "bright":
            raise ValidationError("Area opening requires a bright component tree")
        if tree.connectivity != self.parameters["connectivity"]:
            raise ValidationError(
                "Component tree connectivity must match area opening", "connectivity"
            )
        if tree.shape != samples.shape or tree.source_sha256 != raster_digest(samples):
            raise ValidationError("Component tree must come from the same source pixels and dtype")
        frame_error = "Component tree uses a different image coordinate frame"
        try:
            require_same_frame(
                (inputs["image"], ValuePacket(tree, self.input_payloads["tree"])),
                message=frame_error,
            )
        except ValueError as exc:
            raise ValidationError(frame_error) from exc
        return {"parent": tree.parent.copy(), "tree_traverser": tree.traversal.copy()}

    def process(self, inputs):
        source = inputs["image"]
        samples = _samples(source)
        selection = selection_mask(inputs, source)
        p = self.parameters
        options = self._reuse(inputs, samples) if "tree" in inputs else {}
        result = _morphology_module().area_opening(
            samples,
            area_threshold=int(p["area_threshold"]),
            connectivity=_CONNECTIVITY[p["connectivity"]],
            **options,
        )
        if selection is not None:
            result[selection == 0] = samples[selection == 0]
        changed = (result != samples).astype(np.uint8) * 255
        count = int(np.count_nonzero(changed))
        return Result(
            {
                "image": result,
                "changed": changed,
                "info": {"changed_pixels": count, "tree_reused": bool(options)},
            },
            drawings={"changed": _boundary_drawing(changed)} if self.generate_graphics else {},
            message=f"Lowered {count} pixels",
        )
