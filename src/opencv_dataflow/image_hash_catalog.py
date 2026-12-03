"""Versioned image hash catalogs with native distance and similarity ranking."""

import json

import cv2

from .classifier_common import (
    canonical_json,
    model_revision,
    prediction_drawing,
    validate_prediction_image,
)
from .core import Block, Port, Result
from .geometry_fileio import exclusive_output
from .image_hash import (
    DESCRIPTOR_MODEL,
    HASH_MODEL,
    hash_bits,
    perceptual_comparator,
    perceptual_comparison,
    radial_has_variation,
    read_descriptor,
    read_hash,
)
from .ml_common import local_path
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, FlowGroup

CATALOG_MODEL = "opencv_image_hash_catalog_v1"
MAX_ENTRIES = 2048
MAX_BYTES = 8 * 1024**2


def valid_id(value):
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 128
        and value.isprintable()
        and value.strip() == value
    )


def validate_ids(values):
    if (
        not isinstance(values, (list, tuple))
        or len(values) > MAX_ENTRIES
        or any(not valid_id(item) for item in values)
        or len(set(values)) != len(values)
    ):
        raise ValidationError(
            "Image IDs must be distinct printable strings of 1–128 characters", "image_ids"
        )


def decode_image_hash(record, field):
    if not isinstance(record, dict):
        raise ValidationError("Connect a versioned image hash record", field)
    model = record.get("model")
    if model == HASH_MODEL:
        method, options, values, _ = read_hash(record, field)
        encoding = {"hex": values.tobytes().hex()}
        metric, usable = "hamming", True
    elif model == DESCRIPTOR_MODEL:
        method, options, values, uniform = read_descriptor(record, field)
        encoding = {"values": values.reshape(-1).tolist()}
        if method == "radial_variance":
            encoding["uniform_input"] = uniform
            metric, usable = "radial_similarity", radial_has_variation(values, uniform)
        else:
            metric, usable = "color_distance", True
    else:
        raise ValidationError("Connect a versioned image hash record", field)
    identity = {"model": model, "method": method, "options": options, "metric": metric}
    canonical = {"model": model, "method": method, "options": options, **encoding}
    return identity, canonical, values, usable


def read_catalog(catalog):
    if (
        not isinstance(catalog, dict)
        or catalog.get("model") != CATALOG_MODEL
        or set(catalog) != {"model", "contract", "entries", "revision"}
    ):
        raise ValidationError("Connect a versioned image hash catalog", "catalog")
    entries = catalog["entries"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_ENTRIES:
        raise ValidationError(f"Image hash catalogs need 1–{MAX_ENTRIES} entries", "catalog")
    ids, rows = [], []
    for item in entries:
        if not isinstance(item, dict) or set(item) != {"id", "hash"}:
            raise ValidationError("Catalog entries need an image ID and hash", "catalog")
        ids.append(item["id"])
        identity, canonical, values, usable = decode_image_hash(item["hash"], "catalog")
        if identity != catalog["contract"] or canonical != item["hash"]:
            raise ValidationError(
                "Catalog hash method, settings, or record fields differ", "catalog"
            )
        if not usable:
            raise ValidationError(
                "Radial catalog entries need varying image and hash values", "catalog"
            )
        rows.append(values)
    validate_ids(ids)
    if catalog["revision"] != model_revision(catalog):
        raise ValidationError("Image hash catalog revision differs from its contents", "catalog")
    return ids, rows


def read_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"Duplicate image hash catalog key {key}", "catalog")
        result[key] = value
    return result


def reject_constant(value):
    raise ValidationError("Image hash catalogs require finite numbers", "catalog")


class BuildImageHashCatalog(Block):
    type_id, title = "inspect.build_image_hash_catalog", "Build image hash catalog"
    category, block_type, subtype = "Inspection", "Inspection", "Image hashes"
    description = (
        "Build a sealed reference catalog from hashes computed with one method and settings."
    )
    inputs = (
        Port("hashes", "any"),
        Port("image_ids", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("catalog", "data"), Port("count", "number"))
    defaults = {"image_ids": []}
    parameter_help = {
        "image_ids": "One unique ID per hash, in input order. A wired list overrides this setting."
    }
    input_help = {
        "hashes": "A hash, list of hashes, or a FlowGroup from Batch serial entries.",
        "image_ids": "Optional explicit list of stable image IDs. Use one per entry.",
    }
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        validate_ids(p["image_ids"])

    def process(self, inputs):
        source = inputs["hashes"]
        provided = inputs.get("image_ids", self.parameters["image_ids"])
        validate_ids(provided)
        if isinstance(source, FlowGroup):
            hashes = [packet.value for packet in source.items]
            tickets = [packet.payload.get("ticket", {}) for packet in source.items]
            labels = source.labels
        else:
            hashes = source if isinstance(source, list) else [source]
            tickets = [self.input_payloads["hashes"].get("ticket", {})] if len(hashes) == 1 else []
            labels = ()
        if not 1 <= len(hashes) <= MAX_ENTRIES:
            raise ValidationError(f"Image hash catalog needs 1–{MAX_ENTRIES} images", "hashes")
        ids = provided or self.default_ids(tickets, labels, len(hashes))
        if len(ids) != len(hashes):
            raise ValidationError("Supply one image ID for each hash", "image_ids")
        validate_ids(ids)
        contract, entries = None, []
        for image_id, item in zip(ids, hashes, strict=True):
            identity, payload, _, usable = decode_image_hash(item, "hashes")
            if contract is not None and contract != identity:
                raise ValidationError(
                    "Catalog hashes must use the same method and settings", "hashes"
                )
            if not usable:
                raise ValidationError(
                    f"Radial hash for {image_id} needs image and descriptor variation", "hashes"
                )
            entries.append({"id": image_id, "hash": payload})
            contract = identity
        catalog = {"model": CATALOG_MODEL, "contract": contract, "entries": entries}
        catalog["revision"] = model_revision(catalog)
        return Result(
            {"catalog": catalog, "count": len(entries)},
            message=f"Built catalog with {len(entries)} image hashes",
        )

    @staticmethod
    def default_ids(tickets, labels, count):
        if tickets and all(ticket.get("kind") == "string" for ticket in tickets):
            return [ticket["value"] for ticket in tickets]
        if labels and all(valid_id(label) for label in labels) and len(set(labels)) == count:
            return labels
        return [f"image-{index}" for index in range(1, count + 1)]


class SaveImageHashCatalog(Block):
    type_id, title = "output.save_image_hash_catalog", "Save image hash catalog"
    category, block_type, subtype = "Output", "Output", "Image hashes"
    inputs = (Port("catalog", "data"),)
    outputs = (Port("path", "text"),)
    defaults = {"path": "image-hashes.json"}
    preview_safe = False

    def process(self, inputs):
        catalog = inputs["catalog"]
        read_catalog(catalog)
        path = local_path(self, self.parameters["path"])
        data = (canonical_json(catalog) + "\n").encode("utf-8")
        with exclusive_output(
            path, ".image-hashes-", MAX_BYTES, "Image hash catalog exceeds 8 MiB"
        ) as stream:
            stream.write(data)
        return Result({"path": str(path)}, message=f"Saved {len(catalog['entries'])} image hashes")


class LoadImageHashCatalog(Block):
    type_id, title = "inspect.load_image_hash_catalog", "Load image hash catalog"
    category, block_type, subtype = "Input", "Input", "Image hashes"
    outputs = (Port("catalog", "data"), Port("count", "number"))
    defaults = {"path": ""}
    project_asset_parameters = (*Block.project_asset_parameters, "path")
    preview_safe = True

    def process(self, inputs):
        path = local_path(self, self.parameters["path"])
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValidationError("Image hash catalog exceeds 8 MiB", "path")
        try:
            catalog = json.loads(raw, object_pairs_hook=read_object, parse_constant=reject_constant)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Choose a valid image hash catalog JSON file", "path") from exc
        ids, _ = read_catalog(catalog)
        return Result(
            {"catalog": catalog, "count": len(ids)}, message=f"Loaded {len(ids)} image hashes"
        )


class SearchImageHashCatalog(Block):
    type_id, title = "inspect.search_image_hash_catalog", "Search image hash catalog"
    category, block_type, subtype = "Inspection", "Inspection", "Image hashes"
    description = "Rank saved image hashes by the query's matching native metric."
    inputs = (
        Port("query", "data"),
        Port("catalog", "data"),
        Port("image", required=False, required_when_connected=True),
    )
    outputs = (
        Port("results", "data"),
        Port("image_id", "text"),
        Port("count", "number"),
        Port("distance", "number", required=False),
        Port("similarity", "float", required=False),
        Port("image", required=False),
        Port("report", "data"),
    )
    defaults = {
        "top_k": 5,
        "minimum_results": 1,
        "check_threshold": False,
        "maximum_hamming_distance": 8,
        "maximum_color_distance": 1.0,
        "minimum_radial_similarity": 0.8,
    }
    parameter_ranges = {
        "top_k": NumericRange(1, 128, whole=True),
        "minimum_results": NumericRange(1, 128, whole=True),
        "maximum_hamming_distance": NumericRange(0, 961, whole=True),
        "maximum_color_distance": NumericRange(0),
        "minimum_radial_similarity": NumericRange(0, 1),
    }
    parameter_help = {
        "top_k": "Keep up to this many matches after applying any threshold.",
        "minimum_results": "Require this many retained matches to pass.",
        "maximum_hamming_distance": "Inclusive limit in differing bits for binary hashes.",
        "maximum_color_distance": "Inclusive maximum native Color Moment distance.",
        "minimum_radial_similarity": "Inclusive minimum Radial Variance correlation.",
    }
    input_help = {
        "image": "Optional review image from the same grid and ticket as the query.",
    }
    output_help = {
        "results": "Ranked catalog entries, with native distances or correlations.",
        "image_id": "Stable ID of the closest accepted entry. Empty if there is no match.",
        "report": "Catalog revision, hash contract, score direction and active threshold.",
    }
    payload_reference = "query"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["minimum_results"] > p["top_k"]:
            raise ValidationError("Minimum results cannot exceed Top k", "minimum_results", "top_k")
        if type(p["check_threshold"]) is not bool:
            raise ValidationError("Threshold checking must be on or off", "check_threshold")

    def process(self, inputs):
        catalog = inputs["catalog"]
        ids, references = read_catalog(catalog)
        identity, _, query, usable = decode_image_hash(inputs["query"], "query")
        if identity != catalog["contract"]:
            raise ValidationError(
                "Query and catalog hash methods or settings differ", "query", "catalog"
            )
        image = validate_prediction_image(self, inputs, 1, samples_port="query")
        metric, method, options = (identity[key] for key in ("metric", "method", "options"))
        p = self.parameters
        limits = {
            "hamming": int(p["maximum_hamming_distance"]),
            "color_distance": float(p["maximum_color_distance"]),
            "radial_similarity": float(p["minimum_radial_similarity"]),
        }
        higher = metric == "radial_similarity"
        field = "similarity" if higher else "distance"
        limit = limits[metric] if p["check_threshold"] else None
        matches = []
        if usable:
            binary = metric == "hamming"
            algorithm = None if binary else perceptual_comparator(method, options)
            bits = hash_bits(method, options) if binary else None
            for index, (image_id, reference) in enumerate(zip(ids, references, strict=True)):
                value = (
                    int(cv2.norm(query, reference, cv2.NORM_HAMMING))
                    if binary
                    else perceptual_comparison(algorithm, method, query, reference)[0]
                )
                if limit is not None and (value < limit if higher else value > limit):
                    continue
                row = {"image_id": image_id, "catalog_index": index, field: value}
                if binary:
                    row["bit_fraction"] = value / bits
                matches.append(row)
        matches.sort(key=lambda row: -row[field] if higher else row[field])
        ranked = matches[: int(p["top_k"])]
        best = ranked[0] if ranked else {}
        passed = usable and len(ranked) >= p["minimum_results"]
        if not usable:
            message, reason = (
                "Radial query needs image and descriptor variation",
                "radial_hash_degenerate",
            )
        elif ranked:
            message = f"{best['image_id']}: {field} {best[field]:.6g}"
            reason = "image_hash_catalog.insufficient_matches"
        else:
            message, reason = "No catalog matches", "image_hash_catalog.insufficient_matches"
        return Result(
            {
                "results": ranked,
                "image_id": best.get("image_id", ""),
                "count": len(ranked),
                "distance": best.get("distance", NO_VALUE),
                "similarity": best.get("similarity", NO_VALUE),
                "image": image,
                "report": {
                    "catalog_revision": catalog["revision"],
                    "contract": identity,
                    "direction": "higher" if higher else "lower",
                    "threshold": limit,
                    "catalog_count": len(ids),
                    "accepted_before_top_k": len(matches),
                    "status": "ok" if usable else "insufficient_radial_variation",
                },
            },
            passed=passed,
            fail_reasons=[]
            if passed
            else [
                {
                    "code": reason,
                    "message": f"{message}. Required {p['minimum_results']} matches.",
                }
            ],
            message=message,
            drawings=prediction_drawing(self, image, message, passed, "Image hash search"),
            payloads={"image": self.input_payloads["image"]} if image is not NO_VALUE else {},
        )


IMAGE_HASH_CATALOG_BLOCKS = (
    BuildImageHashCatalog,
    SaveImageHashCatalog,
    LoadImageHashCatalog,
    SearchImageHashCatalog,
)
