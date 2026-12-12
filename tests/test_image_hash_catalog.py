"""Verify catalog interchange and near-duplicate ranking with native metrics."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/image_hash_catalog"
ASSETS = EXAMPLE / "assets"
BUILD = "inspect.build_image_hash_catalog"
SAVE = "output.save_image_hash_catalog"
LOAD = "inspect.load_image_hash_catalog"
SEARCH = "inspect.search_image_hash_catalog"
IDS = ["bracket.png", "valve.png", "flange.png"]


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


def image(filename):
    return cv2.imdecode(np.fromfile(ASSETS / filename, np.uint8), cv2.IMREAD_COLOR)


def open_catalog(registry, path):
    load = registry.create(LOAD, parameters={"path": str(path)})
    result = load.execute({})
    assert result and result.passed, load.error
    return result.outputs["catalog"]


def measure(query, reference):
    if "hex" in query:
        diff = int(query["hex"], 16) ^ int(reference["hex"], 16)
        return diff.bit_count()
    if query["method"] == "color_moment":
        return 10000 * np.linalg.norm(np.subtract(query["values"], reference["values"]))
    a, b = (np.asarray(record["values"], dtype=float) for record in (query, reference))
    a, b = a - a.mean(), b - b.mean()
    return max(a @ np.roll(b, shift) for shift in range(len(b))) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


@pytest.mark.local_examples
@pytest.mark.parametrize(
    ("fixture", "method", "options", "gate", "field"),
    [
        ("average", "average", {}, "maximum_hamming_distance", "distance"),
        ("perceptual", "perceptual", {}, "maximum_hamming_distance", "distance"),
        ("block_mean_0", "block_mean", {"block_mode": "0"}, "maximum_hamming_distance", "distance"),
        ("block_mean_1", "block_mean", {"block_mode": "1"}, "maximum_hamming_distance", "distance"),
        ("marr_hildreth", "marr_hildreth", {}, "maximum_hamming_distance", "distance"),
        ("color_moment", "color_moment", {}, "maximum_color_distance", "distance"),
        ("radial_variance", "radial_variance", {}, "minimum_radial_similarity", "similarity"),
    ],
)
def test_reopened_catalog_ranks_native_metrics_and_checks_inclusive_gate(
    registry, fixture, method, options, gate, field
):
    catalog = open_catalog(registry, ASSETS / f"{fixture}-catalog.json")
    hasher = registry.create("cv.image_hash", parameters={"method": method, **options})
    clock = TicketClock("test")
    ticket = clock.issue("camera", "fixed", "bracket-query.jpg")
    query_image = ValuePacket(image("bracket-query.jpg"), {"ticket": ticket})
    computed = hasher.execute({"image": query_image})
    query = computed.outputs["hash"]
    inputs = {
        "query": ValuePacket(query, computed.payloads["hash"]),
        "catalog": catalog,
        "image": query_image,
    }
    search = registry.create(SEARCH)
    result = search.execute(inputs)
    assert result and result.passed, search.error
    assert [entry["id"] for entry in catalog["entries"]] == IDS
    assert result.outputs["image_id"] == "bracket.png"
    assert result.outputs["count"] == 3
    assert result.payloads["image_id"]["ticket"] == ticket
    assert result.drawings
    higher = field == "similarity"
    expected = [(entry["id"], measure(query, entry["hash"])) for entry in catalog["entries"]]
    expected.sort(key=lambda row: row[1], reverse=higher)
    for actual, (image_id, score) in zip(result.outputs["results"], expected, strict=True):
        assert actual["image_id"] == image_id
        assert actual[field] == pytest.approx(score, abs=1e-7)
    assert result.outputs["report"]["direction"] == ("higher" if higher else "lower")
    assert result.outputs["report"]["catalog_revision"] == catalog["revision"]
    if fixture == "block_mean_1":
        assert result.outputs["results"][0]["bit_fraction"] == expected[0][1] / 961

    search.parameters.update({"check_threshold": True, gate: result.outputs[field]})
    on_limit = search.execute(inputs)
    assert on_limit and on_limit.passed
    assert on_limit.outputs["image_id"] == "bracket.png"

    foreign = hasher.execute({"image": image("foreign.png")})
    rejected = search.execute({"query": foreign.outputs["hash"], "catalog": catalog})
    assert rejected and not rejected.passed, search.error
    assert rejected.outputs["results"] == []
    assert rejected.outputs["image_id"] == ""
    assert rejected.outputs[field] is NO_VALUE
    assert rejected.fail_reasons[0]["code"] == "image_hash_catalog.insufficient_matches"


@pytest.mark.local_examples
def test_catalog_ties_explicit_ids_and_mixed_settings(registry):
    first = open_catalog(registry, ASSETS / "block_mean_0-catalog.json")["entries"][0]["hash"]
    second = open_catalog(registry, ASSETS / "block_mean_1-catalog.json")["entries"][0]["hash"]
    build = registry.create(BUILD, parameters={"image_ids": ["fallback-a", "fallback-b"]})
    inputs = {"hashes": [first, first], "image_ids": ["z", "a"]}
    catalog = build.execute(inputs).outputs["catalog"]
    search = registry.create(SEARCH, parameters={"top_k": 1})
    result = search.execute({"query": first, "catalog": catalog})
    assert result.outputs["image_id"] == "z"
    assert result.outputs["count"] == 1
    assert result.outputs["report"]["accepted_before_top_k"] == 2

    assert build.execute({**inputs, "image_ids": ["z", "z"]}) is None
    assert "distinct" in build.error
    assert build.execute({**inputs, "hashes": [first, second]}) is None
    assert "same method and settings" in build.error
    assert search.execute({"query": second, "catalog": catalog}) is None
    assert "methods or settings differ" in search.error

    conflicting = TicketClock("test").issue("camera", "fixed", "different.jpg")
    with_ticket = ValuePacket(first, {"ticket": conflicting})
    image_with_ticket = ValuePacket(
        image("bracket.png"),
        {"ticket": TicketClock("test").issue("camera", "fixed", "bracket.png")},
    )
    assert (
        search.execute({"query": with_ticket, "catalog": catalog, "image": image_with_ticket})
        is None
    )
    assert "different tickets" in search.error


@pytest.mark.local_examples
def test_radial_catalog_rejects_constant_reference_and_query(registry):
    catalog = open_catalog(registry, ASSETS / "radial_variance-catalog.json")
    compute = registry.create("cv.image_hash", parameters={"method": "radial_variance"})
    flat = compute.execute({"image": np.zeros((32, 32), np.uint8)}).outputs["hash"]
    build = registry.create(BUILD)
    assert build.execute({"hashes": flat}) is None
    assert "variation" in build.error

    search = registry.create(SEARCH)
    result = search.execute({"query": flat, "catalog": catalog})
    assert result and not result.passed
    assert result.outputs["count"] == 0
    assert result.fail_reasons[0]["code"] == "radial_hash_degenerate"


@pytest.mark.local_examples
def test_catalog_save_is_exclusive_and_load_checks_json_integrity(registry, tmp_path):
    path = tmp_path / "catalog.json"
    catalog = open_catalog(registry, ASSETS / "perceptual-catalog.json")
    save = registry.create(SAVE, parameters={"path": str(path)})
    assert save.execute({"catalog": catalog}).passed
    original = path.read_bytes()
    assert open_catalog(registry, path) == catalog
    assert save.execute({"catalog": catalog}) is None
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]

    load = registry.create(LOAD, parameters={"path": str(path)})
    for raw, error in (
        (original.replace(b"bracket.png", b"renamed.png"), "revision"),
        (b'{"model":1,"model":2}', "Duplicate"),
        (b'{"model":NaN}', "finite"),
    ):
        path.write_bytes(raw)
        assert load.execute({}) is None
        assert error in load.error


@pytest.mark.local_examples
def test_build_example_uses_filename_ids_and_saved_catalog_rebases(registry, tmp_path):
    graph = Graph.load(EXAMPLE / "build_perceptual.json", registry)
    try:
        graph.save(tmp_path / "builder.json")
        for _ in IDS:
            graph.run()
        save = graph.blocks["save"]
        assert save.last_result and save.last_result.passed, save.error
        built = (tmp_path / "built-image-hashes.json").read_bytes()
        shipped = (ASSETS / "perceptual-catalog.json").read_bytes()
        assert json.loads(built) == json.loads(shipped)
    finally:
        graph.close()

    original = Graph.load(EXAMPLE / "search_perceptual.json", registry)
    try:
        original.save(tmp_path / "reopened.json")
    finally:
        original.close()
    reopened = Graph.load(tmp_path / "reopened.json", registry)
    try:
        reopened.run()
        search = reopened.blocks["search"]
        assert search.last_result and search.last_result.passed, search.error
        assert search.last_result.outputs["image_id"] == "bracket.png"
    finally:
        reopened.close()
