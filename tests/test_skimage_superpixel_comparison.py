"""Native parity, output selection, and hierarchy checks for two superpixel methods."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

segmentation = pytest.importorskip("skimage.segmentation")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/superpixel_comparison/superpixel_comparison.json"
)


def block(method, **parameters):
    return builtin_registry().create(f"skimage.{method}", parameters=parameters)


def rgb_fixture():
    y, x = np.indices((24, 38))
    left = x < 18
    return np.stack(
        (
            np.where(left, 1000 + 92 * y, 42000 + 115 * x),
            y * 1530,
            np.where(left, 35000 + 92 * x, 2500 + 20 * y),
        ),
        axis=-1,
    ).astype(np.uint16)


@pytest.mark.parametrize("space", ["auto", "luminance"])
def test_felzenszwalb_matches_native_for_bgra_and_luminance(space):
    from skimage.color import rgb2gray

    rgb = rgb_fixture()
    bgra = ImageArray(np.dstack((rgb[..., ::-1], np.full(rgb.shape[:2], 20, np.uint16))), "bgra")
    tool = block(
        "felzenszwalb", scale=53, sigma=0.55, min_size=11, color_space=space, boundary_mode="inner"
    )
    result = tool.execute({"image": bgra})
    assert result is not None, tool.error
    work = rgb2gray(rgb) if space == "luminance" else rgb
    native_labels = segmentation.felzenszwalb(
        work,
        scale=53,
        sigma=0.55,
        min_size=11,
        channel_axis=-1 if work.ndim == 3 else None,
    )
    native_edges = segmentation.find_boundaries(native_labels + 1, mode="inner")
    np.testing.assert_array_equal(result.outputs["labels"], native_labels + 1)
    np.testing.assert_array_equal(result.outputs["boundaries"], native_edges.astype(np.uint8) * 255)
    np.testing.assert_array_equal(result.outputs["image"], bgra)
    assert result.outputs["image"].color_format == "bgra"


@pytest.mark.parametrize("color", [False, True])
def test_quickshift_matches_native_and_preserves_pre_cut_tree(color):
    rgb = rgb_fixture()
    samples = rgb if color else rgb[..., 0].astype(np.float32) / 65535
    source = ImageArray(samples, "rgb") if color else samples
    p = dict(ratio=0.72, kernel_size=2.5, max_dist=4.2, sigma=0.35)
    tool = block("quickshift", return_tree=True, seed=99, **p)
    result = tool.execute({"image": source})
    assert result is not None, tool.error
    expected_labels, expected_parents, expected_distances = map(
        np.asarray,
        segmentation.quickshift(
            samples, return_tree=True, rng=99, convert2lab=color, channel_axis=-1, **p
        ),
    )
    out = result.outputs
    np.testing.assert_array_equal(out["labels"], expected_labels + 1)
    np.testing.assert_array_equal(out["parents"], expected_parents)
    assert out["parents"].dtype == np.int32
    indices = np.arange(expected_parents.size)
    parents = expected_parents.ravel()
    roots = parents == indices
    assert roots.any()
    np.testing.assert_array_equal(out["link_distances"].ravel()[roots], 0)
    np.testing.assert_allclose(
        out["link_distances"].ravel()[~roots], expected_distances.ravel()[~roots]
    )

    # Removing long links and following each remaining path recreates the output labels.
    forest = np.where(out["link_distances"].ravel() > p["max_dist"], indices, parents)
    for _ in range(int(np.ceil(np.log2(forest.size)))):
        forest = forest[forest]
    _, labels = np.unique(forest, return_inverse=True)
    np.testing.assert_array_equal(labels.reshape(samples.shape[:2]) + 1, out["labels"])
    rerun = tool.execute({"image": source})
    assert rerun is not None, tool.error
    np.testing.assert_array_equal(rerun.outputs["parents"], out["parents"])


@pytest.mark.parametrize("method", ["felzenszwalb", "quickshift"])
def test_clipping_keeps_native_full_frame_labels_and_hierarchy(method):
    rgb = ImageArray(rgb_fixture(), "rgb")
    params = {"return_tree": True, "kernel_size": 2} if method == "quickshift" else {}
    tool = block(method, **params)
    full = tool.execute({"image": rgb})
    assert full is not None, tool.error
    mask = np.zeros(rgb.shape[:2], bool)
    mask[3:18, 12:33] = True
    clipped = tool.execute({"image": rgb, "mask": mask.astype(np.uint8)})
    assert clipped is not None, tool.error
    for name in ("labels", "boundaries", "preview"):
        np.testing.assert_array_equal(clipped.outputs[name][mask], full.outputs[name][mask])
        assert not np.any(clipped.outputs[name][~mask])
    assert clipped.outputs["count"] == np.unique(full.outputs["labels"][mask]).size
    if method == "quickshift":
        np.testing.assert_array_equal(clipped.outputs["parents"], full.outputs["parents"])
        np.testing.assert_array_equal(
            clipped.outputs["link_distances"], full.outputs["link_distances"]
        )


def test_quickshift_bounds_and_optional_tree():
    small = np.zeros((13, 14), np.float32)
    normal = block("quickshift", kernel_size=1, color_space="luminance")
    result = normal.execute({"image": small})
    assert result is not None, normal.error
    assert result.outputs["parents"] is result.outputs["link_distances"] is NO_VALUE
    work = block("quickshift", kernel_size=32)
    assert work.execute({"image": np.zeros((128, 144), np.uint8)}) is None
    assert "work limit" in work.error
    tree = block("quickshift", kernel_size=1, return_tree=True)
    assert tree.execute({"image": np.zeros((1000, 1001), np.uint8)}) is None
    assert "hierarchy output" in tree.error
    lab = block("quickshift", color_space="lab")
    assert lab.execute({"image": np.ones((6, 7, 3), np.float32) * 10}) is None
    assert "float RGB in [0, 1]" in lab.error


def test_full_frame_selection_keeps_ticket_and_spatial_contracts():
    clock = TicketClock()
    image = np.zeros((12, 14), dtype=np.uint8)
    spatial = frame([14, 12], "camera")
    primary = ValuePacket(image, {"spatial": spatial, "ticket": clock.issue("camera")})
    mask = np.zeros_like(image)
    mask[2:8, 3:10] = 1
    other = ValuePacket(mask, {"spatial": spatial, "ticket": clock.issue("mask")})
    normal = block("felzenszwalb")
    assert normal.execute({"image": primary, "mask": other}) is None
    assert "different ticket" in normal.error
    aligned = block("felzenszwalb", mask_alignment="pixel_grid")
    result = aligned.execute({"image": primary, "mask": other})
    assert result is not None, aligned.error
    assert result.payloads["labels"]["spatial"] == spatial
    assert result.payloads["labels"]["ticket"] == primary.payload["ticket"]


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_comparison_project_runs_and_exposes_label_maps(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        mask = graph.blocks["roi"].last_result.outputs["mask"] != 0
        counts = []
        for name in ("felz", "quick", "slic"):
            result = graph.blocks[name].last_result
            labels = result.outputs["labels"]
            np.testing.assert_array_equal(labels > 0, mask)
            assert labels[45, 34] != labels[45, 20]
            assert labels[57, 108] != labels[60, 119]
            assert bool(result.drawings) == (profile == "debug")
            counts.append(result.outputs["count"])
        assert 5 < counts[0] < counts[1] < counts[2]
        assert graph.blocks["quick"].last_result.outputs["parents"].shape == mask.shape
    finally:
        graph.close()
