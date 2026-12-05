"""Measure warm block execution and compare all three ICP poses with known truth."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import open3d

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
BLOCKS = ("open3d_points", "open3d_planes", "opencv_planes")
ROTATION = cv2.Rodrigues(np.array([0.004, -0.003, 0.006]))[0]
TRANSLATION = np.array([0.001, -0.002, 0.004])


def benchmark(repeats):
    samples = {key: [] for key in BLOCKS}
    with closing(Graph.load(HERE / "compare_icp.json", builtin_registry())) as graph:
        graph.set_run_profile("lean")
        for run in range(repeats + 1):
            graph.run()
            for key in BLOCKS:
                block = graph.blocks[key]
                result = block.last_result
                if result is None or not result.passed:
                    detail = block.error or (result.message if result is not None else block.state)
                    raise RuntimeError(f"{block.name} failed: {detail}")
                if run:
                    samples[key].append(block.elapsed_ms)
        rows = {}
        for key in BLOCKS:
            outputs = graph.blocks[key].last_result.outputs
            pose = outputs["pose"]
            rotation = np.asarray(pose["source_to_target"])[:3, :3]
            translation_error = float(np.linalg.norm(np.asarray(pose["translation"]) - TRANSLATION))
            rotation_error = float(np.linalg.norm(rotation - ROTATION))
            if translation_error > 2e-5 or rotation_error > 1e-4:
                raise RuntimeError(f"{key} exceeded the known-pose tolerance")
            quality = outputs["report"]["quality"]
            rows[key] = {
                "translation_error_m": translation_error,
                "rotation_matrix_frobenius_error": rotation_error,
                "reciprocal_pairs": quality["inlier_count"],
                "independent_rmse_m": quality["inlier_rmse"],
                "median_block_ms": median(samples[key]),
            }
    return {
        "opencv": cv2.__version__,
        "open3d": open3d.__version__,
        "repeats": repeats,
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("Choose 1 to 100 measured runs")
    print(json.dumps(benchmark(args.repeats), indent=2, allow_nan=False))
