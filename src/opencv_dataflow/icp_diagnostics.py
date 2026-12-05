"""Evaluate local registration support independently of the native ICP residual."""

import numpy as np

from .cloud_comparison import nearest_cloud_rows


def _constraint_spectrum(points, normals):
    """Singular values of the normalized rigid-pose Jacobian."""
    if not len(points):
        return np.zeros(6)
    centered = points - points.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    if scale > 0:
        centered /= scale
    if normals is None:
        # With centered rows the rotation and translation blocks of J.T @ J
        # decouple. The rotational block is the summed inertia about the center.
        moment = centered.T @ centered / len(centered)
        rotation = np.clip(np.trace(moment) - np.linalg.eigvalsh(moment), 0, None)
        values = np.sqrt(np.sort(np.r_[rotation, 1.0, 1.0, 1.0])[::-1])
    else:
        # Project a small rotation (omega x p) and translation onto each normal.
        jacobian = np.column_stack((np.cross(centered, normals), normals))
        values = np.linalg.svd(jacobian, compute_uv=False)
    return np.pad(values, (0, 6 - len(values))) / values[0] if values[0] else np.zeros(6)


def reciprocal_cloud_rows(forward, reverse):
    unique_rows = np.flatnonzero(forward.index >= 0)
    source_rows = unique_rows[reverse.index[forward.index[unique_rows]] == unique_rows]
    return source_rows, forward.index[source_rows]


def evaluate_icp(source_xyz, target, radius, cancelled, *, point_to_plane=True):
    target_xyz = target.points.astype(np.float64)
    forward = nearest_cloud_rows(source_xyz, target_xyz, radius, 0, cancelled)
    if forward is None or cancelled():
        return None
    reverse = nearest_cloud_rows(target_xyz, source_xyz, radius, 0, cancelled)
    if reverse is None or cancelled():
        return None

    source_rows, target_rows = reciprocal_cloud_rows(forward, reverse)
    positions = source_xyz[source_rows]
    distances = forward.distance[source_rows]
    normals = plane_residuals = None
    if point_to_plane:
        normals = target.normals[target_rows].astype(np.float64)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        plane_residuals = np.einsum("ij,ij->i", positions - target_xyz[target_rows], normals)
    spectrum = _constraint_spectrum(positions, normals)
    source_overlap = int(np.count_nonzero(np.isfinite(forward.distance)))
    target_overlap = int(np.count_nonzero(np.isfinite(reverse.distance)))
    report = {
        "source_overlap_count": source_overlap,
        "target_overlap_count": target_overlap,
        "source_overlap_fraction": source_overlap / len(source_xyz),
        "target_overlap_fraction": target_overlap / len(target_xyz),
        "ambiguous_source_count": int(np.count_nonzero(forward.ambiguous)),
        "ambiguous_target_count": int(np.count_nonzero(reverse.ambiguous)),
        "inlier_count": len(source_rows),
        "inlier_rmse": float(np.sqrt(np.mean(distances**2))) if len(source_rows) else None,
        "point_to_plane_rmse": (
            float(np.sqrt(np.mean(plane_residuals**2)))
            if point_to_plane and len(source_rows)
            else None
        ),
        "constraint_rank": int(np.count_nonzero(spectrum >= 1e-6)),
        "constraint_ratio": float(spectrum[-1]),
        "constraint_spectrum": spectrum.tolist(),
    }
    return report, source_rows, target_rows, distances, plane_residuals, forward


def icp_quality_reasons(metrics, parameters, units):
    """Apply the same overlap, correspondence, and observability gates to either backend."""
    reasons = []
    for direction in ("source", "target"):
        overlap = metrics[f"{direction}_overlap_fraction"]
        if overlap < float(parameters[f"minimum_{direction}_overlap"]):
            reasons.append(
                {
                    "code": f"icp_{direction}_overlap",
                    "message": f"{direction.title()} overlap is {overlap:.1%}",
                }
            )
    if metrics["inlier_count"] < parameters["minimum_inliers"]:
        reasons.append(
            {
                "code": "icp_inliers",
                "message": f"Only {metrics['inlier_count']} reciprocal pairs",
            }
        )
    if metrics["constraint_ratio"] < float(parameters["minimum_constraint_ratio"]):
        reasons.append(
            {
                "code": "icp_degenerate",
                "message": "Inliers weakly constrain or leave pose axes free",
            }
        )
    rmse = metrics["inlier_rmse"]
    maximum_rmse = float(parameters["maximum_inlier_rmse"])
    if maximum_rmse and rmse is not None and rmse > maximum_rmse:
        reasons.append({"code": "icp_inlier_rmse", "message": f"Inlier RMSE is {rmse:.6g} {units}"})
    return reasons
