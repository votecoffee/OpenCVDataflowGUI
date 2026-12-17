"""Build an offline scan-to-CAD replay from the bundled T-LESS subset."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Simple Plugins/3d_locate/dev/real_tless/source"
SCENE = SOURCE / "test_primesense/000001"
MODEL = "models_cad/obj_000029.ply"
PART_FRAME = "tless_object_29"
CAMERA_FRAME = "primesense_camera"
CAPTURES = (220, 230)
INSTANCE = 2
CASES = (
    ("project.json", 220, 0, "Check the measured visible surface of object 29 against its CAD."),
    ("second_view.json", 230, 0, "Repeat the same limits on an independent camera view."),
    ("pose_offset.json", 220, 12, "A 12 mm placement error keeps support but fails tolerance."),
    ("low_support.json", 220, 30, "A 30 mm pose error moves most scan points beyond search range."),
)
CREDIT = (
    "T-LESS by Tomáš Hodaň, Pavel Haluza, Štěpán Obdržálek, Jiří Matas, Manolis Lourakis "
    "and Xenophon Zabulis, WACV 2017, CC BY 4.0. Scene 1, object 29. Recorded depth, RGB, "
    "camera model and visible mask. The supplied pose is inverted to put the scan in CAD "
    "coordinates. The offset variants change only that pose. See SOURCES.md."
)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_paths(frame):
    stem = f"{frame:06d}"
    return {
        "rgb": f"rgb/{stem}.png",
        "depth": f"depth/{stem}.png",
        "mask": f"mask_visib/{stem}_{INSTANCE:06d}.png",
    }


def _build_graph(filename, frame, offset_mm, purpose, captures):
    registry = builtin_registry()
    graph = Graph()
    graph.bind_project_dir(HERE)
    data = captures[str(frame)]
    sources = _source_paths(frame)

    def add(kind, block_id, title, xy, *, inputs=(), outputs=(), **parameters):
        block = registry.create(kind, block_id=block_id, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        return graph.add(block)

    try:
        graph.example_note = ExampleNote(f"T-LESS frame {frame} scan in CAD coordinates", purpose)
        note = add("layout.comment", "scope", "T-LESS scan and supplied alignment", (0, -250))
        note.node_size = "large"
        note.description = CREDIT + f" Frame {frame}. " + purpose
        add(
            "input.file", "color", "Measured RGB photograph", (0, 0),
            outputs=("image", "ticket"), path=f"assets/{sources['rgb']}", path_base="project",
            color_format="bgr", filename_ticket=True,
        )
        add(
            "input.depth_file", "depth", "Measured depth · physical scale", (0, 180),
            inputs=("ticket",), outputs=("depth",),
            path=f"assets/{sources['depth']}", path_base="project",
            units="m", units_per_sample=data["depth_scale"] / 1000, display_max=1.3,
        )
        add(
            "input.file", "mask", "Publisher visible-instance mask", (355, 325),
            inputs=("ticket",), outputs=("image",),
            path=f"assets/{sources['mask']}", path_base="project", color_format="gray",
        )
        k = data["cam_K"]
        add(
            "3d.camera", "intrinsics", "Publisher camera intrinsics", (355, 520),
            outputs=("camera",), fx=k[0], fy=k[4], cx=k[2], cy=k[5],
            width=720, height=540, frame=CAMERA_FRAME, units="mm",
        )
        add(
            "3d.depth_cloud", "backproject", "Sample visible measured surface", (725, 225),
            inputs=("depth", "camera", "image", "mask"), outputs=("cloud",),
            output_units="mm", sample_step=4,
        )
        translation = np.asarray(data["cam_t_m2c_mm"]) + [0, 0, offset_mm]
        rvec = cv2.Rodrigues(np.asarray(data["cam_R_m2c"]).reshape(3, 3))[0].ravel()
        add(
            "3d.pose", "object_pose", "Object to camera pose", (0, 745),
            outputs=("transform",), rvec=rvec.tolist(), translation=translation.tolist(),
            source_frame=PART_FRAME, target_frame=CAMERA_FRAME, units="mm",
        )
        add(
            "3d.compose", "inverse", "Invert into camera-to-object", (355, 745),
            inputs=("first",), outputs=("transform",), operation="inverse",
        )
        add(
            "3d.cloud_transform", "align", "Scan in part coordinates", (1065, 225),
            inputs=("cloud", "transform"), outputs=("cloud",),
        )
        add(
            "input.mesh", "cad", "Original object 29 CAD triangles", (1065, 510),
            inputs=("ticket",), outputs=("mesh",),
            path="assets/obj_000029.ply", units="mm", frame=PART_FRAME,
        )
        add(
            "3d.scan_mesh_compare", "compare", "Measure distance to CAD", (1420, 225),
            inputs=("scan", "reference"), outputs=("defects", "unsupported", "report"),
            maximum_distance_m=0.018, distance_tolerance_m=0.006,
            minimum_support_fraction=0.8, minimum_in_tolerance_fraction=0.95,
        )
        add(
            "inspect.final_judgment", "judgment", "Record surface inspection judgment", (1770, 225),
            inputs=("value",), outputs=("judgment",),
        )
        for block_id in ("depth", "mask", "cad"):
            graph.blocks[block_id].ticket_settings["mode"] = "external"
            graph.connect("color", "ticket", block_id, "ticket")
        for wire in (
            ("color", "image", "backproject", "image"),
            ("depth", "depth", "backproject", "depth"),
            ("mask", "image", "backproject", "mask"),
            ("intrinsics", "camera", "backproject", "camera"),
            ("object_pose", "transform", "inverse", "first"),
            ("backproject", "cloud", "align", "cloud"),
            ("inverse", "transform", "align", "transform"),
            ("align", "cloud", "compare", "scan"),
            ("cad", "mesh", "compare", "reference"),
            ("compare", "report", "judgment", "value"),
        ):
            graph.connect(*wire)
        graph.save(HERE / filename)
    finally:
        graph.close()


def build():
    expected_hashes = json.loads((SOURCE / "provenance.json").read_bytes())["sha256"]
    metadata_hashes = {
        name: _hash(SCENE / name) for name in ("scene_camera.json", "scene_gt.json")
    }
    for name, digest in metadata_hashes.items():
        if expected_hashes[(SCENE / name).relative_to(SOURCE).as_posix()] != digest:
            raise ValueError(f"Bundled metadata hash changed: {name}")
    cameras = json.loads((SCENE / "scene_camera.json").read_bytes())
    instances = json.loads((SCENE / "scene_gt.json").read_bytes())
    captures, assets = {}, {}

    def copy(upstream, destination):
        relative = upstream.relative_to(SOURCE).as_posix()
        digest = _hash(upstream)
        if expected_hashes[relative] != digest:
            raise ValueError(f"Bundled source hash changed: {relative}")
        output = HERE / "assets" / destination
        output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(upstream, output)
        assets[f"assets/{destination}"] = {"source": relative, "sha256": digest}

    copy(SOURCE / MODEL, "obj_000029.ply")
    for frame in CAPTURES:
        key = str(frame)
        annotation = instances[key][INSTANCE]
        if annotation["obj_id"] != 29:
            raise ValueError(f"Object 29 instance changed for frame {frame}")
        captures[key] = {
            **{name: cameras[key][name] for name in ("cam_K", "depth_scale")},
            "cam_R_m2c": annotation["cam_R_m2c"],
            "cam_t_m2c_mm": annotation["cam_t_m2c"],
        }
        for path in _source_paths(frame).values():
            copy(SCENE / path, path)

    for filename, frame, offset_mm, purpose in CASES:
        _build_graph(filename, frame, offset_mm, purpose, captures)
    provenance = {
        "dataset": "T-LESS PrimeSense BOP19 scene 1",
        "license": "CC BY 4.0",
        "object_id": 29,
        "instance_index": INSTANCE,
        "upstream": SOURCE.relative_to(HERE.parents[1]).as_posix(),
        "camera_and_pose_source_sha256": metadata_hashes,
        "captures": captures,
        "cases": {
            filename: {"frame": frame, "added_camera_z_mm": offset}
            for filename, frame, offset, _ in CASES
        },
        "assets": assets,
    }
    (HERE / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    build()
