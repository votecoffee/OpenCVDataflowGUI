"""Rebuild WLI-Set centerline reviews from the bundled guides and original assets."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
INSPECTION = HERE.parent / "inspection"
WLI = HERE.parent / "dev/studies/wli"
EXAMPLES = (
    ("project.json", "project.json", "Pass. Fitted lines cover about 81% of the reference."),
    ("wli_1000.json", "real_wli1.json", "Fail. About 77% of the published reference is covered."),
    ("wli_2212.json", "real_wli2.json", "Fail. Reference coverage drops to about 74%."),
    ("wli_3211.json", "real_wli3.json", "Pass. About 79% of the reference is covered."),
)
CREDIT = (
    "WLI-Set v3, zeng song, Figshare (CC BY 4.0). DOI 10.6084/m9.figshare.25040747.v3. "
    "The measure uses supplied fragment guides and the publisher's centerline mask. "
    "The two-pixel agreement and coverage checks use camera pixels. "
    "See SOURCES.md for the selected archive members and limits."
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _add(graph, registry, kind, block_id, title, xy, inputs=(), outputs=(), **settings):
    block = registry.create(kind, block_id=block_id, parameters=settings)
    block.name, block.position = title, list(xy)
    block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
    return graph.add(block)


def _configure(graph, registry, source_name, mask_name, purpose):
    graph.example_note = ExampleNote(f"WLI-Set guide fit on {source_name}", purpose)
    source = graph.blocks["source"]
    source.name, source.position = "WLI-Set wheelset photograph", [0, 0]
    source.parameters["path"] = f"assets/{source_name}"
    source.parameters["filename_ticket"] = True
    source.exposed_outputs = ["image", "ticket"]
    stripes = graph.blocks["stripes"]
    stripes.name, stripes.position = "Fit the supplied stripe guides", [370, 0]
    stripes.exposed_outputs = ["lines_2d", "report", "overlay"]
    note = _add(
        graph, registry, "layout.comment", "credits", "Wheelset centerline review", (0, -300),
    )
    note.description = f"{CREDIT} {purpose}"
    note.node_size = "large"
    reference = _add(
        graph, registry, "input.file", "reference", "Publisher centerline mask", (370, 265),
        inputs=("ticket",), outputs=("image",), path=f"assets/{mask_name}",
        path_base="project", color_format="gray", pixel_depth="uint8",
    )
    reference.ticket_settings["mode"] = "external"
    _add(
        graph, registry, "collection.rasterize_polylines", "raster", "Rasterize fitted stripes",
        (740, 0), inputs=("lines",), outputs=("mask",),
    )
    _add(
        graph, registry, "inspect.compare_edge_maps", "compare", "Judge two-pixel agreement",
        (1110, 90), inputs=("image", "reference"),
        outputs=("precision", "recall", "map", "measurements"),
        tolerance_pixels=2, minimum_precision=0.95, minimum_recall=0.78, alignment="pixel_grid",
    )
    _add(
        graph, registry, "inspect.final_judgment", "judgment", "Record agreement judgment",
        (1480, 0), inputs=("value",), outputs=("judgment",),
    )
    _add(
        graph, registry, "output.filmstrip_image", "filmstrip", "Show centerline comparison",
        (1480, 250), inputs=("image",),
    )
    for wire in (
        ("source", "ticket", "reference", "ticket"),
        ("stripes", "lines_2d", "raster", "lines"),
        ("raster", "mask", "compare", "image"),
        ("reference", "image", "compare", "reference"),
        ("compare", "map", "filmstrip", "image"),
        ("compare", "measurements", "judgment", "value"),
    ):
        graph.connect(*wire)


def build():
    source_hashes = json.loads((WLI / "provenance.json").read_bytes())["sha256"]
    images_by_hash = {value: name for name, value in source_hashes.items()
                      if name.startswith("origin/")}
    registry = builtin_registry()
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    provenance = {}
    for project, source_project, purpose in EXAMPLES:
        graph = Graph.load(INSPECTION / source_project, registry)
        try:
            original = graph.blocks["source"].parameters["path"]
            original_hash = _sha(INSPECTION / original)
            source_member = images_by_hash[original_hash]
            mask_member = f"centerline/{Path(source_member).stem}.png"
            source_name = Path(source_member).name
            mask_name = Path(mask_member).name
            for member in (source_member, mask_member):
                path = WLI / member
                if _sha(path) != source_hashes[member]:
                    raise ValueError(f"Bundled dataset member changed: {member}")
                copyfile(path, assets / Path(member).name)
            graph.bind_project_dir(HERE)
            _configure(graph, registry, source_name, mask_name, purpose)
            graph.save(HERE / project)
            provenance[project] = {
                "extension_of": f"../inspection/{source_project}",
                "image": {"file": source_name, "member": source_member, "sha256": original_hash},
                "reference": {
                    "file": mask_name, "member": mask_member, "sha256": source_hashes[mask_member],
                },
            }
        finally:
            graph.close()
    (HERE / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    build()
