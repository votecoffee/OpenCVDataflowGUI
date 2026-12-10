"""Host-selected, pinned Simple Plugin packages; project files cannot select code."""

import hashlib
import sys
import threading
from pathlib import Path

# App-owned wheels built from maintained source, with their embedded licenses.
# Names/hashes are application code, never read from a project's directory or settings.
BUNDLES = {
    "opencv_defect_segmentation": (
        "opencv_defect_segmentation-0.1.0.dev14-py3-none-any.whl",
        "c5446a1ce958619858db7d0ae5ca828f340bd647a1e70a4fae0a3f7866b0e73a",
    ),
    "opencv_geometric_pattern_match": (
        "opencv_geometric_pattern_match-0.1.0.dev34-py3-none-any.whl",
        "9f5bd721da140245d754c14ce95282ffd8a1c2287cdc71cd0b50228b62f28153",
    ),
    "opencv_simple_3d_locate": (
        "opencv_simple_3d_locate-0.1.0.dev35-py3-none-any.whl",
        "cfd92a68c7e19eaf3f114e9e40d551a4c18a66fe963d9de683a43215e6d09799",
    ),
    "opencv_simple_3d_measure": (
        "opencv_simple_3d_measure-0.1.0.dev21-py3-none-any.whl",
        "3889979b187e4e96be89400ef0df911670f28fd5f0094339601e37b43e8c479f",
    ),
    "opencv_simple_bead_dispense": (
        "opencv_simple_bead_dispense-0.1.0.dev6-py3-none-any.whl",
        "facca2aa6e2d4d3d175be48caae8ef4912bab15fe690d4ad3ab5a2ccacf133ee",
    ),
    "opencv_simple_bin_picking": (
        "opencv_simple_bin_picking-0.1.0.dev27-py3-none-any.whl",
        "b1825551022369562c8ee049a2ed1e6a77a061bd6484739c4bcb99320f70ff68",
    ),
    "opencv_simple_deflectometry": (
        "opencv_simple_deflectometry-0.1.0.dev21-py3-none-any.whl",
        "ae59476470c10cf0778918f1d5332316b7475fa2e0ef49bc7c6ed57719f0193c",
    ),
    "opencv_simple_foundation_pose": (
        "opencv_simple_foundation_pose-0.1.0.dev6-py3-none-any.whl",
        "54725ea34b5e6323c6a45903f844604bcfd57bafa8a6039e16c20f5365c2c133",
    ),
    "opencv_simple_fringe_scan": (
        "opencv_simple_fringe_scan-0.1.0.dev23-py3-none-any.whl",
        "1bd4dca5c43de8ccff4fc4cca49a23211e62a025684c4f692d787b64c9f855a2",
    ),
    "opencv_simple_gdrnpp": (
        "opencv_simple_gdrnpp-0.1.0.dev6-py3-none-any.whl",
        "be3ba4682da011c2e8d7dc66d0d23526ae503450a6cc9c7a3dbeeee6b3009a1a",
    ),
    "opencv_simple_laser_profile": (
        "opencv_simple_laser_profile-0.1.0.dev27-py3-none-any.whl",
        "6c5cd4af2c92fc386a4d7a715e6c74cff9eace794b4cff4f5757137460c858bc",
    ),
    "opencv_simple_paint": (
        "opencv_simple_paint-0.1.0.dev5-py3-none-any.whl",
        "163eb881bb7d50163d603692e4746a8dd418896fae80d699b80562f07111009a",
    ),
    "opencv_simple_palletizer": (
        "opencv_simple_palletizer-0.1.0.dev7-py3-none-any.whl",
        "eb989e4d4792864d04af728f99d0e1cc38acafd66867e60ed7e471a3e6c701a3",
    ),
    "opencv_simple_path_width": (
        "opencv_simple_path_width-0.1.0.dev28-py3-none-any.whl",
        "abee3ef26993d00ff5b6b822f16bff105f57c91faa0659332fa7299043eae373",
    ),
    "opencv_simple_reference_inspect": (
        "opencv_simple_reference_inspect-0.1.0.dev22-py3-none-any.whl",
        "5f284ed51b7979540b01394bc838dcfae158848237662815cb893a49819db329",
    ),
    "opencv_simple_surface_enhance": (
        "opencv_simple_surface_enhance-0.1.0.dev22-py3-none-any.whl",
        "a72be914eec8bd69014fef58155c6b3e0a09a5e546df6ef70f22cf23d6b0de04",
    ),
    "opencv_simple_weld": (
        "opencv_simple_weld-0.1.0.dev6-py3-none-any.whl",
        "b635ec519f4484a893ed8de8d8e255d5811326611a85b006836eaf6344e0698d",
    ),
}
BUNDLE_DIRECTORY = Path(__file__).resolve().parent / "simple_plugin_wheels"
_LOCK = threading.RLock()


def prepare_bundle(package):
    """Make a checked app-owned wheel importable, without installing dependencies.

    Preserve packages loaded explicitly earlier in this Python session. Hot-swapping
    their modules would invalidate existing blocks, recipes and worker state.
    """
    with _LOCK:
        filename, expected = BUNDLES[package]
        path = BUNDLE_DIRECTORY / filename
        if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError(f"Bundled {package} is missing or oversized; reinstall DataflowGUI")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundled {package} checksum differs; reinstall DataflowGUI")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
