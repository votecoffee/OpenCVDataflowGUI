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
        "opencv_geometric_pattern_match-0.1.0.dev48-py3-none-any.whl",
        "1a09c03e373678f4f55a05effddd2b88a712c6452a15fe1ff1c08d5e2f69c0d8",
    ),
    "opencv_simple_3d_locate": (
        "opencv_simple_3d_locate-0.1.0.dev35-py3-none-any.whl",
        "cfd92a68c7e19eaf3f114e9e40d551a4c18a66fe963d9de683a43215e6d09799",
    ),
    "opencv_simple_3d_measure": (
        "opencv_simple_3d_measure-0.1.0.dev25-py3-none-any.whl",
        "846f7c35d03f0b18d337ef5bea992ec59a6e1aaf5555570998602a9408ca1a97",
    ),
    "opencv_simple_bead_dispense": (
        "opencv_simple_bead_dispense-0.1.0.dev6-py3-none-any.whl",
        "facca2aa6e2d4d3d175be48caae8ef4912bab15fe690d4ad3ab5a2ccacf133ee",
    ),
    "opencv_simple_bin_picking": (
        "opencv_simple_bin_picking-0.1.0.dev60-py3-none-any.whl",
        "d64a8936b7fb54d887ecb4ec02636eb5e5d861d84b8334bc817945d70fee8eff",
    ),
    "opencv_simple_deflectometry": (
        "opencv_simple_deflectometry-0.1.0.dev23-py3-none-any.whl",
        "1aba8fe6eb4a7fb4a9ffdfae97dddf67e75ff4b944f8be2c2e1b93eb98356bc7",
    ),
    "opencv_simple_foundation_pose": (
        "opencv_simple_foundation_pose-0.1.0.dev6-py3-none-any.whl",
        "54725ea34b5e6323c6a45903f844604bcfd57bafa8a6039e16c20f5365c2c133",
    ),
    "opencv_simple_fringe_scan": (
        "opencv_simple_fringe_scan-0.1.0.dev25-py3-none-any.whl",
        "690ec9fe35badc29ce3107db09271d2818daa4e4301cc36158a106ad131d3dd1",
    ),
    "opencv_simple_gdrnpp": (
        "opencv_simple_gdrnpp-0.1.0.dev6-py3-none-any.whl",
        "be3ba4682da011c2e8d7dc66d0d23526ae503450a6cc9c7a3dbeeee6b3009a1a",
    ),
    "opencv_simple_laser_profile": (
        "opencv_simple_laser_profile-0.1.0.dev31-py3-none-any.whl",
        "3c5ea0d159f062c5b511ea9590979afafa2694555d54177190c50142697a6ea3",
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
        "opencv_simple_path_width-0.1.0.dev30-py3-none-any.whl",
        "a30205a5ac46e741d9e820bca93b9deb0d35a57bd649827a1ea45c3d3eb28834",
    ),
    "opencv_simple_reference_inspect": (
        "opencv_simple_reference_inspect-0.1.0.dev24-py3-none-any.whl",
        "cffed01d6617046bc0679b61eb3d52011997105ea6870bb8b83be3e6384920c1",
    ),
    "opencv_simple_surface_enhance": (
        "opencv_simple_surface_enhance-0.1.0.dev25-py3-none-any.whl",
        "23932f495e3e2fa0c666177f9de4ea21ec05b0bf9765278e9e8b78c572fdc8e8",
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
