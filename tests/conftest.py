"""One Qt application lifetime for all offscreen editor checks."""

import gc
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "local_examples: needs the optional local example collection"
    )


def pytest_collection_modifyitems(config, items):
    if (config.rootpath / "examples" / "README.md").is_file():
        return
    skip = pytest.mark.skip(reason="Optional local example collection is absent")
    for item in items:
        if item.get_closest_marker("local_examples"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application
    # Dispose test windows and queued QObject deletions before QApplication teardown.
    for widget in application.topLevelWidgets():
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()
    gc.collect()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()


@pytest.fixture
def load_example():
    from opencv_dataflow.core import Graph

    examples = Path(__file__).resolve().parents[1] / "examples"

    def load(window, folder):
        paths = [
            path
            for name in ("project.json", f"{folder}.json")
            for path in examples.glob(f"*/{folder}/{name}")
        ]
        assert len(paths) == 1, (folder, paths)
        window.replace_graph(Graph.load(paths[0], window.registry))

    return load


@pytest.fixture
def catalog_block(tmp_path):
    """Supply required identities/file selections without opening a file or device."""
    settings = {
        "input.tiff_page": {"path": str(tmp_path / "catalog-placeholder.tiff")},
        "input.network_video": {"url": "http://127.0.0.1:18764/stream"},
        "input.video_at_time": {"path": str(tmp_path / "catalog-placeholder.avi")},
        "input.opencv_calibration": {"path": str(tmp_path / "catalog-placeholder.yml")},
        "ml.fit_confidence_calibration": {
            "classes": ["pass", "fail"],
            "score_source": "0" * 64,
        },
        "ml.apply_confidence_calibration": {"classes": ["pass", "fail"]},
        "ml.evaluate_confidence_calibration": {
            "classes": ["pass", "fail"],
            "score_source": "0" * 64,
        },
        "sequence.capture_background_reference": {
            "camera_id": "catalog-camera",
            "calibration_id": "catalog-calibration",
        },
    }

    def create(registry, kind, **kwargs):
        return registry.create(kind, parameters=settings.get(kind, {}), **kwargs)

    return create
