"""Linked orthogonal review of one completed medical-volume execution."""

import math
from functools import partial

import numpy as np
from PySide6.QtCore import QLineF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .canvas import pixmap
from .diagnostics import exception_message
from .simpleitk_coordinates import medical_coordinates_in_frame
from .simpleitk_image import require_medical
from .simpleitk_planes import (
    ORTHOGONAL_AXES,
    draw_review_landmarks,
    review_landmark_drawing,
    review_landmark_pixels,
    review_plane_geometry,
    sample_review_plane,
    validate_review_labels,
)


class _SliceView(QWidget):
    picked = Signal(object)
    stepped = Signal(int)

    def __init__(self, name):
        super().__init__()
        self.setObjectName(f"volume_{name}")
        self.setAccessibleName(f"{name.upper()} slice")
        self.setToolTip("Click to move the crosshair. Scroll to change this view's slice.")
        self.setMinimumSize(155, 160)
        self.image = self.plane = self.sample_key = self.crosshair = None
        self._wheel_delta = 0

    def image_rect(self):
        if self.image is None:
            return QRectF()
        width, height = self.plane["size_xy"]
        scale = min(self.width() / width, self.height() / height)
        w, h = width * scale, height * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        if self.image is not None:
            target = self.image_rect()
            painter.drawPixmap(target, self.image, QRectF(self.image.rect()))
            width, height = self.plane["size_xy"]
            x = target.left() + target.width() * (self.crosshair[0] + 0.5) / width
            y = target.top() + target.height() * (self.crosshair[1] + 0.5) / height
            painter.setClipRect(target)
            painter.setPen(QPen(QColor("#50e6ed"), 1))
            painter.drawLine(QLineF(x, target.top(), x, target.bottom()))
            painter.drawLine(QLineF(target.left(), y, target.right(), y))
        painter.end()

    def mousePressEvent(self, event):
        target = self.image_rect()
        point = event.position()
        if event.button() != Qt.MouseButton.LeftButton or not target.contains(point):
            super().mousePressEvent(event)
            return
        width, height = self.plane["size_xy"]
        u = width * (point.x() - target.left()) / target.width() - 0.5
        v = height * (point.y() - target.top()) / target.height() - 0.5
        physical = (
            np.array(self.plane["origin_xyz"])
            + u * np.array(self.plane["column_step_xyz"])
            + v * np.array(self.plane["row_step_xyz"])
        )
        self.picked.emit(physical.tolist())
        event.accept()

    def wheelEvent(self, event):
        self._wheel_delta += event.angleDelta().y()
        steps = math.trunc(self._wheel_delta / 120)
        if steps:
            self._wheel_delta -= steps * 120
            self.stepped.emit(steps)
        event.accept()


class MedicalVolumeReviewDialog(QDialog):
    """Navigate private volume and label snapshots without executing or editing the graph."""

    def __init__(self, parent, snapshot):
        super().__init__(parent)
        self.volume = require_medical(snapshot.inputs["image"].value)
        label_packet = snapshot.inputs.get("labels")
        self.labels = require_medical(label_packet.value) if label_packet is not None else None
        validate_review_labels(self.labels, self.volume)
        result = snapshot.outputs["plane"]
        plane = result.value
        self._display = dict(plane["display"])
        point_packet = snapshot.inputs.get("points")
        self._points = None
        if point_packet is not None and "landmarks" in plane:
            self._points = medical_coordinates_in_frame(
                point_packet.value, "points", "physical", plane["frame_id"], plane["grid"]
            )
            self._point_tolerance = plane["landmarks"]["tolerance"]
        self._oblique = plane if plane.get("orientation") == "oblique" else None
        self._size = np.array(self.volume.GetSize())
        self._spacing = np.array(self.volume.GetSpacing())
        self._direction = np.array(self.volume.GetDirection()).reshape(3, 3)
        self._initial_indices = self._nearest_index(plane["center_xyz"])
        ticket = result.payload.get("ticket")
        title = "Linked volume review"
        if ticket is not None:
            title += f" · Ticket {ticket['value']}"
        self.setWindowTitle(title)
        self.resize(1240 if self._oblique else 1060, 500)

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        root.addLayout(controls)
        self.indices = {}
        for axis, name in enumerate("XYZ"):
            controls.addWidget(QLabel(name))
            control = QSpinBox()
            control.setObjectName(f"voxel_{name.lower()}")
            control.setAccessibleName(f"{name} voxel index")
            control.setRange(0, int(self._size[axis]) - 1)
            control.setValue(self._initial_indices[axis])
            control.valueChanged.connect(self._schedule)
            controls.addWidget(control)
            self.indices[axis] = control
        self.reset_position_button = QPushButton("Reset position")
        self.reset_position_button.setToolTip("Return to the completed plane’s center voxel.")
        self.reset_position_button.clicked.connect(self._reset_position)
        controls.addWidget(self.reset_position_button)
        controls.addStretch(1)
        window = self._display["window"]
        self.auto = QCheckBox("Auto window")
        self.auto.setChecked(window is None)
        self.auto.toggled.connect(self._apply_window)
        controls.addWidget(self.auto)
        self.bounds = []
        for name, value in zip(("Lower", "Upper"), window or (0, 255), strict=True):
            controls.addWidget(QLabel(name))
            field = QLineEdit(str(value))
            field.setAccessibleName(f"{name} window intensity")
            field.setObjectName(f"window_{name.lower()}")
            field.setMaximumWidth(105)
            field.setEnabled(window is not None)
            field.editingFinished.connect(self._apply_window)
            controls.addWidget(field)
            self.bounds.append(field)
        self.overlay = QCheckBox(f"Show label {self._display['label']}")
        self.overlay.setChecked(self.labels is not None)
        self.overlay.setVisible(self.labels is not None)
        self.overlay.toggled.connect(self._schedule)
        controls.addWidget(self.overlay)

        row = QHBoxLayout()
        root.addLayout(row, 1)
        self.views = {}
        orientations = list(ORTHOGONAL_AXES)
        if self._oblique:
            orientations.append("oblique")
        for name in orientations:
            column = QVBoxLayout()
            caption = QLabel(name.upper())
            caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            column.addWidget(caption)
            view = _SliceView(name)
            axes = ORTHOGONAL_AXES.get(name)
            view.picked.connect(partial(self._pick, axes or (0, 1, 2)))
            if axes is None:
                view.stepped.connect(self._step_oblique)
            else:
                view.stepped.connect(partial(self._step, 3 - sum(axes)))
            column.addWidget(view, 1)
            row.addLayout(column, 1)
            self.views[name] = view
        self.location = QLabel()
        root.addWidget(self.location)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.hide()
        root.addWidget(self.warning)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(24)
        self._timer.timeout.connect(self._render)
        self._update_slices()

    @property
    def voxel_index(self):
        return tuple(control.value() for control in self.indices.values())

    def _nearest_index(self, physical):
        continuous = np.array(self.volume.TransformPhysicalPointToContinuousIndex(physical))
        return np.clip(np.floor(continuous + 0.5), 0, self._size - 1).astype(int).tolist()

    def _pick(self, axes, physical):
        index = self._nearest_index(physical)
        for axis in axes:
            self.indices[axis].setValue(index[axis])

    def _reset_position(self):
        for axis, index in enumerate(self._initial_indices):
            self.indices[axis].setValue(index)

    def _step(self, axis, steps):
        control = self.indices[axis]
        control.setValue(control.value() + steps)

    def _step_oblique(self, steps):
        u, v = self._oblique["column_step_xyz"], self._oblique["row_step_xyz"]
        # One wheel step advances one voxel along the most affected native axis.
        normal = np.cross(
            np.array(u) / self._oblique["pixel_spacing"],
            np.array(v) / self._oblique["pixel_spacing"],
        )
        index_rate = (self._direction.T @ normal) / self._spacing
        point = np.array(self.volume.TransformIndexToPhysicalPoint(self.voxel_index))
        self._pick((0, 1, 2), (point + normal * (steps / np.max(np.abs(index_rate)))).tolist())

    def _schedule(self, *_args):
        self._timer.start()

    def _apply_window(self, *_args):
        for field in self.bounds:
            field.setEnabled(not self.auto.isChecked())
        window = None
        if not self.auto.isChecked():
            try:
                low, high = (float(field.text()) for field in self.bounds)
                if not (math.isfinite(low) and math.isfinite(high) and low < high):
                    raise ValueError
            except ValueError:
                self.warning.setText("Enter finite intensity limits with Lower below Upper.")
                self.warning.show()
                return
            window = [low, high]
        self.warning.hide()
        self._display["window"] = window
        self._schedule()

    def _render(self):
        try:
            self._update_slices()
        except (RuntimeError, ValueError, OverflowError) as exc:
            self.location.setText(f"Slice review could not update. {exception_message(exc)}")

    def _update_slices(self):
        index = self.voxel_index
        point = np.array(self.volume.TransformIndexToPhysicalPoint(index))
        show_labels = self.overlay.isChecked()
        window = self._display["window"]
        for name, view in self.views.items():
            axes = ORTHOGONAL_AXES.get(name)
            normal = None if axes is None else 3 - sum(axes)
            slice_key = index if normal is None else index[normal]
            key = slice_key, show_labels, tuple(window) if window is not None else ()
            if view.sample_key != key:
                plane = (
                    self._oblique_plane(point)
                    if axes is None
                    else (self._axis_plane(axes, normal, index[normal]))
                )
                labels = self.labels if show_labels else None
                _, color, _ = sample_review_plane(
                    self.volume, labels, plane, self._display, work_units=2
                )
                if self._points is not None:
                    pixels = review_landmark_pixels(self._points, plane, self._point_tolerance)
                    draw_review_landmarks(color, review_landmark_drawing(pixels))
                view.plane = plane
                view.image = pixmap(color)
                view.sample_key = key
            offset = point - view.plane["origin_xyz"]
            step = view.plane["pixel_spacing"]
            u = np.array(view.plane["column_step_xyz"]) / step
            v = np.array(view.plane["row_step_xyz"]) / step
            view.crosshair = (float(offset @ u / step), float(offset @ v / step))
            view.update()
        self.location.setText("Physical XYZ  " + ", ".join(f"{x:.6g}" for x in point))

    def _axis_plane(self, axes, normal, index):
        in_plane = list(axes)
        center = (self._size - 1) / 2
        center[normal] = index
        center = np.array(self.volume.TransformContinuousIndexToPhysicalPoint(center.tolist()))
        extent = (self._size[in_plane] - 1) * self._spacing[in_plane]
        step = float(max(self._spacing[in_plane].min(), extent.max() / 511))
        size = np.minimum(512, np.ceil(extent / step).astype(int) + 1).tolist()
        u, v = self._direction[:, axes].T
        return review_plane_geometry(center, u, v, size, step)

    def _oblique_plane(self, center):
        original = self._oblique
        old_step = original["pixel_spacing"]
        u = np.array(original["column_step_xyz"]) / old_step
        v = np.array(original["row_step_xyz"]) / old_step
        extent = (np.array(original["size_xy"]) - 1) * old_step
        step = float(max(old_step, extent.max() / 511))
        size = np.minimum(512, np.ceil(extent / step).astype(int) + 1).tolist()
        return review_plane_geometry(center, u, v, size, step)
