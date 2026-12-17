"""Editor items for public ToolBlock bindings."""

from dataclasses import dataclass
from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem

from .port_types import NUMERIC_KINDS
from .toolblocks import parameter_input_kind
from .visual_style import PORT_COLORS, port_type
from .wire_routing import route_wire

_PANEL_TITLES = {
    "inputs": "Public inputs",
    "outputs": "Public outputs",
    "parameters": "Public settings",
}


@dataclass(frozen=True)
class BoundaryEntry:
    name: str
    label: str
    tooltip: str
    color: str
    node: QGraphicsItem | None
    socket: QGraphicsItem | None


def boundary_entries(owner, direction, nodes):
    """Describe a saved interface, including valid targets hidden on the canvas."""
    bindings = getattr(owner, f"{direction[:-1]}_bindings")
    output = direction == "outputs"
    for name, binding in bindings.items():
        node = nodes.get(binding.block)
        child = node.block if node is not None else None
        socket = None
        if direction == "parameters":
            member = binding.parameter
            valid = child is not None and member in child.defaults
            kind = parameter_input_kind(child, member) if valid else None
            color = PORT_COLORS["number" if kind in NUMERIC_KINDS else "data"]
            suffix = " · wired" if name in owner.parameter_inputs else ""
        else:
            member = binding.port
            ports = (child.output_ports if output else child.inputs) if child else ()
            port = next((p for p in ports if p.name == member), None)
            valid = port is not None
            color = PORT_COLORS[port_type(child, port, output)] if valid else PORT_COLORS["any"]
            socket = node.sockets.get((output, member)) if valid else None
            suffix = f" · {port.kind}" if valid else ""
        target = f"{child.name if child is not None else binding.block}.{member}"
        status = " · target missing" if not valid else ""
        yield BoundaryEntry(
            name,
            name + suffix + status,
            f"<qt>{escape(name + suffix)}<br>{escape(target + status)}"
            "<br>Double-click to edit public terminals.</qt>",
            color if valid else "#f18b87",
            node if valid else None,
            socket,
        )


class BoundaryPanel(QGraphicsItem):
    width = 224
    header = 38
    spacing = 26

    def __init__(self, owner, direction, nodes):
        super().__init__()
        self.owner, self.direction = owner, direction
        self.entries = tuple(boundary_entries(owner, direction, nodes))
        self.border_color = QColor("#8ca7bf")
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setZValue(1)

    @property
    def output(self):
        return self.direction == "outputs"

    def boundingRect(self):
        return QRectF(0, 0, self.width, self.header + self.spacing * max(1, len(self.entries)))

    def terminal(self, position):
        offset = position.y() - self.header
        row = int(offset // self.spacing)
        return self.entries[row] if 0 <= row < len(self.entries) else None

    def anchor(self, row):
        return QPointF(0 if self.output else self.width, self.header + (row + 0.5) * self.spacing)

    def tip_at(self, position):
        entry = self.terminal(position)
        return entry.tooltip if entry else "Double-click to edit public terminals."

    def paint(self, painter, option, widget=None):
        painter.save()
        bounds = self.boundingRect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(self.border_color, 1))
        painter.setBrush(QColor("#202e3d"))
        painter.drawRoundedRect(bounds, 8, 8)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#edf3fa"))
        painter.drawText(QPointF(14, 25), _PANEL_TITLES[self.direction])
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#b9c9d9"))
        if not self.entries:
            painter.drawText(QPointF(14, self.header + 16), "Double-click to add")
        for row, entry in enumerate(self.entries):
            anchor = self.anchor(row)
            center = anchor + QPointF(7 if self.output else -7, 0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(entry.color))
            painter.drawEllipse(center, 3.5, 3.5)
            painter.setPen(QColor("#edf3fa"))
            label = painter.fontMetrics().elidedText(
                entry.label, Qt.TextElideMode.ElideRight, self.width - 34
            )
            painter.drawText(QPointF(16, anchor.y() + 4), label)
        painter.restore()

    def mousePressEvent(self, event):
        scene = self.scene()
        entry = self.terminal(event.pos())
        if entry is not None and entry.node is not None:
            scene.clearSelection()
            entry.node.setSelected(True)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        event.accept()
        scene = self.scene()
        if not scene.locked:
            entry = self.terminal(event.pos())
            scene.edit_boundary.emit(self.owner, self.direction, entry.name if entry else "")


class BoundaryLink(QGraphicsPathItem):
    def __init__(self, panel, row, entry):
        super().__init__()
        self.panel, self.row, self.entry = panel, row, entry
        pen = QPen(QColor(entry.color), 2, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setZValue(-2)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setToolTip(entry.tooltip)

    def refresh(self):
        panel, node, socket = self.panel, self.entry.node, self.entry.socket
        panel_point = panel.mapToScene(panel.anchor(self.row))
        body = node.mapRectToScene(QRectF(0, 0, node.width, node.height))
        x = body.right() if panel.output else body.left()
        child_point = socket.scenePos() if socket else QPointF(x, body.center().y())
        start, end = (child_point, panel_point) if panel.output else (panel_point, child_point)
        source, target = (node, panel) if panel.output else (panel, node)

        self.setPath(route_wire(
            start, end, source.sceneBoundingRect(), target.sceneBoundingRect(),
            lambda bounds: self.scene().routing_obstacles(bounds, node, panel),
        ))
