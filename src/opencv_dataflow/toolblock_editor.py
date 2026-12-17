"""Public terminal editor shared by nested ToolBlock instances."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .toolblocks import Binding, ParameterBinding, parameter_input_kind, promotable_parameters


class InterfaceDialog(QDialog):
    def __init__(self, toolblock, parent_graph, parent=None, owner=None):
        super().__init__(parent)
        self.toolblock, self.parent_graph = toolblock, parent_graph
        self.owner = owner
        self.setWindowTitle(f"Public terminals and parameters · {toolblock.name}")
        self.resize(810, 440)
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Choose the internal ports available on the outer node. "
            "Promote processing settings to edit them from the parent inspector. "
            "Enable Wire input to set a scalar value for the current run."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Kind", "Public name", "Wire input", "Internal port or parameter"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 80)
        self.table.setColumnWidth(1, 210)
        self.table.setColumnWidth(2, 90)
        layout.addWidget(self.table)
        for direction, bindings in (
            ("inputs", toolblock.input_bindings),
            ("outputs", toolblock.output_bindings),
            ("parameters", toolblock.parameter_bindings),
        ):
            for name, binding in bindings.items():
                self.add_terminal(direction, name, binding)
        actions = QHBoxLayout()
        for label, direction in (
            ("Add input", "inputs"),
            ("Add output", "outputs"),
            ("Promote parameter", "parameters"),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, d=direction: self.add_terminal(d))
            actions.addWidget(button)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)
        actions.addWidget(remove)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.apply)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def add_terminal(self, direction, name="", binding=None):
        row = self.table.rowCount()
        self.table.insertRow(row)
        label = QTableWidgetItem(direction[:-1])
        label.setFlags(label.flags() & ~Qt.ItemFlag.ItemIsEditable)
        label.setData(Qt.ItemDataRole.UserRole, direction)
        self.table.setItem(row, 0, label)
        self.table.setItem(row, 1, QTableWidgetItem(name))
        choices = QComboBox()
        for block in self.toolblock.graph.blocks.values():
            if direction == "parameters":
                for key in promotable_parameters(block):
                    choices.addItem(
                        f"{block.name} [{block.id[:8]}] / {key}", ParameterBinding(block.id, key)
                    )
                continue
            ports = block.inputs if direction == "inputs" else block.execution_outputs
            for port in ports:
                connected = any(
                    c.target == block.id and c.input == port.name
                    for c in self.toolblock.graph.connections
                )
                endpoint = Binding(block.id, port.name)
                if direction == "outputs" or not connected or endpoint == binding:
                    choices.addItem(
                        f"{block.name} [{block.id[:8]}] / {port.name} ({port.kind})", endpoint
                    )
        # QVariant comparison does not reliably compare Python dataclass values.
        index = next((i for i in range(choices.count()) if choices.itemData(i) == binding), -1)
        if binding is not None and index == -1:
            choices.insertItem(0, "Choose a replacement for the missing target", None)
        choices.setCurrentIndex(max(0, index))
        self.table.setCellWidget(row, 3, choices)
        if direction == "parameters":
            wired = QCheckBox()
            wired.setAccessibleName("Wire input")
            wired.setToolTip("Expose an input for a promoted number, boolean, or text setting")
            wired.setChecked(name in self.toolblock.parameter_inputs)
            self.table.setCellWidget(row, 2, wired)

            def update_wire_option():
                target = choices.currentData()
                kind = (
                    parameter_input_kind(
                        self.toolblock.graph.blocks[target.block], target.parameter
                    )
                    if target is not None else None
                )
                wired.setEnabled(kind is not None)

            choices.currentIndexChanged.connect(update_wire_option)
            update_wire_option()

    def focus_terminal(self, direction, name):
        for row in range(self.table.rowCount()):
            if (
                self.table.item(row, 0).data(Qt.ItemDataRole.UserRole) == direction
                and self.table.item(row, 1).text() == name
            ):
                self.table.setCurrentCell(row, 1)
                self.table.setFocus()
                return

    def remove_selected(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        for row in sorted(rows, reverse=True):
            self.table.removeRow(row)

    def apply(self):
        bindings = {"inputs": {}, "outputs": {}, "parameters": {}}
        parameter_inputs = []
        try:
            for row in range(self.table.rowCount()):
                direction = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
                name = self.table.item(row, 1).text().strip()
                binding = self.table.cellWidget(row, 3).currentData()
                if not name or name in bindings[direction] or binding is None:
                    raise ValueError("Set a unique public name and an internal target for each row")
                bindings[direction][name] = binding
                wired = self.table.cellWidget(row, 2)
                if wired is not None and wired.isEnabled() and wired.isChecked():
                    parameter_inputs.append(name)
            self.toolblock.update_interface(
                bindings["inputs"],
                bindings["outputs"],
                self.parent_graph,
                self.owner,
                parameter_bindings=bindings["parameters"],
                parameter_inputs=parameter_inputs,
            )
            self.accept()
        except ValueError as exc:
            QMessageBox.warning(self, "Public terminals and parameters", str(exc))
