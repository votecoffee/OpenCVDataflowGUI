"""Review which held-out decisions changed after training again."""

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .holdout_comparison import Outcome, compare_holdouts
from .model import PROFILES

_HEADERS = ("Outcome", "Assigned class", "Current image", "Baseline prediction", "New prediction")


class _ChangesTable(QAbstractTableModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.rows = ()

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(_HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return _HEADERS[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, column = self.rows[index.row()], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return (row.outcome.label, row.after.label, row.after.filename,
                    row.before.prediction, row.after.prediction)[column]
        if role == Qt.ItemDataRole.ToolTipRole and column in (3, 4):
            sample = row.before if column == 3 else row.after
            return (
                f"{sample.filename} · Score {sample.score:.1f}% · "
                f"Confusion {sample.confusion:.1f}%"
            )
        return None


class HoldoutComparisonPage(QWidget):
    def __init__(self, focus_assignment):
        super().__init__()
        self._focus_assignment = focus_assignment
        self.baseline = self.current = self.comparison = None
        layout = QVBoxLayout(self)
        actions = QHBoxLayout()
        self.pin_button = QPushButton("Pin current as baseline")
        self.pin_button.clicked.connect(self._pin)
        actions.addWidget(self.pin_button)
        self.clear_button = QPushButton("Clear baseline")
        self.clear_button.clicked.connect(self._clear)
        actions.addWidget(self.clear_button)
        actions.addStretch()
        self.focus_button = QPushButton("Show image in filmstrip")
        self.focus_button.clicked.connect(self._focus)
        actions.addWidget(self.focus_button)
        layout.addLayout(actions)
        self.summary = QLabel(wordWrap=True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.table = QTableView()
        self.model = _ChangesTable(self.table)
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((110, 145, 175, 142)):
            self.table.setColumnWidth(column, width)
        self.table.selectionModel().selectionChanged.connect(self._refresh_focus)
        self.table.doubleClicked.connect(self._focus)
        layout.addWidget(self.table)
        self._refresh()

    def set_current(self, snapshot):
        self.current = snapshot
        self._refresh()

    def _pin(self):
        self.baseline = self.current
        self._refresh()

    def _clear(self):
        self.baseline = None
        self._refresh()

    def _refresh(self):
        baseline, current = self.baseline, self.current
        self.pin_button.setEnabled(current is not None and current is not baseline)
        self.clear_button.setEnabled(baseline is not None)
        self.comparison = None
        if baseline is None:
            message = "Train, then pin the current held-out results for this session."
        elif current is None or current is baseline:
            message = (
                f"Baseline pinned · {PROFILES[baseline.profile]} · "
                f"{len(baseline.samples)} held-out images. Train again to compare."
            )
        else:
            self.comparison = comparison = compare_holdouts(baseline, current)
            counts = comparison.counts
            message = (
                f"{PROFILES[baseline.profile]} → {PROFILES[current.profile]}\n"
                f"{len(comparison.rows)} shared held-out images · "
                f"{comparison.baseline_only} baseline only · {comparison.current_only} current only"
            )
            if comparison.rows:
                message += "\n" + " · ".join(f"{counts[result]} {result.label.lower()}"
                                               for result in Outcome)
        self.summary.setText(message)
        self.model.set_rows(() if self.comparison is None else self.comparison.rows)
        self._refresh_focus()

    def _refresh_focus(self, *_args):
        self.focus_button.setEnabled(self.table.currentIndex().isValid())

    def _focus(self, *_args):
        index = self.table.currentIndex()
        if index.isValid():
            self._focus_assignment(*self.model.rows[index.row()].after.assignment)
