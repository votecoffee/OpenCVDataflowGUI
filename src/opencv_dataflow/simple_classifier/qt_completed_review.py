"""Independent, read-only Results review of a completed classification."""

import uuid
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from opencv_dataflow.canvas import pixmap
from opencv_dataflow.filmstrip_viewer import FilmstripImageView
from opencv_dataflow.images import ImageArray

from .capture_comparison import CaptureComparison
from .completed_review import consumed_ticket
from .graphics import draw_score_limits

_TITLE = "Completed classification review"


def _ticket_text(ticket):
    return str(ticket["value"]) if ticket is not None else "—"


class CompletedClassificationReviewDialog(QDialog):
    def __init__(self, parent, context, capture):
        super().__init__(parent)
        self.resize(1240, 900)
        self.setWindowTitle(_TITLE)
        self.snapshot = None
        self.comparison = CaptureComparison()
        self._capture = capture
        self._closed = False
        layout = QVBoxLayout(self)
        actions = QHBoxLayout()
        self.capture_button = QPushButton("Capture latest completed run")
        self.capture_button.clicked.connect(self.capture_latest)
        actions.addWidget(self.capture_button)
        for label, method in (("Fit", "fit_image"), ("100%", "actual_size")):
            button = QPushButton(label)
            button.clicked.connect(
                lambda checked=False, name=method: [
                    getattr(view, name)() for view in (*self.views, self.limit_view)
                ]
            )
            actions.addWidget(button)
        self.export_button = QPushButton("Export frozen review…")
        self.export_button.clicked.connect(self.choose_export)
        actions.addWidget(self.export_button)
        close = QPushButton("Close review")
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        layout.addLayout(actions)
        self.identity, self.status, self.summary = (QLabel() for _ in range(3))
        for label in (self.identity, self.status, self.summary):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
        self.table = self._review_table(
            [
                "Rank", "Class", "Score (%)", "Gap from winner (pp)", "Change vs reference (pp)",
                "Votes / distance", "Score weight",
            ]
        )
        self.table.setMaximumHeight(200)
        layout.addWidget(self.table)
        self.tabs = QTabWidget()
        self.source_view, self.assessment_view = FilmstripImageView(self), FilmstripImageView(self)
        self.evidence_view = FilmstripImageView(self)
        self.views = (self.source_view, self.assessment_view, self.evidence_view)
        self.tabs.addTab(self.source_view, "Exact consumed input")
        self.tabs.addTab(self.assessment_view, "Ranked assessment display")
        self.evidence_page = QWidget()
        evidence_layout = QVBoxLayout(self.evidence_page)
        self.evidence_status = QLabel("Capture a completed classification to see score evidence.")
        self.evidence_status.setWordWrap(True)
        evidence_layout.addWidget(self.evidence_status)
        evidence_layout.addWidget(self.evidence_view, 1)
        self.tabs.addTab(self._captures_page(), "Captures")
        self.tabs.addTab(self.evidence_page, "Score evidence")
        self.tabs.addTab(self._score_limits_page(), "Score limits")
        self.tabs.currentChanged.connect(self._show_limits)
        self.tabs.currentChanged.connect(self._show_evidence)
        layout.addWidget(self.tabs, 1)
        legend = QLabel(
            "Class scores total 100% and are uncalibrated. Confusion = 100 × runner-up / winner; "
            "Lower confusion means more separation. "
            "The Score limits tab previews proposed settings. "
            "Scores describe the whole image, not individual pixels. Scroll to zoom; drag to pan. "
            "Full candidate labels are in the table/export; "
            "the raster chart is limited to 20 candidates."
        )
        legend.setWordWrap(True)
        layout.addWidget(legend)
        self.export_status = QLabel()
        self.export_status.setWordWrap(True)
        layout.addWidget(self.export_status)
        self.finished.connect(lambda *_: setattr(self, "_closed", True))
        unsubscribe = context.subscribe_outputs(self.publication_changed)
        self.finished.connect(unsubscribe)
        self.destroyed.connect(unsubscribe)
        self.capture_latest()

    @staticmethod
    def _review_table(columns):
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        return table

    @staticmethod
    def _fill_row(table, index, values):
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            table.setItem(index, column, item)

    def _captures_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.capture_summary = QLabel("Capture a completed run to start comparing.")
        self.capture_summary.setWordWrap(True)
        layout.addWidget(self.capture_summary)
        self.capture_table = self._review_table(
            [
                "Completion",
                "Ticket",
                "Input SHA-256",
                "Winner",
                "Score (%)",
                "Gap (pp)",
                "Confusion (%)",
                "Comparison",
            ]
        )
        self.capture_table.currentCellChanged.connect(self._select_capture)
        self.capture_table.cellDoubleClicked.connect(
            lambda *_: self.tabs.setCurrentWidget(self.source_view)
        )
        layout.addWidget(self.capture_table)
        actions = QHBoxLayout()
        for label, action in (
            ("Set selected as reference", self._set_reference),
            ("Inspect selected input", lambda: self.tabs.setCurrentWidget(self.source_view)),
            ("Export comparison…", self._choose_comparison_export),
        ):
            button = QPushButton(label)
            button.clicked.connect(action)
            actions.addWidget(button)
        layout.addLayout(actions)
        page.setEnabled(False)
        self.capture_page = page
        return page

    def _score_limits_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.minimum_score, self.maximum_confusion = QDoubleSpinBox(), QDoubleSpinBox()
        for label, control, value in (
            ("Minimum winner score", self.minimum_score, 0),
            ("Maximum confusion", self.maximum_confusion, 100),
        ):
            title = QLabel(label)
            title.setBuddy(control)
            controls.addWidget(title)
            control.setRange(0, 100)
            control.setDecimals(4)
            control.setSuffix("%")
            control.setValue(value)
            control.setKeyboardTracking(False)
            control.valueChanged.connect(self._refresh_limits)
            controls.addWidget(control)
        controls.addStretch()
        export = QPushButton("Export limits preview…")
        export.clicked.connect(self._choose_limits_export)
        controls.addWidget(export)
        layout.addLayout(controls)
        self.limit_summary = QLabel("Capture a completed run to preview limits.")
        self.limit_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.limit_summary.setWordWrap(True)
        layout.addWidget(self.limit_summary)
        self.limit_table = self._review_table(
            ["Completion", "Ticket", "Winner", "Score (%)", "Confusion (%)", "Outcome", "Reason"]
        )
        self.limit_table.setMaximumHeight(210)
        self.limit_table.currentCellChanged.connect(self._select_limit_capture)
        self.limit_table.cellDoubleClicked.connect(
            lambda *_: self.tabs.setCurrentWidget(self.source_view)
        )
        layout.addWidget(self.limit_table)
        self.limit_view = FilmstripImageView(self)
        layout.addWidget(self.limit_view, 1)
        page.setEnabled(False)
        self.limit_page = page
        self.limit_preview = None
        return page

    def _preview_values(self):
        return self.minimum_score.value(), self.maximum_confusion.value()

    def _refresh_limits(self, *_):
        if not len(self.comparison):
            return
        self.limit_page.setEnabled(True)
        self.limit_preview = self.comparison.score_limits(*self._preview_values())
        rows = self.limit_preview["captures"]
        outcomes = {True: "Meets limits", False: "Review", None: "Unavailable"}
        with QSignalBlocker(self.limit_table):
            self.limit_table.setRowCount(len(rows))
            for index, row in enumerate(rows):
                self._fill_row(self.limit_table, index, (
                    row["execution_count"], _ticket_text(row["ticket"]), row["winner"],
                    f"{row['score']:.8g}",
                    f"{row['confusion']:.8g}", outcomes[row["meets_limits"]],
                    ", ".join(row["reasons"]) or "—",
                ))
            self.limit_table.resizeColumnsToContents()
            self.limit_table.selectRow(self.capture_table.currentRow())
        counts = " · ".join(
            f"{sum(row['meets_limits'] is key for row in rows)} {label.lower()}"
            for key, label in outcomes.items()
        )
        reference = rows[self.comparison.reference]["execution_count"]
        self.limit_summary.setText(
            f"Reference completion {reference} · {counts}. "
            "Double-click a row to inspect its exact input."
        )
        self._show_limits()

    def _show_limits(self, *_):
        if self.tabs.currentWidget() is self.limit_page and self.limit_preview is not None:
            chart = draw_score_limits(self.limit_preview)
            self.limit_view.set_image(pixmap(ImageArray(chart, "bgr")))

    def _select_limit_capture(self, row, *_):
        if row >= 0:
            self.capture_table.selectRow(row)

    def _choose_limits_export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export score limits preview", "classification-score-limits.json", "JSON (*.json)"
        )
        if path:
            try:
                target = self.comparison.export_score_limits(path, *self._preview_values())
                self.export_status.setText(f"Exported limits preview: {target}")
            except (ValueError, OSError) as error:
                self.export_status.setText(str(error))

    def publication_changed(self, revision):
        if self.snapshot is not None and not self._closed:
            self.status.setText(
                "Editor publication changed. This frozen review stays unchanged; "
                "capture latest explicitly."
            )

    def capture_latest(self):
        if self._closed:
            return
        try:
            snapshot = self._capture()
        except (ValueError, RuntimeError, KeyError) as error:
            self.status.setText(
                str(error)
                + (" Previous frozen frame remains displayed." if self.snapshot is not None else "")
            )
            self.export_button.setEnabled(self.snapshot is not None)
            return
        selected = self.comparison.add(snapshot)
        self._refresh_captures(selected)
        self.status.setText(
            "Review uses frozen completed inputs, scores and executed recipe evidence. "
            "Capture another run to compare."
        )

    def _refresh_captures(self, selected):
        self.capture_page.setEnabled(True)
        with QSignalBlocker(self.capture_table):
            self.capture_table.setRowCount(len(self.comparison))
            for index in range(len(self.comparison)):
                report = self.comparison.report(index)
                prediction = report["prediction"]
                self._fill_row(
                    self.capture_table,
                    index,
                    (
                        report["provenance"]["execution_count"],
                        _ticket_text(consumed_ticket(report)),
                        report["source_image"]["sha256"][:16],
                        prediction["label"],
                        f"{prediction['score']:.4f}",
                        f"{report['winning_gap_percentage_points']:.4f}",
                        f"{prediction['confusion']:.4f}",
                        self.comparison.comparison(index)["status"],
                    ),
                )
            self.capture_table.resizeColumnsToContents()
            self.capture_table.selectRow(selected)
        reference = self.comparison.report(self.comparison.reference)["provenance"]
        removed = self.comparison.evicted
        self.capture_summary.setText(
            f"{len(self.comparison)} retained · reference completion {reference['execution_count']}"
            + (f" · {removed} older captures removed to limit memory" if removed else "")
        )
        self._refresh_limits()
        self._select_capture(selected)

    def _set_reference(self):
        row = self.capture_table.currentRow()
        if row >= 0:
            self.comparison.reference = row
            self._refresh_captures(row)

    def _select_capture(self, row, *_):
        if row < 0:
            return
        with QSignalBlocker(self.limit_table):
            self.limit_table.selectRow(row)
        snapshot = self.comparison.capture(row)
        changed = snapshot is not self.snapshot
        self.snapshot = snapshot
        report = self.comparison.report(row)
        prediction = report["prediction"]
        p = report["provenance"]
        comparison = self.comparison.comparison(row)
        ticket = consumed_ticket(report)
        ticket_label = f"Ticket {_ticket_text(ticket)}" if ticket is not None else ""
        self.setWindowTitle(f"{_TITLE} · {ticket_label}" if ticket_label else _TITLE)
        ticket_detail = f"{ticket_label} · " if ticket_label else ""
        self.identity.setText(
            f"{p['block_id']} · completion {p['execution_count']} · "
            f"{ticket_detail}input {report['source_image']['sha256'][:16]} · "
            f"{snapshot.source_pixels.shape[1]}×{snapshot.source_pixels.shape[0]} "
            f"{snapshot.source_format} · profile {report['profile'] or 'unavailable'}"
        )
        summary = (
            f"Winner: {prediction['label']} · {prediction['score']:.4f}% · "
            f"confusion {prediction['confusion']:.4f}% · "
            f"runner-up: {report['runner_up']['label']} · "
            f"gap {report['winning_gap_percentage_points']:.4f} pp · {comparison['status']}"
        )
        limits = report["score_limits"]
        if limits is not None:
            judgment = (
                "Met executed score limits"
                if limits["meets_limits"]
                else "Review: " + " / ".join(limits["reasons"])
            )
            summary += f" · {judgment}"
        self.summary.setText(summary)
        changes = comparison["candidate_changes_pp"]
        evidence = report["score_evidence"]
        values = {} if evidence is None else evidence["values"]
        weights = {} if evidence is None else evidence["weights"]
        measure = "Votes / distance" if evidence is None else (
            "Raw votes" if evidence["measure"] == "tree_votes" else "Nearest distance"
        )
        self.table.horizontalHeaderItem(5).setText(measure)
        self.table.setColumnHidden(6, evidence is None or evidence["measure"] == "tree_votes")
        self.table.setRowCount(len(prediction["probabilities"]))
        for i, candidate in enumerate(prediction["probabilities"]):
            label, score = candidate["label"], candidate["score"]
            self._fill_row(
                self.table,
                i,
                (
                    i + 1,
                    label,
                    f"{score:.8g}",
                    f"{prediction['score'] - score:.8g}",
                    f"{changes[label]:+.8g}" if label in changes else "—",
                    f"{values[label]:.8g}" if label in values else "—",
                    f"{weights[label]:.8g}" if label in weights else "—",
                ),
            )
        self.table.resizeColumnsToContents()
        if changed:
            self.table.selectRow(0)
            self.source_view.set_image(
                pixmap(ImageArray(snapshot.source_pixels, snapshot.source_format))
            )
            self.assessment_view.set_image(pixmap(ImageArray(snapshot.assessment(), "bgr")))
            self._show_evidence()
        self.export_button.setEnabled(True)

    def _show_evidence(self, *_):
        if self.tabs.currentWidget() is not self.evidence_page or self.snapshot is None:
            return
        chart = self.snapshot.evidence_chart()
        if chart is None:
            self.evidence_view.hide()
            self.evidence_status.setText("Vote or distance evidence is unavailable for this run.")
        else:
            self.evidence_view.set_image(pixmap(ImageArray(chart, "bgr")))
            self.evidence_view.show()
            self.evidence_status.setText(
                "Values come from this run's scoring calculation. "
                "Distance uses the executed recipe's feature scale."
            )

    def _choose_comparison_export(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export captured classifications",
            "classification-comparison.json",
            "JSON (*.json)",
        )
        if path:
            try:
                target = self.comparison.export(path)
                self.export_status.setText(f"Exported capture comparison: {target}")
            except (ValueError, OSError) as error:
                self.export_status.setText(str(error))

    def export_to(self, directory):
        if self.snapshot is None:
            raise ValueError("Capture a completed classification before exporting")
        selected = self.table.currentRow()
        target = self.snapshot.export(directory, None if selected < 0 else selected)
        self.export_status.setText(f"Exported frozen review: {target}")
        return target

    def choose_export(self):
        parent = QFileDialog.getExistingDirectory(
            self, "Choose parent folder for a new frozen review"
        )
        if parent:
            try:
                self.export_to(Path(parent) / f"classification-review-{uuid.uuid4().hex[:12]}")
            except (ValueError, OSError) as error:
                self.export_status.setText(str(error))
