from __future__ import annotations

import sys
from pathlib import Path
from threading import Event

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .app_config import DEFAULT_CONFIG
from .app_services import DetectionService, DetectionSummary


FIELD_DEFINITIONS = [
    {
        "section": "Detection Sensitivity",
        "fields": [
            (
                "snow_detector.residual_k",
                "Snow Residual K",
                "Controls how sensitive the residual-noise check is for snow interference.",
                "all",
            ),
            (
                "snow_detector.laplacian_k",
                "Snow Laplacian K",
                "Controls edge-noise sensitivity for snow interference detection.",
                "all",
            ),
            (
                "snow_detector.median_blur_kernel",
                "Median Blur Kernel",
                "Noise reduction kernel size used before snow analysis. Use a positive odd number such as 3, 5, or 7.",
                "all",
            ),
            (
                "stripe_detector.manual_extra",
                "Stripe Extra Threshold",
                "Additional threshold used during stripe binarization. Higher values suppress weaker stripes.",
                "all",
            ),
            (
                "stripe_detector.area_threshold",
                "Stripe Area Threshold",
                "A connected region must exceed this area before it is counted as a stripe.",
                "all",
            ),
            (
                "stripe_detector.grid_rows",
                "Stripe Grid Rows",
                "Number of row blocks used when analyzing the frequency map.",
                "all",
            ),
            (
                "stripe_detector.grid_cols",
                "Stripe Grid Columns",
                "Number of column blocks used when analyzing the frequency map.",
                "all",
            ),
        ],
    },
    {
        "section": "Mode Parameters",
        "fields": [
            (
                "image_detection.iqr_factor",
                "Image IQR Factor",
                "Outlier threshold for batch image detection. Higher values reduce false positives.",
                "image",
            ),
            (
                "video_detection.iqr_factor",
                "Video IQR Factor",
                "Outlier threshold for local video detection. Higher values reduce false positives.",
                "video",
            ),
            (
                "stream_detection.iqr_factor",
                "Stream Update IQR",
                "Threshold used to decide whether a new frame should update the live baseline.",
                "stream",
            ),
            (
                "stream_detection.save_threshold",
                "Stream Alarm IQR",
                "Frames above this threshold are saved as abnormal alarms.",
                "stream",
            ),
            (
                "stream_detection.buffer_seconds",
                "Stream Buffer Seconds",
                "History window length used for dynamic threshold calculation.",
                "stream",
            ),
            (
                "stream_detection.fps",
                "Estimated Stream FPS",
                "Used to estimate the stream buffer size.",
                "stream",
            ),
            (
                "stream_detection.threshold_smooth",
                "Threshold Smoothing",
                "Value between 0 and 1. Larger values make the live threshold more stable.",
                "stream",
            ),
            (
                "stream_detection.min_threshold_factor",
                "Minimum Threshold Factor",
                "Lower bound multiplier applied to live alarm thresholds.",
                "stream",
            ),
        ],
    },
]


class DetectionWorker(QThread):
    log_message = Signal(str)
    finished_summary = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        input_source: str,
        output_dir: str | None,
        config_path: str | None,
        config_override: dict,
        show_preview: bool,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.input_source = input_source
        self.output_dir = output_dir
        self.config_path = config_path
        self.config_override = config_override
        self.show_preview = show_preview
        self.stop_event = Event()

    def run(self) -> None:
        try:
            service = DetectionService(self.config_path or None, config_override=self.config_override)
            progress = self.log_message.emit
            if self.mode == "image":
                summary = service.detect_images(
                    image_dir=self.input_source,
                    output_dir=self.output_dir or None,
                    progress=progress,
                )
            elif self.mode == "video":
                summary = service.detect_video(
                    video_path=self.input_source,
                    output_dir=self.output_dir or None,
                    progress=progress,
                )
            else:
                summary = service.detect_stream(
                    stream_source=self.input_source,
                    output_dir=self.output_dir or None,
                    progress=progress,
                    stop_event=self.stop_event,
                    show_preview=self.show_preview,
                )
            self.finished_summary.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))

    def request_stop(self) -> None:
        self.stop_event.set()


class NoiseDetectWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Noise Detection Tool")
        self.resize(1120, 860)

        self.worker: DetectionWorker | None = None
        self.parameter_controls: dict[str, tuple[QLineEdit, QWidget, str]] = {}
        self.action_widgets: list[QWidget] = []

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        root.addWidget(self._build_header())
        root.addLayout(self._build_top_panels())
        root.addWidget(self._build_parameter_panel(), 1)
        root.addWidget(self._build_log_panel(), 1)
        root.addLayout(self._build_action_bar())

        self._apply_styles()
        self._update_mode_ui()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #f3f6fb; }
            QGroupBox {
                background: white;
                border: 1px solid #d8e0ea;
                border-radius: 12px;
                margin-top: 10px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 4px;
            }
            QLineEdit, QComboBox, QPlainTextEdit {
                border: 1px solid #c7d2df;
                border-radius: 8px;
                padding: 8px;
                background: #fbfdff;
            }
            QPushButton {
                background: #0f766e;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 9px 14px;
            }
            QPushButton:disabled {
                background: #9fb6b3;
                color: #eef4f3;
            }
            QLabel[role="hint"] { color: #4b5563; }
            QLabel[role="desc"] { color: #667085; }
            """
        )

    def _build_header(self) -> QWidget:
        frame = QFrame()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Noise Detection Tool")
        title.setStyleSheet("font-size: 28px; font-weight: 700; color: #102a43;")
        subtitle = QLabel("Detect snow noise and stripe interference in images, videos, and live streams.")
        subtitle.setProperty("role", "hint")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        return frame

    def _build_top_panels(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(12)
        layout.addWidget(self._build_source_panel(), 1)
        layout.addWidget(self._build_runtime_panel(), 1)
        return layout

    def _build_source_panel(self) -> QWidget:
        group = QGroupBox("Input Settings")
        grid = QGridLayout(group)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        row = 0

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["image", "video", "stream"])
        self.mode_combo.currentTextChanged.connect(self._update_mode_ui)
        self.action_widgets.append(self.mode_combo)
        row = self._add_field(
            grid,
            row,
            "Detection Mode",
            "Choose batch images, a local video file, or a live stream source.",
            self.mode_combo,
        )

        self.input_edit = QLineEdit()
        self.action_widgets.append(self.input_edit)
        self.input_button = QPushButton("Browse")
        self.input_button.clicked.connect(self._browse_input)
        self.action_widgets.append(self.input_button)
        input_widget = self._row_widget(self.input_edit, self.input_button)
        row = self._add_field(
            grid,
            row,
            "Input Source",
            "Select a folder for image mode, a file for video mode, or enter a camera index or stream URL for stream mode.",
            input_widget,
        )

        self.output_edit = QLineEdit(str(Path.cwd() / "app_results"))
        self.action_widgets.append(self.output_edit)
        self.output_button = QPushButton("Browse")
        self.output_button.clicked.connect(self._browse_output)
        self.action_widgets.append(self.output_button)
        output_widget = self._row_widget(self.output_edit, self.output_button)
        row = self._add_field(
            grid,
            row,
            "Output Directory",
            "Abnormal images, CSV reports, and trend plots will be saved here.",
            output_widget,
        )

        self.config_edit = QLineEdit(str(Path(__file__).with_name("config.yaml")))
        self.action_widgets.append(self.config_edit)
        self.config_button = QPushButton("Browse")
        self.config_button.clicked.connect(self._browse_config)
        self.action_widgets.append(self.config_button)
        config_widget = self._row_widget(self.config_edit, self.config_button)
        self._add_field(
            grid,
            row,
            "Config File",
            "Optional YAML configuration. Values set in the UI override matching entries for the current run.",
            config_widget,
        )

        return group

    def _build_runtime_panel(self) -> QWidget:
        group = QGroupBox("Runtime Settings")
        layout = QVBoxLayout(group)

        self.preview_check = QCheckBox("Show OpenCV preview window in stream mode")
        self.action_widgets.append(self.preview_check)
        layout.addWidget(self.preview_check)

        preview_desc = QLabel("When enabled, stream mode opens a live preview window. Press q inside that window to exit preview.")
        preview_desc.setWordWrap(True)
        preview_desc.setProperty("role", "desc")
        layout.addWidget(preview_desc)

        self.mode_hint = QLabel()
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setProperty("role", "hint")
        layout.addWidget(self.mode_hint)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status_label = QLabel("Ready")
        self.status_label.setProperty("role", "hint")
        layout.addWidget(self.status_label)
        layout.addStretch(1)
        return group

    def _build_parameter_panel(self) -> QWidget:
        group = QGroupBox("Parameter Settings")
        outer = QVBoxLayout(group)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        content = QHBoxLayout(inner)
        content.setSpacing(12)

        for definition in FIELD_DEFINITIONS:
            box = QGroupBox(definition["section"])
            box_layout = QVBoxLayout(box)
            for key, label, desc, mode in definition["fields"]:
                field = QWidget()
                field_layout = QVBoxLayout(field)
                field_layout.setContentsMargins(0, 0, 0, 8)
                name = QLabel(label)
                name.setStyleSheet("font-weight: 600; color: #1f2937;")
                description = QLabel(desc)
                description.setWordWrap(True)
                description.setProperty("role", "desc")
                entry = QLineEdit(str(self._default_value(key)))
                self.parameter_controls[key] = (entry, field, mode)
                self.action_widgets.append(entry)
                field_layout.addWidget(name)
                field_layout.addWidget(description)
                field_layout.addWidget(entry)
                box_layout.addWidget(field)
            box_layout.addStretch(1)
            content.addWidget(box, 1)

        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return group

    def _build_log_panel(self) -> QWidget:
        group = QGroupBox("Run Log")
        layout = QVBoxLayout(group)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.log_edit)
        return group

    def _build_action_bar(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        self.start_button = QPushButton("Start Detection")
        self.start_button.clicked.connect(self._start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._stop)
        self.stop_button.setEnabled(False)
        self.open_output_button = QPushButton("Open Output Folder")
        self.open_output_button.clicked.connect(self._open_output)
        self.reset_button = QPushButton("Reset Parameters")
        self.reset_button.clicked.connect(self._reset_parameters)

        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.open_output_button)
        layout.addWidget(self.reset_button)
        layout.addStretch(1)
        return layout

    def _add_field(self, layout: QGridLayout, row: int, title: str, desc: str, widget: QWidget) -> int:
        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: 600; color: #1f2937;")
        desc_label = QLabel(desc)
        desc_label.setWordWrap(True)
        desc_label.setProperty("role", "desc")
        layout.addWidget(title_label, row, 0, Qt.AlignTop)
        layout.addWidget(desc_label, row, 1)
        layout.addWidget(widget, row + 1, 0, 1, 2)
        return row + 2

    def _row_widget(self, input_widget: QWidget, button: QWidget) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(input_widget, 1)
        layout.addWidget(button)
        return container

    def _default_value(self, key: str):
        if key == "stripe_detector.grid_rows":
            return DEFAULT_CONFIG["stripe_detector"]["grid_size"][0]
        if key == "stripe_detector.grid_cols":
            return DEFAULT_CONFIG["stripe_detector"]["grid_size"][1]
        section, name = key.split(".", 1)
        return DEFAULT_CONFIG[section][name]

    def _update_mode_ui(self) -> None:
        mode = self.mode_combo.currentText()
        if mode == "image":
            self.mode_hint.setText("Image mode scans all supported images in a folder, estimates thresholds from the full batch, and saves abnormal images plus trend plots.")
            self.input_button.setEnabled(True)
            self.input_edit.setPlaceholderText("Select an image folder")
        elif mode == "video":
            self.mode_hint.setText("Video mode uses two passes: the first calculates thresholds, and the second annotates and saves abnormal frames.")
            self.input_button.setEnabled(True)
            self.input_edit.setPlaceholderText("Select a video file")
        else:
            self.mode_hint.setText("Stream mode builds a rolling baseline from recent frames and raises warnings or alarms when new frames exceed dynamic thresholds.")
            self.input_button.setEnabled(False)
            self.input_edit.setPlaceholderText("Enter 0 for the default camera or provide a stream URL")

        for _key, (_entry, widget, field_mode) in self.parameter_controls.items():
            widget.setVisible(field_mode in {"all", mode})

    def _browse_input(self) -> None:
        mode = self.mode_combo.currentText()
        if mode == "image":
            selected = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        else:
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select Video File",
                "",
                "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*.*)",
            )
        if selected:
            self.input_edit.setText(selected)

    def _browse_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if selected:
            self.output_edit.setText(selected)

    def _browse_config(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Config File",
            "",
            "YAML Files (*.yaml *.yml);;All Files (*.*)",
        )
        if selected:
            self.config_edit.setText(selected)

    def _start(self) -> None:
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Task Running", "A detection task is already in progress.")
            return

        mode = self.mode_combo.currentText()
        input_source = self.input_edit.text().strip()
        if mode in {"image", "video"} and not input_source:
            QMessageBox.critical(self, "Missing Input", "Please choose an input path.")
            return
        if mode == "stream" and not input_source:
            input_source = "0"
            self.input_edit.setText(input_source)

        try:
            config_override = self._build_config_override()
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Parameter", str(exc))
            return

        self._set_running_state(True)
        self._append_log(f"Starting {self._mode_label(mode)} detection")
        self._append_log(f"Run-time overrides: {config_override}")

        self.worker = DetectionWorker(
            mode=mode,
            input_source=input_source,
            output_dir=self.output_edit.text().strip() or None,
            config_path=self.config_edit.text().strip() or None,
            config_override=config_override,
            show_preview=self.preview_check.isChecked(),
        )
        self.worker.log_message.connect(self._append_log)
        self.worker.finished_summary.connect(self._on_success)
        self.worker.failed.connect(self._on_failure)
        self.worker.start()

    def _stop(self) -> None:
        if self.worker and self.worker.isRunning():
            if self.worker.mode != "stream":
                self._append_log("Only stream mode supports early stopping. Image and local video jobs continue until completion.")
                return
            self.worker.request_stop()
            self.status_label.setText("Stopping")
            self._append_log("Stop request sent. Waiting for the current frame to finish processing.")
        else:
            self._append_log("No task is currently running.")

    def _open_output(self) -> None:
        output_dir = Path(self.output_edit.text().strip())
        if not output_dir.exists():
            QMessageBox.information(self, "Output Folder", "The output folder does not exist yet.")
            return
        try:
            import os

            os.startfile(output_dir)  # type: ignore[attr-defined]
        except Exception as exc:
            QMessageBox.critical(self, "Open Failed", str(exc))

    def _reset_parameters(self) -> None:
        for key, (entry, _widget, _mode) in self.parameter_controls.items():
            entry.setText(str(self._default_value(key)))
        self._append_log("Parameters have been reset to defaults.")

    def _build_config_override(self) -> dict:
        def as_float(key: str, min_value: float | None = None, max_value: float | None = None) -> float:
            raw = self.parameter_controls[key][0].text().strip()
            try:
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f"{key} must be a number") from exc
            if min_value is not None and value < min_value:
                raise ValueError(f"{key} must be at least {min_value}")
            if max_value is not None and value > max_value:
                raise ValueError(f"{key} must be at most {max_value}")
            return value

        def as_int(key: str, odd: bool = False) -> int:
            raw = self.parameter_controls[key][0].text().strip()
            try:
                value = int(raw)
            except ValueError as exc:
                raise ValueError(f"{key} must be an integer") from exc
            if value <= 0:
                raise ValueError(f"{key} must be greater than 0")
            if odd and value % 2 == 0:
                raise ValueError(f"{key} must be an odd integer")
            return value

        return {
            "snow_detector": {
                "residual_k": as_float("snow_detector.residual_k", 0.0),
                "laplacian_k": as_float("snow_detector.laplacian_k", 0.0),
                "median_blur_kernel": as_int("snow_detector.median_blur_kernel", odd=True),
            },
            "stripe_detector": {
                "manual_extra": as_int("stripe_detector.manual_extra"),
                "area_threshold": as_int("stripe_detector.area_threshold"),
                "grid_size": [
                    as_int("stripe_detector.grid_rows"),
                    as_int("stripe_detector.grid_cols"),
                ],
            },
            "image_detection": {
                "iqr_factor": as_float("image_detection.iqr_factor", 0.1),
            },
            "video_detection": {
                "iqr_factor": as_float("video_detection.iqr_factor", 0.1),
            },
            "stream_detection": {
                "iqr_factor": as_float("stream_detection.iqr_factor", 0.1),
                "save_threshold": as_float("stream_detection.save_threshold", 0.1),
                "buffer_seconds": as_int("stream_detection.buffer_seconds"),
                "fps": as_int("stream_detection.fps"),
                "threshold_smooth": as_float("stream_detection.threshold_smooth", 0.0, 1.0),
                "min_threshold_factor": as_float("stream_detection.min_threshold_factor", 0.1),
            },
        }

    def _append_log(self, message: str) -> None:
        self.log_edit.appendPlainText(message)
        cursor = self.log_edit.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.log_edit.setTextCursor(cursor)

    def _set_running_state(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.open_output_button.setEnabled(not running)
        self.reset_button.setEnabled(not running)
        self.mode_combo.setEnabled(not running)
        self.input_edit.setEnabled(not running)
        self.output_edit.setEnabled(not running)
        self.config_edit.setEnabled(not running)
        self.config_button.setEnabled(not running)
        self.output_button.setEnabled(not running)
        self.input_button.setEnabled(not running and self.mode_combo.currentText() != "stream")
        self.preview_check.setEnabled(not running)
        for entry, _widget, _mode in self.parameter_controls.values():
            entry.setEnabled(not running)
        self.stop_button.setEnabled(running and self.mode_combo.currentText() == "stream")
        if running:
            self.progress.setRange(0, 0)
            self.status_label.setText("Running")
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status_label.setText("Ready")

    def _on_success(self, summary: DetectionSummary) -> None:
        self._append_log(self._format_summary(summary))
        self._set_running_state(False)

    def _on_failure(self, message: str) -> None:
        self._append_log(f"Error: {message}")
        self._set_running_state(False)
        QMessageBox.critical(self, "Detection Failed", message)

    def _format_summary(self, summary: DetectionSummary) -> str:
        return (
            f"{self._mode_label(summary.mode)} detection completed | "
            f"Input: {summary.input_source} | "
            f"Total: {summary.total_items} | "
            f"Abnormal: {summary.abnormal_items} | "
            f"Output: {summary.output_dir}"
        )

    def _mode_label(self, mode: str) -> str:
        return {
            "image": "Image",
            "video": "Video",
            "stream": "Stream",
        }.get(mode, mode)


def launch_app() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    window = NoiseDetectWindow()
    window.show()
    app.exec()
