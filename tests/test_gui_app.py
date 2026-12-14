from __future__ import annotations

import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QEvent, QObject, QPoint, Qt
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import QDialog, QGroupBox, QLabel, QLineEdit, QPlainTextEdit, QScrollArea, QTabWidget

import das.gui_app as gui
from das.config import Config


def _column_group_titles(container) -> list[list[str]]:
    layout = container.layout()
    columns: list[list[str]] = []
    for index in range(layout.count()):
        column = layout.itemAt(index).widget()
        if column is None:
            continue
        column_layout = column.layout()
        titles = []
        for column_index in range(column_layout.count()):
            group = column_layout.itemAt(column_index).widget()
            if isinstance(group, QGroupBox):
                titles.append(group.title())
        columns.append(titles)
    return columns


def _magicgui_label_text(widget) -> str:
    row = gui._magicgui_row(widget)
    labels = row.findChildren(QLabel) if row is not None else []
    return labels[0].text() if labels else ""


@pytest.mark.parametrize(
    ("mode", "title", "button_text", "widget_class"),
    [
        ("train", "DAS Train", "Start Training", gui.TrainCommandWidget),
        ("predict", "DAS Predict", "Start Prediction", gui.PredictCommandWidget),
    ],
)
def test_window_has_one_command_and_primary_button(qtbot, mode, title, button_text, widget_class):
    window = gui.DASConformerWindow(initial_tab=mode)
    qtbot.addWidget(window)
    window.show()

    stop_early_pos = window.stop_early_button.mapTo(window, QPoint(0, 0))
    cancel_pos = window.cancel_button.mapTo(window, QPoint(0, 0))
    run_pos = window.run_button.mapTo(window, QPoint(0, 0))
    save_pos = window.save_button.mapTo(window, QPoint(0, 0))

    assert window.log_output.font().family() == QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
    assert window.stop_early_button.text() == "Stop early"
    assert window.cancel_button.text() == "Cancel"
    assert window.windowTitle() == title
    assert window.run_button.text() == button_text
    assert isinstance(window.active_widget(), widget_class)
    assert window.centralWidget().layout().itemAt(0).widget() is window.active_widget()
    assert cancel_pos.x() > save_pos.x()
    assert stop_early_pos.x() > cancel_pos.x()
    assert run_pos.x() > stop_early_pos.x()


@pytest.mark.parametrize("mode", ["train", "predict"])
def test_command_window_paints_dark_form_and_log(qtbot, mode):
    window = gui.DASConformerWindow(initial_tab=mode)
    qtbot.addWidget(window)
    window.show()

    log = window.log_output.viewport().grab().toImage()
    assert log.pixelColor(log.width() // 2, log.height() // 2).lightness() < 80
    for form in window.active_widget().findChildren(QScrollArea):
        image = form.widget().grab().toImage()
        assert image.pixelColor(1, 1).lightness() < 80


def test_log_redraws_training_progress_in_place(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window._append_log("Training starts.\n")
    window._append_log("\rEpoch 1/2: [##------------------] 1/10 batches (10%)")
    window._append_log("\rEpoch 1/2: [####----------------] 2/10 batches (20%)")

    assert window.log_output.toPlainText() == "Training starts.\nEpoch 1/2: [####----------------] 2/10 batches (20%)"

    window._append_log("\rEpoch 1/2: [####################] 10/10 batches (100%)")
    window._append_log("\nEpoch 1 complete.\n")
    assert window.log_output.toPlainText() == (
        "Training starts.\nEpoch 1/2: [####################] 10/10 batches (100%)\nEpoch 1 complete.\n"
    )


def test_error_dialog_keeps_trace_scrollable(qtbot, monkeypatch: pytest.MonkeyPatch):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(gui.QDialog, "exec", lambda self: 0)

    trace = "Traceback (most recent call last):\nValueError: bad input"
    window._show_error("Failed", trace)

    dialog = window.findChild(QDialog, "error_dialog")
    assert dialog is not None
    assert dialog.findChild(QLabel, "error_message").text() == "ValueError: bad input"
    details = dialog.findChild(QPlainTextEdit, "error_trace")
    assert details.isReadOnly()
    assert details.toPlainText() == trace
    assert details.minimumHeight() == details.maximumHeight() == 280


def test_stop_buttons_enable_while_training_or_predicting(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)

    assert not window.stop_early_button.isEnabled()
    assert not window.cancel_button.isEnabled()

    window._running_command = "train"
    window._set_running(True)

    assert window.stop_early_button.isEnabled()
    assert window.cancel_button.isEnabled()

    window._set_running(False)

    assert not window.stop_early_button.isEnabled()
    assert not window.cancel_button.isEnabled()

    window._running_command = "predict"
    window._set_running(True)

    assert window.stop_early_button.isEnabled()
    assert window.cancel_button.isEnabled()


def test_stop_early_sets_stop_event_but_leaves_cancel_available(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window._running_command = "train"
    window._stop_event = threading.Event()
    window._set_running(True)

    window.stop_training_early()

    assert window._stop_event.is_set()
    assert not window.stop_early_button.isEnabled()
    assert window.cancel_button.isEnabled()
    assert "Stop requested. Waiting for the current training step to finish..." in window.log_output.toPlainText()

    window._running_command = "predict"
    window._stop_event = threading.Event()
    window._set_running(True)
    window.stop_training_early()

    assert window._stop_event.is_set()
    assert "Stop requested. Waiting for the current file to finish..." in window.log_output.toPlainText()


def test_cancel_training_terminates_training_process(qtbot):
    class FakeThread:
        def isRunning(self):
            return True

        def deleteLater(self):
            pass

    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    thread = FakeThread()
    window._running_command = "train"
    window._stop_event = threading.Event()
    window._cancel_event = threading.Event()
    window._thread = thread
    window._set_running(True)

    window.cancel_training()

    assert window._cancel_event.is_set()
    assert not window._stop_event.is_set()
    assert not window.stop_early_button.isEnabled()
    assert not window.cancel_button.isEnabled()
    assert "Cancel requested. Terminating training immediately..." in window.log_output.toPlainText()

    window._cleanup_worker()

    assert window.run_button.isEnabled()
    assert "Training cancelled." in window.log_output.toPlainText()


def test_cancel_prediction_requests_immediate_process_termination(qtbot):
    class FakeThread:
        def isRunning(self):
            return True

    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window._running_command = "predict"
    window._stop_event = threading.Event()
    window._cancel_event = threading.Event()
    window._thread = FakeThread()
    window._set_running(True)

    window.cancel_training()

    assert window._cancel_event.is_set()
    assert not window._stop_event.is_set()
    assert "Cancel requested. Terminating prediction immediately..." in window.log_output.toPlainText()


def test_worker_cancel_only_signals_worker_thread(qtbot):
    class FakeProcess:
        def __init__(self):
            self.killed = False

        def is_alive(self):
            return True

        def kill(self):
            self.killed = True

    stop_event = threading.Event()
    worker = gui.JobWorker("train", Config(mode="train"), stop_event=stop_event)
    process = FakeProcess()
    worker._train_process = process

    worker.cancel_training_process()

    assert not stop_event.is_set()
    assert worker.cancel_event.is_set()
    assert not process.killed


def test_worker_thread_kills_training_process_after_cancel(qtbot):
    class FakeProcess:
        def __init__(self):
            self.killed = False

        def is_alive(self):
            return True

        def kill(self):
            self.killed = True

    stop_event = threading.Event()
    worker = gui.JobWorker("train", Config(mode="train"), stop_event=stop_event)
    process = FakeProcess()
    worker._train_process = process

    worker._kill_training_process()

    assert stop_event.is_set()
    assert process.killed


def test_tee_writer_preserves_gui_unicode_with_legacy_console():
    import io

    buffer = io.BytesIO()
    console = io.TextIOWrapper(buffer, encoding="cp1252", newline="")
    messages = []
    writer = gui._TeeWriter(console, gui._SignalWriter(messages.append))
    text = "Epoch café ─ complete ✓\n"

    assert writer.write(text) == len(text)
    writer.flush()

    assert messages == [text]
    assert buffer.getvalue().decode("cp1252") == "Epoch café \\u2500 complete \\u2713\n"


def test_worker_keeps_finished_result_when_windows_pipe_closes(qapp, monkeypatch):
    from unittest.mock import Mock

    payload = {"ok": True, "command": "train", "result": "model.ckpt"}
    connection = Mock()
    connection.poll.side_effect = [True, BrokenPipeError(109, "The pipe has been ended")]
    connection.recv.return_value = ("finished", payload)
    process = Mock(exitcode=0)
    process.is_alive.return_value = False
    context = Mock()
    context.Pipe.return_value = (connection, Mock())
    context.Process.return_value = process
    monkeypatch.setattr(gui.multiprocessing, "get_context", lambda method: context)
    worker = gui.JobWorker("train", Config(mode="train"))

    assert worker._run_train_in_process() == payload
    connection.close.assert_called_once()
    assert worker._train_process is None


def test_gui_uses_cli_help_for_tooltips(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)

    assert window.train_widget.data_form.gui.batch_size.native.toolTip() == "Number of chunks per batch."
    assert window.train_widget.paths_form.data_dir_field.line_edit.toolTip().startswith(
        "Audio file or directory with audio files."
    )
    assert window.train_widget.paths_form.checkpoint_prefix_field.toolTip() == (
        "Optional prefix for checkpoint filenames written during training."
    )
    assert "WhisperSeg .ckpt" in window.train_widget.model_section.initial_model_field.line_edit.toolTip()
    assert window.train_widget.model_section.frontend_type.toolTip() == "Frontend type."
    assert window.train_widget.evaluation_form.gui.syllable_tolerance_ms.native.toolTip() == (
        "Maximum onset or offset error still counted as a syllable match."
    )
    assert window.preset_dropdown.toolTip() == (
        "Built-in configs loaded like YAML configs: fly-pulse, fly, zebra-finch, tweetynet"
    )


def test_train_data_source_offers_hf_presets_and_custom_id(qtbot, tmp_path: Path):
    widget = gui.TrainCommandWidget()
    qtbot.addWidget(widget)
    paths = widget.paths_form

    datasets = [paths.hf_dataset_combo.itemText(index) for index in range(paths.hf_dataset_combo.count())]
    assert paths.data_source_combo.currentText() == gui.LOCAL_DATA_SOURCE
    assert paths.data_dir_field.isVisibleTo(paths)
    assert paths.data_dir_field.label.isHidden()
    assert paths.hf_dataset_combo.isHidden()
    assert "Hugging Face dataset" not in [label.text() for label in paths.findChildren(QLabel)]
    assert paths.hf_dataset_combo.isEditable()
    assert "nccratliri/whisperseg-conda-env" not in datasets

    paths.data_source_combo.setCurrentText(gui.HF_DATA_SOURCE)
    paths.hf_dataset_combo.setCurrentText("someone/custom-dataset")

    assert paths.data_dir_field.isHidden()
    assert not paths.hf_dataset_combo.isHidden()
    assert widget.build_config().data_dir == "someone/custom-dataset"

    paths.data_dir = str(tmp_path)

    assert paths.data_source_combo.currentText() == gui.LOCAL_DATA_SOURCE
    assert widget.build_config().data_dir == str(tmp_path)


@pytest.mark.parametrize("current_audio_available", [False, True])
def test_predict_window_source_defaults(qtbot, current_audio_available):
    audio_provider = (lambda start, stop: (np.zeros(10), 1_000, start)) if current_audio_available else None
    predict_window = gui.DASConformerWindow(
        initial_tab="predict",
        current_audio_provider=audio_provider,
    )
    qtbot.addWidget(predict_window)

    assert predict_window.active_command_name() == "predict"
    assert predict_window.predict_widget.source_combo.currentText() == ("Current audio" if current_audio_available else "File or folder")
    assert predict_window.predict_widget.uses_current_audio() == current_audio_available


@pytest.mark.parametrize("current_audio_available", [False, True])
def test_predict_source_shows_matching_controls(qtbot, current_audio_available):
    widget = gui.PredictCommandWidget(current_audio_available=current_audio_available)
    qtbot.addWidget(widget)
    widget.show()
    source_group = next(group for group in widget.findChildren(QGroupBox) if group.title() == "Source")
    audio_path = widget.paths_form.data_dir_field

    assert source_group.isAncestorOf(audio_path)
    assert not widget.paths_form.isAncestorOf(audio_path)
    assert audio_path.isVisible() == (not current_audio_available)
    assert widget.current_audio_widget.isVisible() == current_audio_available

    widget.source_combo.setCurrentText("File or folder")
    widget.paths_form.data_dir = "/tmp/clip.wav"
    assert audio_path.isVisible()
    assert audio_path.isEnabled()
    assert not widget.current_audio_widget.isVisible()
    assert widget.build_config().data_dir == "/tmp/clip.wav"

    if current_audio_available:
        widget.source_combo.setCurrentText("Current audio")
        assert not audio_path.isVisible()
        assert widget.current_audio_widget.isVisible()
        widget.current_audio_widget.start_seconds_field.setText("1.5")
        widget.current_audio_widget.stop_seconds_field.setText("3.0")
        assert widget.current_audio_request() == (1.5, 3.0)

        widget.source_combo.setCurrentText("File or folder")
        assert audio_path.isVisible()
        assert not widget.current_audio_widget.isVisible()
        assert widget.build_config().data_dir == "/tmp/clip.wav"


def test_window_layouts_use_expected_section_names(qtbot):
    window = gui.DASConformerWindow()
    prediction = gui.DASConformerWindow(initial_tab="predict")
    qtbot.addWidget(window)
    qtbot.addWidget(prediction)
    window.show()
    prediction.show()

    train_tabs = [window.train_widget.tabs.tabText(index) for index in range(window.train_widget.tabs.count())]
    train_setup = window.train_widget.tabs.widget(0)
    train_model = window.train_widget.tabs.widget(1)
    predict_content = prediction.predict_widget.layout().itemAt(0).widget()

    assert train_tabs == ["Setup", "Model"]
    assert isinstance(train_setup, QScrollArea)
    assert _column_group_titles(train_setup.widget()) == [
        ["Paths", "Execution"],
        ["Data"],
        ["Prediction and Evaluation"],
    ]
    assert isinstance(train_model, QScrollArea)
    assert train_model.widget().isAncestorOf(window.train_widget.model_class)
    assert not train_setup.widget().isAncestorOf(window.train_widget.model_class)
    assert isinstance(predict_content, QScrollArea)
    assert predict_content.widget() is prediction.predict_widget.content_panel
    assert _column_group_titles(prediction.predict_widget.content_panel) == [
        ["Source", "Paths", "Execution"],
        ["Data", "Model"],
        ["Output", "Evaluation"],
    ]
    assert prediction.predict_widget.paths_form.data_dir_field.label.text() == "Audio file or folder"
    assert not prediction.findChildren(QTabWidget)
    assert _magicgui_field_is_hidden(window.train_widget.trainer_form.gui.seed)
    assert _magicgui_field_is_hidden(window.train_widget.trainer_form.gui.num_devices)


def test_train_predict_after_training_controls(qtbot):
    window = gui.DASConformerWindow(
        current_audio_provider=lambda start, stop: (np.zeros(10), 1_000, start),
        current_duration_provider=lambda: 12.5,
        annotated_region_provider=lambda: (2.0, 4.0),
    )
    qtbot.addWidget(window)
    window.show()

    prediction = window.train_widget.prediction_form
    labels = [prediction.predict_after_train_combo.itemText(index) for index in range(prediction.predict_after_train_combo.count())]

    assert labels == ["Do not predict", "Current file", "Annotated region", "File or folder"]
    assert prediction.predict_after_train_label.text() == "Predict after training"
    assert "Predict after training" not in [group.title() for group in prediction.findChildren(QGroupBox)]
    assert prediction.predict_after_train_combo.currentText() == "Do not predict"
    assert prediction.time_range_widget.isHidden()
    assert prediction.file_or_folder_field.isHidden()

    prediction.predict_after_train_combo.setCurrentText("Current file")

    assert not prediction.time_range_widget.isHidden()
    assert prediction.time_range_widget.start_seconds_field.text() == "0.0"
    assert prediction.time_range_widget.stop_seconds_field.text() == "12.5"

    prediction.predict_after_train_combo.setCurrentText("File or folder")

    assert not prediction.file_or_folder_field.isHidden()
    assert prediction.file_or_folder_field.label.isHidden()


def test_file_or_folder_path_field_browses_file_or_directory(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    selected = {"file": str(tmp_path / "clip.wav"), "folder": str(tmp_path)}

    class FakeFileDialog:
        @staticmethod
        def getOpenFileName(*args, **kwargs):
            return selected["file"], "audio"

        @staticmethod
        def getExistingDirectory(*args, **kwargs):
            return selected["folder"]

    monkeypatch.setattr(gui, "QFileDialog", FakeFileDialog)
    field = gui.PathField(label="Audio file or folder", selection_mode="file_or_directory")
    qtbot.addWidget(field)

    assert field.browse_button.text() == "File"
    assert field.folder_browse_button is not None
    assert field.folder_browse_button.text() == "Folder"

    field.browse()
    assert field.value == str(tmp_path / "clip.wav")

    field.browse_folder()

    assert field.value == str(tmp_path)


def test_predict_data_selection_keeps_adjacent_output_default(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    selected = {"file": str(tmp_path / "clip.wav"), "folder": str(tmp_path)}

    class FakeFileDialog:
        @staticmethod
        def getOpenFileName(*args, **kwargs):
            return selected["file"], "audio"

        @staticmethod
        def getExistingDirectory(*args, **kwargs):
            return selected["folder"]

    monkeypatch.setattr(gui, "QFileDialog", FakeFileDialog)
    widget = gui.PredictPathsWidget()
    qtbot.addWidget(widget)

    widget.data_dir_field.browse()
    assert widget.output_dir == ""

    widget.data_dir_field.browse_folder()
    assert widget.output_dir == ""


def test_train_include_labels_dropdown_populates_from_data_dir(qtbot, tmp_path: Path):
    audio_path = tmp_path / "clip.wav"
    sf.write(audio_path, np.zeros(1_000, dtype=np.float32), 1_000)
    pd.DataFrame(
        [
            {"name": "pulse", "start_seconds": 0.1, "stop_seconds": 0.2},
            {"name": "sine", "start_seconds": 0.3, "stop_seconds": 0.4},
        ]
    ).to_csv(tmp_path / "clip_annotations.csv", index=False)
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)

    window.train_widget.paths_form.data_dir = str(tmp_path)
    qtbot.waitUntil(lambda: bool(window.train_widget.include_labels_widget.available_labels))
    labels = [
        window.train_widget.include_labels_widget.combo.itemText(index)
        for index in range(window.train_widget.include_labels_widget.combo.count())
    ]
    window.train_widget.include_labels_widget.set_labels(labels, selected_labels=["pulse"])

    assert labels == ["pulse", "sine"]
    assert window.train_widget.build_config().include_labels == ["pulse"]


def test_train_include_labels_uses_current_annotations(qtbot, tmp_path):
    annotations = pd.DataFrame({"name": ["sine", "pulse", "pulse", "noise", "annotation_start", "annotation_end"]})
    window = gui.DASConformerWindow(current_audio_provider=lambda *_: None, current_annotations_provider=lambda: annotations)
    qtbot.addWidget(window)
    widget = window.train_widget.include_labels_widget

    assert widget.available_labels == ["pulse", "sine"]
    assert widget.combo.lineEdit().text() == "All labels"
    assert window.train_widget.build_config().include_labels == []

    widget.combo._toggle_activated_index(1)

    assert window.train_widget.build_config().include_labels == ["pulse"]

    sf.write(tmp_path / "clip.wav", np.zeros(1000), 1000)
    (tmp_path / "clip_annotations.csv").write_text("name,start_seconds,stop_seconds\nchirp,0.1,0.2\n")
    window.train_widget.paths_form.data_dir = str(tmp_path)
    qtbot.waitUntil(lambda: widget.available_labels == ["chirp"])
    assert window.train_widget.build_config().include_labels == []
    window.train_widget.paths_form.data_source_combo.setCurrentText("Current audio")
    assert widget.available_labels == ["pulse", "sine"]


def test_train_include_labels_handles_empty_current_annotations(qtbot):
    window = gui.DASConformerWindow(current_annotations_provider=pd.DataFrame)
    qtbot.addWidget(window)
    widget = window.train_widget.include_labels_widget

    assert widget.combo.count() == 0
    assert widget.combo.lineEdit().text() == "No annotation labels"
    assert window.train_widget.build_config().include_labels == []


def test_include_labels_dropdown_toggles_on_activation(qtbot):
    widget = gui.IncludeLabelsWidget()
    qtbot.addWidget(widget)
    widget.set_labels(["pulse", "sine"])

    widget.combo._toggle_activated_index(0)

    assert widget.include_labels() == ["sine"]


def test_include_labels_dropdown_ignores_activation_after_pressed_toggle(qtbot):
    widget = gui.IncludeLabelsWidget()
    qtbot.addWidget(widget)
    widget.set_labels(["pulse", "sine"])

    widget.combo._toggle_index(widget.combo.model().index(0, 0))
    widget.combo._toggle_activated_index(0)

    assert widget.include_labels() == ["sine"]


def test_train_and_predict_dialogs_expose_detection_thresholds(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.show()
    window.train_widget.tabs.setCurrentWidget(window.train_widget.tabs.widget(1))

    postprocessing = window.train_widget.model_section.postprocessing_widget

    assert postprocessing.manual_form.gui.native.parent() is postprocessing
    postprocessing.manual_form.segment_threshold_low = 0.2
    postprocessing.manual_form.segment_threshold_high = 0.8
    postprocessing.manual_form.event_threshold = 0.7
    postprocessing.manual_form.event_dist_min_ms = 3.0
    postprocessing.manual_form.event_dist_max_ms = "40"
    config = window.train_widget.build_config()
    assert (config.segment_threshold_low, config.segment_threshold_high) == (0.2, 0.8)
    assert (config.event_threshold, config.event_dist_min_ms, config.event_dist_max_ms) == (0.7, 3.0, 40.0)

    prediction = gui.DASConformerWindow(initial_tab="predict")
    qtbot.addWidget(prediction)
    prediction.predict_widget.postprocessing_form.segment_threshold_low = 0.1
    prediction.predict_widget.postprocessing_form.segment_threshold_high = 0.9
    prediction.predict_widget.postprocessing_form.syllable_postprocessor = "binary_mask"
    prediction.predict_widget.evaluation_form.evaluate = True
    prediction.predict_widget.evaluation_form.split = "test"
    prediction.predict_widget.evaluation_form.syllable_tolerance_ms = 15.0
    predict_config = prediction.predict_widget.build_config()
    assert (predict_config.segment_threshold_low, predict_config.segment_threshold_high) == (0.1, 0.9)
    assert predict_config.syllable_postprocessor == "binary_mask"
    assert (predict_config.evaluate, predict_config.split, predict_config.syllable_tolerance_ms) == (True, "test", 15.0)


def test_learning_rate_field_preserves_decimal_precision(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)

    learning_rate = "0.000123456789"
    field = window.train_widget.model_section.hyperparameters_form.gui.learning_rate.native
    assert isinstance(field, QLineEdit)

    window.train_widget.model_section.hyperparameters_form.learning_rate = learning_rate

    assert field.text() == learning_rate
    assert window.train_widget.build_config().learning_rate == float(learning_rate)


def test_model_switch_keeps_sections_inside_the_dialog(qtbot):
    exposed = []

    class SectionEvents(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Show and obj.isWindow():
                exposed.append(obj)
            return False

    parent = gui.QMainWindow()
    qtbot.addWidget(parent)
    parent.show()
    window = gui.DASConformerWindow(parent=parent)
    qtbot.addWidget(window)
    window.show()
    watcher = SectionEvents(window)
    sections = window.train_widget.model_section.model_sections
    for section in sections:
        section.installEventFilter(watcher)

    for model_class in ("DAS", "whisperseg-aer", "DAS"):
        window.train_widget.model_class.setCurrentText(model_class)

    assert not exposed
    assert all(window.isAncestorOf(section) for section in sections)


def test_dialogs_inherit_the_das_icon(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    dialog = QDialog(window)
    assert not window.windowIcon().isNull()
    assert not gui.QApplication.windowIcon().isNull()
    assert dialog.windowIcon().cacheKey() == window.windowIcon().cacheKey()


@pytest.mark.parametrize("argv", [[], ["gui"]])
def test_empty_startup_does_not_open_a_loading_dialog(qtbot, monkeypatch, argv):
    from das.cli import cli_main
    from xarray_behave.gui import app as viewer

    def unexpected_dialog(*args, **kwargs):
        pytest.fail("Empty startup must not open a loading dialog")

    monkeypatch.setattr(viewer.QtWidgets.QFileDialog, "getOpenFileName", unexpected_dialog)
    monkeypatch.setattr(viewer.QtWidgets.QFileDialog, "getExistingDirectory", unexpected_dialog)
    monkeypatch.setattr(viewer.QtWidgets.QApplication, "exec_", lambda self: 0)
    cli_main(argv)
    window = viewer.QtWidgets.QApplication.instance()._xarray_behave_mainwin
    qtbot.addWidget(window)
    assert isinstance(window, viewer.PSV)
    assert not window.ds.data_vars and window.tmax == 0
    assert hasattr(window, "slice_view") and hasattr(window, "spec_view")
    assert window.isVisible()
    assert viewer.QtWidgets.QApplication.activeModalWidget() is None


def test_whisperseg_training_offers_published_models_and_local_checkpoint(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    selector = window.train_widget.model_section.initial_model_field

    assert window.train_widget.model_class.currentText() == "whisperseg-aer"
    assert window.train_widget.model_section.isAncestorOf(selector)
    assert not window.train_widget.paths_form.isAncestorOf(selector)
    config = window.train_widget.build_config()
    assert config.frontend_type == config.encoder_type == config.decoder_type == "whisperseg"
    assert (config.batch_size, config.learning_rate, config.num_epochs) == (1, 1e-4, 24)
    assert config.initial_model == ""

    assert selector.combo.itemText(0) == "Local checkpoint"
    assert not selector.isHidden()
    assert selector.combo.count() == 4
    assert selector.combo.currentText() == "Local checkpoint"

    selector.value = "whisperseg-aer:small-ms"

    assert selector.combo.currentText() == "WhisperSeg-AER · Small"
    assert window.train_widget.build_config().initial_model == "whisperseg-aer:small-ms"

    selector.value = "/tmp/local.ckpt"

    assert selector.combo.currentText() == "Local checkpoint"
    assert window.train_widget.build_config().initial_model == "/tmp/local.ckpt"

    window.train_widget.model_class.setCurrentText("DAS")

    assert selector.isHidden()
    assert selector.combo.currentText() == "Local checkpoint"


def test_predict_checkpoint_selector_accepts_published_and_local_models(qtbot):
    window = gui.DASConformerWindow(initial_tab="predict")
    qtbot.addWidget(window)
    selector = window.predict_widget.paths_form.checkpoint_field

    assert selector.combo.itemText(0) == "Local checkpoint"
    assert selector.combo.count() == 4

    selector.value = "whisperseg-aer:small-ms"

    assert selector.combo.currentText() == "WhisperSeg-AER · Small"
    assert window.predict_widget.build_config().checkpoint == "whisperseg-aer:small-ms"
    assert window.predict_widget.model_class_label.text() == "WhisperSeg"

    window.predict_widget.evaluation_form.evaluate = True
    assert window.predict_widget.build_config().evaluate
    assert not _magicgui_field_row(window.predict_widget.whisperseg_decoder_form.gui.generation_max_length).isHidden()

    selector.value = "/tmp/model.ckpt"

    assert selector.combo.currentText() == "Local checkpoint"
    assert selector.line_edit.text() == "/tmp/model.ckpt"
    assert window.predict_widget.build_config().checkpoint == "/tmp/model.ckpt"
    assert window.predict_widget.evaluation_form.gui.native.isEnabled()
    assert window.predict_widget.build_config().evaluate
    assert not _magicgui_field_row(window.predict_widget.data_form.gui.batch_size).isHidden()


def test_predict_model_pane_switches_controls_from_checkpoint(qtbot, tmp_path: Path):
    widget = gui.PredictCommandWidget()
    qtbot.addWidget(widget)

    assert widget.model_class_label.text() == "DAS"
    assert widget.model_stack.currentWidget() is widget.das_model_panel
    assert [box.title() for box in widget.das_model_panel.findChildren(QGroupBox)] == ["Runtime", "Postprocessing"]

    widget.runtime_form.num_workers = 3
    widget.runtime_form.num_devices = "2"
    widget.postprocessing_form.fill_gap_ms = 4.5
    widget.whisperseg_decoder_form.num_beams = 7
    whisperseg_checkpoint = tmp_path / "whisperseg.ckpt"
    torch.save(
        {
            "das": {"backend": "whisperseg"},
            "whisperseg": {
                "format": "das_whisperseg.checkpoint",
                "format_version": 1,
            },
        },
        whisperseg_checkpoint,
    )
    widget.paths_form.checkpoint = str(whisperseg_checkpoint)

    assert widget.model_class_label.text() == "WhisperSeg"
    assert widget.model_stack.currentWidget() is widget.whisperseg_model_panel
    assert [box.title() for box in widget.whisperseg_model_panel.findChildren(QGroupBox)] == ["Generation"]

    widget.paths_form.checkpoint = str(tmp_path / "das.ckpt")
    config = widget.build_config()

    assert widget.model_class_label.text() == "DAS"
    assert widget.runtime_form.num_workers == 3
    assert widget.postprocessing_form.fill_gap_ms == 4.5
    assert widget.whisperseg_decoder_form.num_beams == 7
    assert config.num_workers == 3
    assert config.num_devices == 2
    assert config.fill_gap_ms == 4.5
    assert config.num_beams == 7


def _magicgui_field_row(widget):
    return widget.native.parent()


def _magicgui_field_is_hidden(widget):
    row = _magicgui_field_row(widget)
    return widget.native.isHidden() or row.isHidden()


def test_training_control_fields_build_config_and_expose_whisperseg_options(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.train_widget.model_class.setCurrentText("DAS")
    model_section = window.train_widget.model_section
    form = model_section.hyperparameters_form
    encoder_form = model_section.encoder_settings_form

    assert _magicgui_field_is_hidden(form.gui.reduce_lr_min)
    assert _magicgui_field_is_hidden(form.gui.linear_lr_schedule)
    assert _magicgui_field_is_hidden(form.gui.weight_decay)
    assert _magicgui_field_is_hidden(form.gui.warmup_steps)
    assert not form.gui.native.isHidden()
    assert not _magicgui_field_row(form.gui.cross_entropy_weight).isHidden()
    assert not _magicgui_field_row(form.gui.learning_rate).isHidden()
    assert not _magicgui_field_row(form.gui.reduce_lr_factor).isHidden()

    form.early_stopping = False
    form.early_stopping_patience = 4
    form.reduce_lr = False
    form.reduce_lr_patience = 3
    form.reduce_lr_factor = "0.25"
    config = window.train_widget.build_config()

    assert config.early_stopping is False
    assert config.early_stopping_patience == 4
    assert config.reduce_lr is False
    assert config.reduce_lr_patience == 3
    assert config.reduce_lr_factor == 0.25

    window.train_widget.model_class.setCurrentText("whisperseg-aer")

    assert form.gui.early_stopping.native.isEnabled()
    assert _magicgui_field_is_hidden(form.gui.reduce_lr_min)
    assert not _magicgui_field_is_hidden(form.gui.linear_lr_schedule)
    assert not _magicgui_field_is_hidden(form.gui.weight_decay)
    assert not _magicgui_field_is_hidden(form.gui.warmup_steps)
    assert form.gui.linear_lr_schedule.native.isEnabled()
    assert encoder_form.gui.freeze_encoder.native.isEnabled()
    encoder_form.whisperseg_training_method = "full"
    assert encoder_form.gui.freeze_encoder.native.isEnabled()
    assert encoder_form.gui.unfreeze_encoder_after.native.isEnabled()
    assert encoder_form.unfreeze_encoder_after == 3
    encoder_form.whisperseg_training_method = "full"
    assert encoder_form.gui.freeze_encoder.native.isEnabled()
    assert encoder_form.gui.unfreeze_encoder_after.native.isEnabled()
    assert form.gui.learning_rate.native.isEnabled()

    form.linear_lr_schedule = True
    form.weight_decay = "0.02"
    form.warmup_steps = 12
    form.reduce_lr = False
    encoder_form.freeze_encoder = True
    assert encoder_form.gui.unfreeze_encoder_after.native.isEnabled()
    encoder_form.unfreeze_encoder_after = 3
    config = window.train_widget.build_config()
    assert config.linear_lr_schedule is True
    assert config.weight_decay == 0.02
    assert config.warmup_steps == 12
    assert config.freeze_encoder is True
    assert config.unfreeze_encoder_after == 3
    encoder_form.freeze_encoder = False
    assert not encoder_form.gui.unfreeze_encoder_after.native.isEnabled()


@pytest.mark.parametrize(
    ("frontend_type", "form_name"),
    [
        ("stft", "stft_frontend_form"),
        ("mel", "mel_frontend_form"),
        ("conv", "conv_frontend_form"),
        ("conv_resnet", "conv_frontend_form"),
    ],
)
def test_frontend_hop_seconds_fields_preserve_decimal_precision(qtbot, frontend_type, form_name):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.train_widget.model_class.setCurrentText("DAS")

    hop_seconds = "0.000123456789"
    model_section = window.train_widget.model_section
    form = getattr(model_section, form_name)
    field = form.gui.hop_seconds.native
    assert isinstance(field, QLineEdit)

    model_section.frontend_type.setCurrentText(frontend_type)
    form.hop_seconds = hop_seconds

    assert model_section.frontend_stack.currentWidget() is form.gui.native
    assert field.text() == hop_seconds
    assert window.train_widget.build_config().frontend_hop_seconds == float(hop_seconds)


def test_stft_frontend_exposes_frequency_bounds(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.train_widget.model_class.setCurrentText("DAS")

    model_section = window.train_widget.model_section
    model_section.frontend_type.setCurrentText("stft")
    model_section.stft_frontend_form.fmin = 250.0
    model_section.stft_frontend_form.fmax = "9000"

    assert hasattr(model_section.stft_frontend_form.gui, "fmin")
    assert isinstance(model_section.stft_frontend_form.gui.fmax.native, QLineEdit)
    config = window.train_widget.build_config()
    assert config.frontend_fmin == 250.0
    assert config.frontend_fmax == 9000.0


def _visible_model_section_titles(model_section) -> list[str]:
    sections = (
        model_section.chunking_section,
        model_section.frontend_section,
        model_section.encoder_section,
        model_section.decoder_section,
        model_section.optimization_section,
        model_section.postprocessing_section,
    )
    return [section.title() for section in sections if not section.isHidden()]


def _model_section_column_titles(model_section) -> list[list[str]]:
    columns = []
    for column in model_section.model_columns:
        column_layout = column.layout()
        titles = []
        for index in range(column_layout.count()):
            widget = column_layout.itemAt(index).widget()
            if isinstance(widget, QGroupBox):
                titles.append(widget.title())
        columns.append(titles)
    return columns


def test_model_class_switches_between_das_and_whisperseg_sections(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.train_widget.model_class.setCurrentText("DAS")

    model_section = window.train_widget.model_section
    assert window.train_widget.model_class.currentText() == "DAS"
    assert not model_section.findChildren(QTabWidget)
    assert _visible_model_section_titles(model_section) == [
        "Chunking",
        "Frontend",
        "Encoder",
        "Decoder",
        "Optimization",
        "Postprocessing",
    ]
    assert _model_section_column_titles(model_section) == [
        ["Chunking", "Frontend"],
        ["Encoder"],
        ["Decoder", "Optimization", "Postprocessing"],
    ]
    assert model_section.frontend_type.findText("whisperseg") == -1
    assert model_section.encoder_type.findText("whisperseg") == -1
    assert model_section.decoder_type.findText("whisperseg") == -1

    model_section.chunking_form.num_time_steps = 2048
    model_section.chunking_form.chunk_stride = "1024"
    model_section.chunking_form.split_within_files = True
    model_section.postprocessing_widget.manual_form.fill_gap_ms = 6.5
    model_section.frontend_type.setCurrentText("mel")
    model_section.decoder_type.setCurrentText("linear")
    window.train_widget.model_class.setCurrentText("whisperseg-aer")

    assert _visible_model_section_titles(model_section) == [
        "Frontend",
        "Decoder",
        "Optimization",
    ]
    assert _model_section_column_titles(model_section) == [
        ["Frontend"],
        ["Decoder"],
        ["Optimization"],
    ]
    assert _magicgui_field_is_hidden(model_section.hyperparameters_form.gui.cross_entropy_weight)
    assert not _magicgui_field_is_hidden(model_section.encoder_settings_form.gui.freeze_encoder)
    assert hasattr(model_section.whisperseg_frontend_form.gui, "min_frequency")
    assert hasattr(model_section.whisperseg_decoder_form.gui, "generation_max_length")
    assert model_section.whisperseg_frontend_form.min_frequency == ""
    assert model_section.whisperseg_frontend_form.frequency_scale == "1.0"
    assert window.train_widget.data_form.batch_size == 1
    assert window.train_widget.data_form.validation_fraction == 0.125
    assert window.train_widget.data_form.test_fraction == 0.0
    assert window.train_widget.trainer_form.num_epochs == 24
    assert model_section.tcn_encoder_form.dropout == 0.0
    assert model_section.whisperseg_decoder_form.decoder_dropout == 0.0
    assert float(model_section.hyperparameters_form.learning_rate) == 1e-4
    assert model_section.hyperparameters_form.early_stopping_patience == 5

    model_section.whisperseg_frontend_form.min_frequency = "250"
    model_section.whisperseg_frontend_form.frequency_scale = "0.5"
    model_section.whisperseg_frontend_form.spec_time_step = "0.001"
    model_section.whisperseg_decoder_form.decoder_dropout = 0.25
    model_section.hyperparameters_form.learning_rate = 1e-4
    model_section.whisperseg_decoder_form.generation_max_length = 222
    config = window.train_widget.build_config()
    assert config.frontend_type == "whisperseg"
    assert config.min_frequency == 250
    assert config.frequency_scale == 0.5
    assert config.spec_time_step == 0.001
    assert config.decoder_dropout == 0.25
    assert config.learning_rate == 1e-4
    assert config.generation_max_length == 222

    window.train_widget.model_class.setCurrentText("DAS")

    assert model_section.frontend_type.currentText() == "mel"
    assert model_section.decoder_type.currentText() == "linear"
    config = window.train_widget.build_config()
    assert model_section.chunking_form.num_time_steps == 2048
    assert model_section.chunking_form.chunk_stride == "1024"
    assert model_section.postprocessing_widget.manual_form.fill_gap_ms == 6.5
    assert config.frontend_type == "mel"
    assert config.num_time_steps == 2048
    assert config.chunk_stride == 1024
    assert config.split_within_files is True
    assert config.fill_gap_ms == 6.5


def test_loading_whisperseg_state_selects_whisperseg_model_class(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)

    state = gui.TrainGuiState()
    state.model_selection.frontend_type = "whisperseg"
    state.model_selection.encoder_type = "whisperseg"
    state.model_selection.decoder_type = "whisperseg"
    window.train_widget.load_state(state)

    assert window.train_widget.model_class.currentText() == "whisperseg-aer"
    assert window.train_widget.build_config().encoder_type == "whisperseg"


def test_save_and_load_use_flat_yaml(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.train_widget.model_class.setCurrentText("DAS")
    window.show()

    train_path = tmp_path / "train.yaml"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(train_path), "yaml"))
    window.train_widget.paths_form.data_dir = "/tmp/audio"
    window.train_widget.paths_form.output_dir = "/tmp/run"
    window.train_widget.model_section.initial_model = "/tmp/initial.ckpt"
    window.train_widget.paths_form.checkpoint_prefix = "zf"
    qtbot.mouseClick(window.save_button, Qt.MouseButton.LeftButton)

    train_payload = yaml.safe_load(train_path.read_text(encoding="utf-8"))
    assert train_payload["data_dir"] == "/tmp/audio"
    assert train_payload["initial_model"] == "/tmp/initial.ckpt"
    assert train_payload["checkpoint_prefix"] == "zf"
    assert train_payload["mode"] == "train"
    assert train_payload["frontend_type"] == "mel"

    predict_path = tmp_path / "predict.yaml"
    window = gui.DASConformerWindow(initial_tab="predict")
    qtbot.addWidget(window)
    window.show()
    window.predict_widget.paths_form.data_dir = "/tmp/audio"
    window.predict_widget.paths_form.checkpoint = "/tmp/model.ckpt"
    window.predict_widget.paths_form.output_dir = "/tmp/predictions"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(predict_path), "yaml"))
    qtbot.mouseClick(window.save_button, Qt.MouseButton.LeftButton)

    predict_payload = yaml.safe_load(predict_path.read_text(encoding="utf-8"))
    assert predict_payload["mode"] == "predict"
    assert predict_payload["checkpoint"] == "/tmp/model.ckpt"
    assert predict_payload["evaluate"] is False
    assert predict_payload["split"] is None

    load_path = tmp_path / "predict-load.yaml"
    load_path.write_text(
        yaml.safe_dump(
            {
                "mode": "predict",
                "data_dir": "/new/audio",
                "checkpoint": "/new/model.ckpt",
                "output_dir": "/new/predictions",
                "output_suffix": "_frames.csv",
                "existing_annotations": "skip",
                "evaluate": True,
                "split": "test",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(load_path), "yaml"))
    qtbot.mouseClick(window.load_button, Qt.MouseButton.LeftButton)

    assert window.predict_widget.paths_form.data_dir == "/new/audio"
    assert window.predict_widget.paths_form.checkpoint == "/new/model.ckpt"
    assert window.predict_widget.prediction_form.output_suffix == "_frames.csv"
    assert window.predict_widget.prediction_form.existing_annotations == "skip"
    loaded_predict_config = window.predict_widget.build_config()
    assert loaded_predict_config.evaluate is True
    assert loaded_predict_config.split == "test"
    assert loaded_predict_config.existing_annotations == "skip"


def test_loading_predict_config_from_train_opens_separate_window(qtbot, tmp_path):
    train_window = gui.DASConformerWindow()
    qtbot.addWidget(train_window)
    train_window.train_widget.paths_form.data_dir = "/train/audio"
    train_window.show()
    config = tmp_path / "predict.yaml"
    config.write_text("mode: predict\ncheckpoint: model.ckpt\nbatch_size: 3\n", encoding="utf-8")

    train_window.load_config_path(str(config))

    predict_window = train_window.findChild(gui.DASConformerWindow)
    assert predict_window.isVisible()
    assert predict_window.active_command_name() == "predict"
    assert predict_window.predict_widget.build_config().batch_size == 3
    assert train_window.isVisible()
    assert train_window.active_command_name() == "train"
    assert train_window.train_widget.paths_form.data_dir == "/train/audio"
    predict_window.close()


def test_startup_config_opens_predict_window(qtbot):
    window = gui.DASConformerWindow(
        startup_config=Config(
            mode="predict",
            data_dir="/startup/audio",
            checkpoint="/startup/model.ckpt",
            output_dir="/startup/predictions",
            output_suffix="_frames.csv",
            existing_annotations="merge",
            evaluate=True,
            generation_max_length=333,
            num_trials=4,
            num_beams=6,
            top_k=3,
            top_p=0.8,
            length_penalty=0.7,
        )
    )
    qtbot.addWidget(window)
    window.show()

    assert window.active_command_name() == "predict"
    assert window.predict_widget.paths_form.data_dir == "/startup/audio"
    assert window.predict_widget.prediction_form.output_suffix == "_frames.csv"
    assert window.predict_widget.prediction_form.existing_annotations == "merge"
    assert window.predict_widget.whisperseg_decoder_form.generation_max_length == 333
    assert window.predict_widget.whisperseg_decoder_form.num_trials == 4
    assert window.predict_widget.whisperseg_decoder_form.num_beams == 6
    assert window.predict_widget.whisperseg_decoder_form.top_k == 3
    assert window.predict_widget.whisperseg_decoder_form.top_p == 0.8
    assert window.predict_widget.whisperseg_decoder_form.length_penalty == 0.7
    loaded_predict_config = window.predict_widget.build_config()
    assert loaded_predict_config.evaluate is True
    assert loaded_predict_config.split is None
    assert loaded_predict_config.existing_annotations == "merge"
    assert loaded_predict_config.generation_max_length == 333
    assert loaded_predict_config.num_trials == 4
    assert loaded_predict_config.num_beams == 6
    assert loaded_predict_config.top_k == 3
    assert loaded_predict_config.top_p == 0.8
    assert loaded_predict_config.length_penalty == 0.7


def test_predict_checkpoint_selection_loads_checkpoint_predict_defaults(qtbot, tmp_path: Path):
    checkpoint_path = tmp_path / "model.ckpt"
    torch.save(
        {
            "das": {
                "predict": {
                    "batch_size": 7,
                    "fill_gap_ms": 3.5,
                    "min_syllable_ms": 12.0,
                }
            }
        },
        checkpoint_path,
    )
    widget = gui.PredictCommandWidget()
    qtbot.addWidget(widget)
    widget.data_form.batch_size = 99
    widget.prediction_form.output_suffix = "_custom.csv"
    widget.prediction_form.existing_annotations = "merge"
    widget.postprocessing_form.fill_gap_ms = 99.0
    widget.postprocessing_form.min_syllable_ms = 99.0

    widget.paths_form.checkpoint = str(checkpoint_path)

    assert widget.data_form.batch_size == 7
    assert widget.prediction_form.output_suffix == "_custom.csv"
    assert widget.prediction_form.existing_annotations == "merge"
    assert widget.postprocessing_form.fill_gap_ms == 3.5
    assert widget.postprocessing_form.min_syllable_ms == 12.0

    config = Config(mode="predict", checkpoint=str(checkpoint_path), min_syllable_ms=10.0)
    widget.load_state(gui.predict_config_to_gui_state(config))
    assert widget.postprocessing_form.fill_gap_ms == 3.5
    assert widget.postprocessing_form.min_syllable_ms == 10.0
    widget.postprocessing_form.fill_gap_ms = 10.0
    assert "fill_gap_ms" not in widget.build_config()._default_fields


@pytest.fixture
def local_command(monkeypatch):
    # Exercise the actual child entry point with a local pipe for mocked model calls.
    def run(worker):
        messages = []
        gui._run_command_process(
            worker.command_name, worker.config, worker.predict_after_train, worker.audio,
            worker.samplerate, worker.time_offset_seconds, worker.stop_event,
            SimpleNamespace(send=messages.append, close=lambda: None),
        )
        return next(payload for kind, payload in messages if kind == "finished")

    monkeypatch.setattr(gui.JobWorker, "_run_train_in_process", run)


def test_predict_worker_passes_audio_only_for_current_audio(qtbot, monkeypatch: pytest.MonkeyPatch, local_command):
    calls = []

    def fake_predict(config, *, audio=None, samplerate=None, verbose=False, stop_event=None):
        calls.append({"config": config, "audio": audio, "samplerate": samplerate, "verbose": verbose})
        if audio is None:
            return ["/tmp/predictions/file_annotations.csv"]
        return pd.DataFrame([{"name": "song", "start_seconds": 0.1, "stop_seconds": 0.2}])

    monkeypatch.setattr(gui, "predict", fake_predict)
    config = Config(mode="predict", checkpoint="/tmp/model.ckpt")

    current_worker = gui.JobWorker(
        "predict",
        config,
        audio=np.arange(10),
        samplerate=1_000,
        time_offset_seconds=2.0,
    )
    current_payloads = []
    current_worker.finished.connect(current_payloads.append)
    current_worker.run()

    assert len(current_payloads) == 1
    assert current_payloads[0]["ok"] is True
    assert current_payloads[0]["time_offset_seconds"] == 2.0
    np.testing.assert_array_equal(calls[0]["audio"], np.arange(10))
    assert calls[0]["samplerate"] == 1_000

    folder_worker = gui.JobWorker("predict", config)
    folder_payloads = []
    folder_worker.finished.connect(folder_payloads.append)
    folder_worker.run()

    assert folder_payloads[0]["result"] == ["/tmp/predictions/file_annotations.csv"]
    assert calls[1]["audio"] is None
    assert calls[1]["samplerate"] is None


@pytest.mark.parametrize("has_result", [True, False])
@pytest.mark.parametrize("closed_error", [EOFError, BrokenPipeError])
def test_process_worker_handles_closed_output_pipe(qtbot, monkeypatch, has_result, closed_error):
    payload = {"ok": True, "command": "predict", "result": []}
    messages = [("finished", payload)] if has_result else []

    def poll(*_):
        if not messages:
            raise closed_error()
        return True

    parent = SimpleNamespace(poll=poll, recv=lambda: messages.pop(0), close=lambda: None)
    child = SimpleNamespace(close=lambda: None)
    process = SimpleNamespace(start=lambda: None, join=lambda **_: None, is_alive=lambda: False, exitcode=0)
    context = SimpleNamespace(Pipe=lambda **_: (parent, child), Process=lambda **_: process)
    monkeypatch.setattr(gui.multiprocessing, "get_context", lambda _: context)
    worker = gui.JobWorker("predict", Config(mode="predict", checkpoint="whisperseg-aer:small-ms"))

    result = worker._run_train_in_process()

    if has_result:
        assert result == payload
    else:
        assert not result["ok"]
        assert "process exited" in result["error"]


def test_train_worker_predicts_after_successful_training(qtbot, monkeypatch: pytest.MonkeyPatch, local_command):
    calls = []

    def fake_train(config, *, verbose=False, stop_event=None, emit_epoch_logs=False):
        calls.append({"command": "train", "config": config, "verbose": verbose, "emit_epoch_logs": emit_epoch_logs})
        return "/tmp/model.ckpt"

    def fake_predict(config, *, audio=None, samplerate=None, verbose=False, stop_event=None):
        calls.append(
            {
                "command": "predict",
                "config": config,
                "audio": audio,
                "samplerate": samplerate,
                "verbose": verbose,
                "stop_event": stop_event,
            }
        )
        return pd.DataFrame([{"name": "song", "start_seconds": 0.1, "stop_seconds": 0.2}])

    monkeypatch.setattr(gui, "train", fake_train)
    monkeypatch.setattr(gui, "predict", fake_predict)
    worker = gui.JobWorker(
        "train",
        Config(mode="train", data_dir="/tmp/audio", output_dir="/tmp/run"),
        predict_after_train={
            "config": Config(mode="predict", data_dir="", checkpoint="", output_dir=""),
            "audio": np.arange(10),
            "samplerate": 1_000,
            "time_offset_seconds": 2.0,
        },
    )
    payloads = []
    worker.finished.connect(payloads.append)

    worker.run()

    assert payloads[0]["ok"] is True
    assert payloads[0]["result"] == "/tmp/model.ckpt"
    assert payloads[0]["prediction_after_train"]["time_offset_seconds"] == 2.0
    assert calls[1]["command"] == "predict"
    assert calls[1]["config"].checkpoint == "/tmp/model.ckpt"
    np.testing.assert_array_equal(calls[1]["audio"], np.arange(10))
    assert calls[1]["samplerate"] == 1_000


def test_current_file_predict_after_training_uses_audio_provider_without_duration_provider(qtbot):
    calls = []
    window = gui.DASConformerWindow(
        current_audio_provider=lambda start, stop: calls.append((start, stop)) or (np.zeros(10), 1_000, start),
    )
    qtbot.addWidget(window)
    window.train_widget.prediction_form.predict_after_train_combo.setCurrentText("Current file")

    request = window._build_predict_after_train_request(
        Config(mode="train", data_dir="/tmp/audio", output_dir="/tmp/run")
    )

    assert request["samplerate"] == 1_000
    assert calls == [(0.0, None)]


def test_annotated_region_predict_after_training_uses_provider_bounds(qtbot):
    calls = []
    window = gui.DASConformerWindow(
        current_audio_provider=lambda start, stop: calls.append((start, stop)) or (np.zeros(10), 1_000, start),
        annotated_region_provider=lambda: [(0.5, 1.0), (0.2, 0.4)],
    )
    qtbot.addWidget(window)
    window.train_widget.prediction_form.predict_after_train_combo.setCurrentText("Annotated region")

    request = window._build_predict_after_train_request(
        Config(mode="train", data_dir="/tmp/audio", output_dir="/tmp/run")
    )

    assert request["samplerate"] == 1_000
    assert calls == [(0.2, 1.0)]


def test_train_worker_skips_prediction_after_cancelled_or_failed_training(qtbot, monkeypatch: pytest.MonkeyPatch, local_command):
    predict_calls = []

    def fake_cancelled_train(config, *, verbose=False, stop_event=None, emit_epoch_logs=False):
        stop_event.set()
        return "/tmp/model.ckpt"

    monkeypatch.setattr(gui, "train", fake_cancelled_train)
    monkeypatch.setattr(gui, "predict", lambda *args, **kwargs: predict_calls.append((args, kwargs)))
    stop_event = threading.Event()
    worker = gui.JobWorker(
        "train",
        Config(mode="train", data_dir="/tmp/audio", output_dir="/tmp/run"),
        predict_after_train={"config": Config(mode="predict", data_dir="/tmp/audio", checkpoint="", output_dir="/tmp/pred")},
        stop_event=stop_event,
    )
    payloads = []
    worker.finished.connect(payloads.append)

    worker.run()

    assert payloads[0]["ok"] is True
    assert payloads[0]["cancelled"] is True
    assert "prediction_after_train" not in payloads[0]
    assert predict_calls == []

    def fake_failed_train(config, *, verbose=False, stop_event=None, emit_epoch_logs=False):
        raise RuntimeError("failed")

    monkeypatch.setattr(gui, "train", fake_failed_train)
    worker = gui.JobWorker(
        "train",
        Config(mode="train", data_dir="/tmp/audio", output_dir="/tmp/run"),
        predict_after_train={"config": Config(mode="predict", data_dir="/tmp/audio", checkpoint="", output_dir="/tmp/pred")},
    )
    payloads = []
    worker.finished.connect(payloads.append)

    worker.run()

    assert payloads[0]["ok"] is False
    assert predict_calls == []


def test_preset_dropdown_applies_current_window_presets_and_preserves_paths(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    window.show()

    window.train_widget.paths_form.data_dir = "/tmp/train-audio"
    window.train_widget.paths_form.output_dir = "/tmp/train-run"
    window.apply_selected_preset(window.preset_dropdown.findData("fly-pulse"))

    assert window.active_command_name() == "train"
    assert window.train_widget.paths_form.data_dir == "/tmp/train-audio"
    assert window.train_widget.paths_form.output_dir == "/tmp/train-run"
    assert window.train_widget.model_section.chunking_form.num_time_steps == 4096
    assert window.train_widget.model_section.chunking_form.chunk_stride == "2048"
    assert window.train_widget.model_section.frontend_type.currentText() == "conv_resnet"
    assert window.train_widget.model_section.encoder_type.currentText() == "tcn"
    assert window.train_widget.model_section.conv_frontend_form.hop_seconds == "0.001"
    assert window.train_widget.model_section.conv_frontend_form.pad_mode == "reflect"
    assert window.train_widget.model_section.tcn_encoder_form.hidden_size == 64
    assert window.train_widget.model_section.tcn_encoder_form.num_layers == 1
    assert window.train_widget.build_config().include_labels == ["pulse"]
    assert window.preset_dropdown.currentIndex() == 0

    window.apply_selected_preset(window.preset_dropdown.findData("tweetynet"))

    assert window.train_widget.paths_form.data_dir == "/tmp/train-audio"
    assert window.train_widget.paths_form.output_dir == "/tmp/train-run"
    assert window.train_widget.model_section.frontend_type.currentText() == "stft"
    assert window.train_widget.model_section.encoder_type.currentText() == "tweetynet"
    assert window.train_widget.model_section.tweetynet_encoder_form.hidden_size == 512
    assert window.train_widget.model_section.tweetynet_encoder_form.num_layers == 1
    assert window.train_widget.model_section.tweetynet_encoder_form.kernel_size == 5

    train_log = window.log_output.toPlainText()
    assert "Applied Fly pulse train config." in train_log
    assert "Applied TweetyNet train config." in train_log

    window = gui.DASConformerWindow(initial_tab="predict")
    qtbot.addWidget(window)
    window.predict_widget.paths_form.data_dir = "/tmp/predict-audio"
    window.predict_widget.paths_form.checkpoint = "/tmp/model.ckpt"
    window.predict_widget.paths_form.output_dir = "/tmp/predict-run"
    window.apply_selected_preset(window.preset_dropdown.findData("zebra-finch"))

    assert window.active_command_name() == "predict"
    assert window.predict_widget.paths_form.data_dir == "/tmp/predict-audio"
    assert window.predict_widget.paths_form.checkpoint == "/tmp/model.ckpt"
    assert window.predict_widget.paths_form.output_dir == "/tmp/predict-run"
    assert window.predict_widget.data_form.batch_size == 32
    assert window.predict_widget.postprocessing_form.fill_gap_ms == 5.0
    assert window.predict_widget.postprocessing_form.min_syllable_ms == 20.0
    assert window.predict_widget.build_config().syllable_tolerance_ms == 20.0

    assert "Applied Zebra Finch predict config." in window.log_output.toPlainText()


def test_whisperseg_lora_and_full_recipes_survive_gui_switches(qtbot):
    window = gui.DASConformerWindow()
    qtbot.addWidget(window)
    widget = window.train_widget
    widget.model_class.setCurrentText("whisperseg-aer")
    settings = widget.model_section.encoder_settings_form
    config = widget.build_config()
    assert config.whisperseg_training_method == "lora"
    assert (config.batch_size, config.accumulate_grad_batches, config.max_length) == (1, 4, 128)
    assert config.validation_fraction == 0.125 and config.seed == 0
    assert config.reduce_lr and not config.linear_lr_schedule
    assert not widget.trainer_form.save_resumable_checkpoint
    assert widget.trainer_form.gui.save_resumable_checkpoint.label == "Save resumable checkpoint"
    widget.trainer_form.save_resumable_checkpoint = True
    assert widget.build_config().save_resumable_checkpoint
    settings.whisperseg_training_method = "full"
    full = widget.build_config()
    assert (full.batch_size, full.learning_rate, full.num_epochs) == (4, 3e-6, 10)
    assert full.accumulate_grad_batches == 1 and full.freeze_encoder
    assert full.linear_lr_schedule and not full.reduce_lr
    assert settings.gui.freeze_encoder.native.isEnabled()
    widget.model_section.hyperparameters_form.learning_rate = "0.000007"
    settings.freeze_encoder = True
    settings.unfreeze_encoder_after = 5
    settings.whisperseg_training_method = "lora"
    assert widget.build_config().learning_rate == 1e-4
    assert widget.build_config().freeze_encoder
    assert widget.build_config().unfreeze_encoder_after == 5
    settings.freeze_encoder = False
    settings.whisperseg_training_method = "full"
    assert widget.build_config().learning_rate == 7e-6
    assert not widget.build_config().freeze_encoder
    assert widget.build_config().unfreeze_encoder_after == 5
    widget.model_class.setCurrentText("DAS")
    native = widget.build_config()
    assert native.batch_size == 8 and not native.freeze_encoder
    assert native.unfreeze_encoder_after == 3
    assert _magicgui_field_is_hidden(settings.gui.unfreeze_encoder_after)
    native.copy(data_dir="data", output_dir="run").validate()

@pytest.mark.parametrize("command", ["train", "predict"])
def test_gui_keeps_settings_missing_from_the_form(qtbot, tmp_path, command):
    cfg = Config(mode=command, data_dir=str(tmp_path), output_dir="", audio_dataset="microphone",
                 checkpoint="whisperseg-aer:small-ms", frequency_scale=2.0, spec_time_step=0.004,
                 min_frequency=500, data_samplerate_hz=22050, target_samplerate_hz=32000,
                 validation_fraction=0.25, test_fraction=0.15, split_within_files=True)
    window = gui.DASConformerWindow(startup_config=cfg)
    qtbot.addWidget(window)
    widget = window.active_widget()
    widget.data_form.batch_size = 3
    actual = widget.build_config()
    assert actual.to_mapping() == cfg.copy(batch_size=3).to_mapping()


def test_in_memory_folder_config_does_not_send_results_to_open_audio(qtbot, tmp_path, monkeypatch):
    cfg = Config(mode="predict", data_dir=str(tmp_path), output_dir="", checkpoint="model.ckpt")
    window = gui.DASConformerWindow(startup_config=cfg, current_audio_provider=lambda *_: None)
    qtbot.addWidget(window)
    errors = []
    monkeypatch.setattr(window, "_show_error", lambda title, message: errors.append(message))
    window.run_active_command()
    assert "Choose an output directory" in errors[0]
    assert not window.is_busy()
    assert window.predict_widget.build_config().output_dir == ""
