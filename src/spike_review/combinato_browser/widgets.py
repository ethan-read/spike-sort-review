"""Widget construction and signal wiring; feature logic lives in controllers."""

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QComboBox,
    QButtonGroup,
    QRadioButton,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from spike_review.waveform_projection_pane import WaveformProjectionPane
from .wire_panel import WirePanel
from .phase_panel import PhasePanel
from .place_field_panel import PlaceFieldPanel
from .navigation import LR, SI
from .individual_events import IndividualEvents
from .thumbnails import WideThumbnailDelegate


def build_browser_ui(window):
    configure_upstream(window)
    build_timeline(window)
    build_curation(window)
    build_notes(window)
    build_overlap(window)
    build_thumbnails(window)
    build_navigation(window)


def configure_upstream(window):
    # Legacy job loaders replace only backend, bypassing the browser's
    # identity, notes, timing and polarity lifecycle.
    for action in (window.actionOpenJobs, window.actionNextJob, window.actionGotoJob):
        action.setEnabled(False)
        action.setToolTip("Use the session browser selectors to open review sortings.")
    # Combinato derives the figure background from Qt's palette, which
    # can make dark tick labels unreadable in macOS dark mode.
    for canvas in (
        window.groupOverviewFigure,
        window.allGroupsFigure,
        window.groupsComparisonFigure,
    ):
        canvas.fig.set_facecolor("#f5f6f8")


def build_timeline(window):
    overview = window.groupOverviewFigure
    # Upstream still updates and highlights these axes internally. Keep them
    # hidden while moving the retained plots into a compact two-row grid.
    for axes in (overview.meanDensAx, overview.meanDensLogAx, overview.meanAx):
        axes.set_visible(False)
    grid = overview.fig.add_gridspec(
        2, 3, left=0.08, right=0.97, bottom=0.10, top=0.95, hspace=0.40, wspace=0.30
    )
    for axes, position in (
        (overview.isiAx, grid[0, 0]),
        (overview.cumSpikeAx, grid[0, 1]),
        (overview.maxDistrAx, grid[0, 2]),
        (overview.overTimeAx, grid[1, :]),
    ):
        axes.set_subplotspec(position)
    # Keep the existing grid at a readable height and scroll to the
    # additional full-width time-series plot below it.
    window.oneGroupLayout.removeWidget(window.groupOverviewFigure)
    window.groupOverviewFigure.setMinimumHeight(460)
    window.one_group_scroll = QScrollArea(window.oneGroupTab)
    window.one_group_scroll.setWidgetResizable(True)
    scroll_content = QWidget()
    scroll_layout = QVBoxLayout(scroll_content)
    scroll_layout.setContentsMargins(0, 0, 0, 0)
    acg_controls = QHBoxLayout()
    range_label = QLabel("Autocorrelogram range")
    range_font = range_label.font()
    range_font.setPointSizeF(range_font.pointSizeF() + 1)
    range_label.setFont(range_font)
    acg_controls.addWidget(range_label)
    window.acg_range = QComboBox()
    window.acg_range.addItem("200 ms", (200, 1))
    window.acg_range.addItem("1 min", (60000, 200))
    window.acg_range.addItem("5 min", (300000, 1000))
    window.acg_range.setToolTip(
        "Longer ranges use wider time bins: 200 ms for 1 min, 1 s for 5 min."
    )
    window.acg_range.currentIndexChanged.connect(window.timeline.change_acg_range)
    window.acg_range.setToolTip(
        "Longer autocorrelogram ranges use wider time bins: 200 ms for 1 min and 1 s for 5 min. "
        "Fano factor uses complete 1-second bins, including excluded time."
    )
    acg_controls.addWidget(window.acg_range)
    window.horizontalLayout_3.insertSpacing(1, 12)
    window.horizontalLayout_3.insertLayout(2, acg_controls)
    scroll_layout.addWidget(window.groupOverviewFigure)
    window.rate_status = QLabel()
    window.rate_status.hide()
    window.rate_status.setWordWrap(True)
    scroll_layout.addWidget(window.rate_status)
    window.rate_figure = Figure(figsize=(10, 3), facecolor="#f5f6f8")
    window.rate_figure.subplots_adjust(left=0.09, right=0.9, bottom=0.2, top=0.86)
    window.rate_axes = window.rate_figure.add_subplot(111)
    window.rate_canvas = FigureCanvasQTAgg(window.rate_figure)
    window.rate_canvas.setMinimumHeight(280)
    scroll_layout.addWidget(window.rate_canvas)
    window.phase_panel = PhasePanel(scroll_layout, window)
    window.one_group_scroll.setWidget(scroll_content)
    window.oneGroupLayout.addWidget(window.one_group_scroll)
    window.timeline.label_overview()


def build_curation(window):
    QApplication.instance().installEventFilter(window)
    window.artifactRadioButton.setToolTip("Mark the current group as artifact (⌥⌘A).")
    window.listView.setSelectionMode(QAbstractItemView.ExtendedSelection)
    window.destination_box = QComboBox()
    window.destination_box.setToolTip("Choose the group to receive the selected clusters.")
    window.move_button = QPushButton("Move selected to group:")
    row_height = max(window.move_button.sizeHint().height(), window.destination_box.sizeHint().height())
    window.move_button.setFixedHeight(row_height)
    window.destination_box.setFixedHeight(row_height)
    window.move_button.clicked.connect(window.move_selected_to_group)
    window.split_button = QPushButton("Move selected to new group")
    window.split_button.clicked.connect(window.split_selected)
    window.delete_cluster_button = QPushButton("Delete cluster")
    window.delete_cluster_button.setEnabled(False)
    window.delete_cluster_button.setToolTip("Select one manual cluster to delete it.")
    window.delete_cluster_button.clicked.connect(window.curation.delete_selected_cluster)
    window.undo_button = QPushButton("Undo last change")
    window.undo_button.clicked.connect(window.undo_curation)
    window.undo_button.setEnabled(False)
    window.undo_button.setToolTip(
        "Undo changes in this polarity since opening the current channel. The restored state is saved."
    )
    window.redo_button = QPushButton("Redo last change")
    window.redo_button.clicked.connect(window.curation.redo)
    window.redo_button.setEnabled(False)
    window.redo_button.setToolTip("Reapply the last undone change in this polarity and save it.")
    window.listView.setToolTip("Select thumbnails with ⌘/Ctrl-click to move several clusters together.")
    controls = QGridLayout()
    controls.setVerticalSpacing(2)
    controls.setHorizontalSpacing(6)
    controls.addWidget(window.move_button, 0, 0)
    controls.addWidget(window.destination_box, 0, 1)
    controls.addWidget(window.split_button, 1, 0)
    controls.addWidget(window.delete_cluster_button, 1, 1)
    controls.addWidget(window.undo_button, 2, 0)
    controls.addWidget(window.redo_button, 2, 1)
    window.verticalLayout.insertLayout(1, controls)


def build_notes(window):
    window.notes_view = QPlainTextEdit()
    note_font = window.notes_view.font()
    note_font.setPointSizeF(note_font.pointSizeF() + 1)
    window.notes_view.setFont(note_font)
    window.notes_view.setPlaceholderText("Notes for this group (saved automatically)")
    line_height = window.notes_view.fontMetrics().lineSpacing()
    window.notes_view.setMinimumHeight(3 * line_height + 20)
    window.notes_view.setEnabled(False)
    window.notes_status = QLabel("Select a group to add notes.")
    window.notes_status.setWordWrap(True)
    notes_label = QLabel("Group notes")
    label_font = notes_label.font()
    label_font.setPointSizeF(label_font.pointSizeF() + 1)
    notes_label.setFont(label_font)
    notes = QWidget()
    layout = QVBoxLayout(notes)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    layout.addWidget(notes_label)
    shared = window.shared_notes_view = QPlainTextEdit()
    shared.setReadOnly(True)
    shared.setFont(note_font)
    shared.setAccessibleName("Shared group note")
    shared.setToolTip("Shared note · read only. Write your private notes below.")
    shared.setFixedHeight(4 * line_height + 16)
    shared.hide()
    layout.addWidget(shared)
    layout.addWidget(window.notes_view)
    window.verticalLayout.removeWidget(window.listView)
    divider = QSplitter(Qt.Vertical)
    divider.setChildrenCollapsible(False)
    divider.addWidget(window.listView)
    divider.addWidget(notes)
    divider.setStretchFactor(0, 1)
    divider.setStretchFactor(1, 0)
    divider.setSizes([400, notes_label.sizeHint().height() + 4 + 5 * line_height + 20])
    divider.handle(1).setToolTip("Drag to resize thumbnails and group notes")
    window.verticalLayout.addWidget(divider, 1)
    window.verticalLayout.addWidget(window.notes_status)
    window.notes.timer = QTimer(window)
    window.notes.timer.setSingleShot(True)
    window.notes.timer.setInterval(600)
    window.notes.timer.timeout.connect(window.notes.save)
    window.notes_view.textChanged.connect(window.notes.changed)


def build_overlap(window):
    window.overlap_view = QPlainTextEdit()
    window.overlap_view.setReadOnly(True)
    window.overlap_view.textChanged.connect(lambda: window.overlap_view.setExtraSelections([]))
    window.overlap_view.setMaximumHeight(130)
    window.overlap_view.setPlaceholderText("Select a group and calculate cross-channel overlap.")
    window.overlap_button = QPushButton("Calculate cross-channel overlap")
    window.overlap_button.clicked.connect(window.overlap.calculate)
    window.overlap.timer = QTimer(window)
    window.overlap.timer.setInterval(200)
    window.overlap.timer.timeout.connect(window.overlap.poll)
    window.overlap.monitor = QTimer(window)
    window.overlap.monitor.setInterval(3000)
    window.overlap.monitor.timeout.connect(window.overlap.check_visible)


def build_thumbnails(window):
    from PyQt5.QtWidgets import QListView

    window.listView.setFlow(QListView.TopToBottom)
    window.listView.setWrapping(False)
    window.listView.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    window.listView.setResizeMode(QListView.Adjust)
    window.listView.setItemDelegate(WideThumbnailDelegate(window.listView))
    window.mask_status = QLabel("")
    window.mask_status.setWordWrap(True)
    window.mask_status.hide()
    window.verticalLayout.addWidget(window.mask_status)
    window.timeline.timer = QTimer(window)
    window.timeline.timer.setInterval(150)
    window.timeline.timer.timeout.connect(window.timeline.poll)
    window.thumbnail_status = QLabel("Open a sorting to load thumbnails.")
    window.thumbnail_status.setWordWrap(True)
    window.verticalLayout.insertWidget(2, window.thumbnail_status)
    from .recording import RecordingInfo
    for tab in (window.allGroupsTab, window.compareTab, window.rastersTab):
        index = window.tabWidget.indexOf(tab)
        if index >= 0:
            window.tabWidget.removeTab(index)
    window.recording_info = RecordingInfo(window)
    window.tabWidget.addTab(window.recording_info, "Recording Info")
    window.wire_panel = WirePanel(window)
    window.tabWidget.addTab(window.wire_panel, "Wire means & overlap")
    window.individual_events = IndividualEvents(window)
    window.tabWidget.addTab(window.individual_events, "Individual events")
    window.projection_pane = WaveformProjectionPane(window)
    window.tabWidget.addTab(window.projection_pane, "Waveform PCA")
    window.place_fields = PlaceFieldPanel(window)
    window.tabWidget.addTab(window.place_fields, "Place fields")


def build_navigation(window):
    window.setWindowTitle("Combinato · Session Browser")
    toolbar = QToolBar("Session browser", window)
    window.review_toolbar = toolbar
    toolbar.setMovable(False)
    window.addToolBar(Qt.TopToolBarArea, toolbar)
    window.subject_box = QComboBox()
    window.session_box = QComboBox()
    window.segment_box = QComboBox()
    window.version_box = QComboBox()
    window.channel_box = QComboBox()
    metrics = window.version_box.fontMetrics()
    method_width = max(metrics.horizontalAdvance(label) for label in (SI, LR)) + 44
    window.version_box.setMaximumWidth(method_width)
    selectors = [
        ("Subject", window.subject_box, 110),
        ("Recording", window.session_box, 145),
        ("Segment", window.segment_box, 130),
        ("Preprocessing", window.version_box, method_width),
        ("Channel", window.channel_box, 95),
    ]
    if hasattr(window, "inventory") or any(r.get("portable") for r in window.navigation.records):
        window.sorting_box = QComboBox()
        window.sorting_box.setMaximumWidth(150)
        window.sorting_box.setToolTip("Choose a sorting, then click Open. Named runs list only their sorted channels.")
        selectors.insert(-1, ("Sorting", window.sorting_box, 108))
        window.sorting_box.currentIndexChanged.connect(window.navigation.populate_channels)
    for title, box, minimum in selectors:
        box.setMinimumWidth(minimum)
        label = QLabel(f"{title} ")
        if box is window.subject_box:
            label.setContentsMargins(8, 0, 0, 0)
        toolbar.addWidget(label)
        toolbar.addWidget(box)
        toolbar.addSeparator()
    window.polarity_tabs = QTabBar()
    window.polarity_tabs.currentChanged.connect(window.activate_polarity)
    toolbar.addWidget(window.polarity_tabs)
    button = window.open_button = QPushButton("Open")
    button.clicked.connect(window.open_selection)
    toolbar.addWidget(button)
    refresh = QPushButton("Refresh")
    refresh.clicked.connect(window.navigation.refresh_records)
    toolbar.addWidget(refresh)
    summary = window.summary_button = QPushButton("Candidates list")
    summary.clicked.connect(window.navigation.show_recording_summary)
    toolbar.addWidget(summary)
    window.reset_sort_button = QPushButton("Reset sort…")
    window.reset_sort_button.setEnabled(False)
    window.reset_sort_button.setToolTip("Reset classifications and confidence for this session or all available sortings.")
    window.reset_sort_button.clicked.connect(window.curation.reset_sort)
    toolbar.addWidget(window.reset_sort_button)
    # Keep the group selector directly above its classification controls.
    for widget in (
        window.groupComboBox,
        window.artifactRadioButton,
        window.multiRadioButton,
        window.singleRadioButton,
    ):
        window.horizontalLayout.removeWidget(widget)
    group_controls = QVBoxLayout()
    group_controls.setContentsMargins(0, 0, 0, 0)
    group_controls.setSpacing(2)
    group_row = QHBoxLayout()
    group_label = QLabel("Group:")
    group_label.setFixedWidth(group_label.sizeHint().width())
    group_row.addWidget(group_label)
    group_row.addWidget(window.groupComboBox, 1)
    group_controls.addLayout(group_row)
    classification = QHBoxLayout()
    classification.setSpacing(6)
    for button in (window.artifactRadioButton, window.multiRadioButton, window.singleRadioButton):
        classification.addWidget(button)
    group_controls.addLayout(classification)
    confidence = QHBoxLayout()
    confidence.setSpacing(6)
    confidence.addWidget(QLabel("Confidence:"))
    window.confidence_buttons = QButtonGroup(window)
    window.confidence_options = {}
    for value, label in (("high", "High"), ("low", "Low")):
        button = QRadioButton(label)
        button.setProperty("confidence", value)
        button.setEnabled(False)
        window.confidence_buttons.addButton(button)
        window.confidence_options[value] = button
        confidence.addWidget(button)
    window.confidence_options["low"].setChecked(True)
    window.confidence_buttons.buttonClicked.connect(window.notes.changed)
    group_controls.addLayout(confidence)
    window.horizontalLayout.insertLayout(0, group_controls)
    candidate_navigation = QGridLayout()
    candidate_navigation.setSpacing(3)
    candidate_navigation.setContentsMargins(8, 0, 0, 0)
    window.prev_local_group = QPushButton("Prev group")
    window.next_local_group = QPushButton("Next group")
    window.prev_local_group.setToolTip(
        "Previous group across channels and polarities in this recording selection, including artifacts and unassigned."
    )
    window.next_local_group.setToolTip(
        "Next group across channels and polarities in this recording selection, including artifacts and unassigned."
    )
    window.prev_local_group.clicked.connect(lambda: window.navigation.move_local_group(-1))
    window.next_local_group.clicked.connect(lambda: window.navigation.move_local_group(1))
    window.previous_group = QPushButton("Prev candidate")
    window.previous_group.clicked.connect(window.navigation.open_previous_summary_group)
    window.next_group = QPushButton("Next candidate")
    window.next_group.clicked.connect(window.navigation.open_next_summary_group)
    for button, key in ((window.previous_group, "⌥⌘←"), (window.next_group, "⌥⌘→")):
        button.setToolTip(
            f"{key} · Navigate populated multi-unit and single-unit groups across channels and polarities in this recording selection."
        )
    candidate_navigation.addWidget(window.prev_local_group, 0, 0)
    candidate_navigation.addWidget(window.next_local_group, 0, 1)
    candidate_navigation.addWidget(window.previous_group, 1, 0)
    candidate_navigation.addWidget(window.next_group, 1, 1)
    window.horizontalLayout.insertLayout(1, candidate_navigation)
    window.subject_box.currentIndexChanged.connect(window.navigation.populate_sessions)
    window.session_box.currentIndexChanged.connect(window.navigation.populate_segments)
    window.segment_box.currentIndexChanged.connect(window.navigation.populate_versions)
    window.version_box.currentIndexChanged.connect(window.navigation.populate_sortings)
