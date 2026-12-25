#!/usr/bin/env python3
"""Dedicated Matplotlib desktop GUI for solving and inspecting N-Queens equivalence classes."""

from __future__ import annotations

import math
import textwrap
import threading
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import KeyEvent, MouseEvent
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

from display import format_duration
from solvers import (
    ALL_SOLUTIONS_SOLVERS,
    SOLVERS,
    AllSolutionsResult,
    EquivalenceClass,
    SolveResult,
    equivalence_class_of,
    run_all_fundamental_solutions,
    run_solver,
    validate_solution,
)

SOLVER_NAMES: tuple[str, ...] = tuple(SOLVERS.keys())

SOLVER_LABELS: dict[str, str] = {
    "backtracking": "Bitmask Backtracking (all & single)",
    "cpsat": "OR-Tools CP-SAT (all & single)",
    "min-conflicts": "Min-Conflicts (single only)",
    "explicit": "Explicit O(n) (single only)",
}

TABS_PER_PAGE = 20
DEFAULT_MAX_CLASSES = 500

# Visual palette
FIG_BG = "#F4F5F7"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#CBD5E1"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"
ACCENT = "#2563EB"
ACCENT_HOVER = "#1D4ED8"
BTN_BG = "#E2E8F0"
BTN_HOVER = "#CBD5E1"
BTN_DISABLED_BG = "#F1F5F9"
BTN_DISABLED_FG = "#94A3B8"
STATUS_VALID = "#15803D"
STATUS_INVALID = "#B91C1C"
STATUS_WARN = "#B45309"

LIGHT_SQUARE = "#F0D9B5"
DARK_SQUARE = "#B58863"
LIGHT_ATTACK = "#F6E2A1"
DARK_ATTACK = "#D4A359"
SELECTED_SQUARE = "#E06C75"
QUEEN_LIGHT_BG = "#1E1E2E"
QUEEN_DARK_BG = "#FFF8E7"
BOARD_BG = "#2B2B2B"
LABEL_FG = "#D8DEE9"
TAB_ACTIVE_BG = "#2563EB"
TAB_INACTIVE_BG = "#E2E8F0"

_RGB_LIGHT = np.array(to_rgb(LIGHT_SQUARE), dtype=float)
_RGB_DARK = np.array(to_rgb(DARK_SQUARE), dtype=float)
_RGB_LIGHT_ATK = np.array(to_rgb(LIGHT_ATTACK), dtype=float)
_RGB_DARK_ATK = np.array(to_rgb(DARK_ATTACK), dtype=float)
_RGB_SELECTED = np.array(to_rgb(SELECTED_SQUARE), dtype=float)

_NON_INTERACTIVE_BACKENDS = frozenset(
    {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
)


def compute_attacked_squares(n: int, row: int, col: int) -> set[tuple[int, int]]:
    """Return all squares attacked by a queen at ``(row, col)`` (excluding itself)."""
    attacked: set[tuple[int, int]] = set()
    for i in range(n):
        if i != col:
            attacked.add((row, i))
        if i != row:
            attacked.add((i, col))
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = row + dr * (i + 1), col + dc * (i + 1)
            if 0 <= nr < n and 0 <= nc < n:
                attacked.add((nr, nc))
    return attacked


def compute_page_slice(
    total_items: int, page: int, per_page: int = TABS_PER_PAGE
) -> tuple[int, int, int]:
    """Return ``(start_idx, end_idx, total_pages)`` for 0-based ``page``."""
    if total_items <= 0:
        return 0, 0, 1
    total_pages = max(1, math.ceil(total_items / per_page))
    clamped_page = max(0, min(page, total_pages - 1))
    start = clamped_page * per_page
    end = min(total_items, start + per_page)
    return start, end, total_pages


def _is_interactive_backend() -> bool:
    return matplotlib.get_backend().lower() not in _NON_INTERACTIVE_BACKENDS


def _style_card_axes(ax: Axes, title: str = "") -> None:
    ax.set_facecolor(CARD_BG)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(CARD_BORDER)
        spine.set_linewidth(1.0)
    if title:
        ax.text(
            0.035,
            0.94,
            title,
            transform=ax.transAxes,
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="top",
            ha="left",
        )


def _set_button_state(
    btn: Button,
    *,
    enabled: bool,
    primary: bool = False,
) -> None:
    btn.set_active(enabled)
    if enabled:
        bg = ACCENT if primary else BTN_BG
        hover = ACCENT_HOVER if primary else BTN_HOVER
        fg = "#FFFFFF" if primary else TEXT_PRIMARY
    else:
        bg = BTN_DISABLED_BG
        hover = BTN_DISABLED_BG
        fg = BTN_DISABLED_FG
    btn.color = bg
    btn.hovercolor = hover
    btn.ax.set_facecolor(bg)
    btn.label.set_color(fg)


class NQueensGUI:
    """Interactive Matplotlib window showing one tab per D4 equivalence class."""

    def __init__(
        self,
        *,
        initial_n: int = 8,
        initial_solver: str = "backtracking",
        auto_solve: bool = True,
        use_background_thread: bool | None = None,
    ) -> None:
        self._current_n: int = initial_n
        self._solver_name: str = (
            initial_solver if initial_solver in SOLVERS else "backtracking"
        )
        self._max_classes_text: str = str(DEFAULT_MAX_CLASSES)
        self._show_coords: bool = True

        self._classes: list[EquivalenceClass] = []
        self._current_page: int = 0
        self._active_global_idx: int = 0
        self._tab_bounds: list[tuple[float, float, int]] = []
        self._selected_queen: tuple[int, int] | None = None
        self._empty_message: str = ""

        self._comparison_rows: list[tuple[str, str, str]] = []
        self._comparison_results: dict[str, SolveResult] = {}
        self._comparison_row_bounds: list[tuple[float, float, str]] = []
        self._selected_comp_solver: str | None = None

        self._status_text: str = "Ready"
        self._status_color: str = TEXT_PRIMARY
        self._unique_text: str = "—"
        self._total_text: str = "—"
        self._orbit_text: str = "—"
        self._time_text: str = "—"
        self._coords_text: str = "Click 'Find All Unique' to enumerate equivalence classes."

        self._busy: bool = False
        self._cancel_event: threading.Event | None = None
        self._min_conflicts_run: int = 0
        self._use_background_thread: bool = (
            _is_interactive_backend()
            if use_background_thread is None
            else use_background_thread
        )
        self._pending_lock = threading.Lock()
        self._pending_payload: tuple[str, Any] | None = None
        self._poll_timer: Any | None = None

        self._build_figure(initial_n=initial_n)
        self._connect_events()

        if auto_solve:
            # Solve synchronously on startup so the initial window opens populated.
            self._run_find_all_sync()
        else:
            self._render_all()

    def _build_figure(self, *, initial_n: int) -> None:
        self.fig: Figure = plt.figure(figsize=(12.6, 7.8), dpi=100, facecolor=FIG_BG)
        manager = self.fig.canvas.manager
        if manager is not None:
            manager.set_window_title("N-Queens Problem Solver — Fundamental Solutions")

        # --- Left pane: navigation bar ---
        self.prev_sol_btn = Button(
            self.fig.add_axes([0.025, 0.930, 0.070, 0.040]),
            "◀ Prev",
            color=BTN_BG,
            hovercolor=BTN_HOVER,
        )
        self.prev_sol_btn.label.set_fontsize(9)
        self.prev_sol_btn.on_clicked(lambda _e: self._step_solution(-1))

        self.next_sol_btn = Button(
            self.fig.add_axes([0.101, 0.930, 0.070, 0.040]),
            "Next ▶",
            color=BTN_BG,
            hovercolor=BTN_HOVER,
        )
        self.next_sol_btn.label.set_fontsize(9)
        self.next_sol_btn.on_clicked(lambda _e: self._step_solution(1))

        self.banner_ax = self.fig.add_axes([0.178, 0.930, 0.295, 0.040])
        self.banner_ax.set_facecolor(FIG_BG)
        self.banner_ax.axis("off")
        self.banner_text = self.banner_ax.text(
            0.0,
            0.5,
            "Ready — click 'Find All Unique' to enumerate equivalence classes.",
            transform=self.banner_ax.transAxes,
            fontsize=10,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="center",
            ha="left",
        )

        # Pagination controls (shown only when total_pages > 1)
        self.prev_page_ax = self.fig.add_axes([0.478, 0.930, 0.056, 0.040])
        self.prev_page_btn = Button(
            self.prev_page_ax, "⟪ Page", color=BTN_BG, hovercolor=BTN_HOVER
        )
        self.prev_page_btn.label.set_fontsize(8.5)
        self.prev_page_btn.on_clicked(lambda _e: self._change_page(-1))

        self.page_label_ax = self.fig.add_axes([0.537, 0.930, 0.054, 0.040])
        self.page_label_ax.set_facecolor(FIG_BG)
        self.page_label_ax.axis("off")
        self.page_label_text = self.page_label_ax.text(
            0.5,
            0.5,
            "Page 1/1",
            transform=self.page_label_ax.transAxes,
            fontsize=8.5,
            color=TEXT_MUTED,
            va="center",
            ha="center",
        )

        self.next_page_ax = self.fig.add_axes([0.594, 0.930, 0.056, 0.040])
        self.next_page_btn = Button(
            self.next_page_ax, "Page ⟫", color=BTN_BG, hovercolor=BTN_HOVER
        )
        self.next_page_btn.label.set_fontsize(8.5)
        self.next_page_btn.on_clicked(lambda _e: self._change_page(1))

        # --- Left pane: equivalence-class tab strip ---
        self.tabs_ax = self.fig.add_axes([0.025, 0.874, 0.625, 0.046])
        self.tabs_ax.set_facecolor(FIG_BG)
        self.tabs_ax.set_xlim(0.0, 1.0)
        self.tabs_ax.set_ylim(0.0, 1.0)
        self.tabs_ax.axis("off")

        # --- Left pane: dark board container + interactive chessboard axes ---
        self.board_frame_ax = self.fig.add_axes([0.025, 0.062, 0.625, 0.806])
        self.board_frame_ax.set_facecolor(BOARD_BG)
        self.board_frame_ax.set_xticks([])
        self.board_frame_ax.set_yticks([])
        for spine in self.board_frame_ax.spines.values():
            spine.set_edgecolor("#1F2937")
            spine.set_linewidth(1.2)

        self.board_ax = self.fig.add_axes([0.058, 0.092, 0.559, 0.742])
        self.board_ax.set_facecolor(BOARD_BG)
        self.board_ax.set_aspect("equal", adjustable="box")

        # Bottom tip bar
        self.hint_ax = self.fig.add_axes([0.025, 0.014, 0.625, 0.036])
        self.hint_ax.set_facecolor(FIG_BG)
        self.hint_ax.axis("off")
        self.hint_ax.text(
            0.0,
            0.5,
            "Tip: One tab per D4 equivalence class (rotations & reflections deduplicated). "
            "Click a queen to highlight attacks • Use ← / → keys to step.",
            transform=self.hint_ax.transAxes,
            fontsize=8.5,
            color=TEXT_MUTED,
            va="center",
            ha="left",
        )

        # --- Right sidebar: 1. Configuration card ---
        self.config_card_ax = self.fig.add_axes([0.668, 0.548, 0.310, 0.422])
        _style_card_axes(self.config_card_ax, "Configuration")

        self.config_card_ax.text(
            0.04, 0.84, "Board size (n):", fontsize=9, color=TEXT_PRIMARY, va="center"
        )
        self.config_card_ax.text(
            0.04, 0.73, "Max classes:", fontsize=9, color=TEXT_PRIMARY, va="center"
        )
        self.config_card_ax.text(
            0.39,
            0.665,
            "0 = unlimited (careful for n > 12)",
            fontsize=7.5,
            color=TEXT_MUTED,
            va="center",
        )
        self.config_card_ax.text(
            0.04, 0.59, "Solver:", fontsize=9, color=TEXT_PRIMARY, va="top"
        )
        self.solver_desc_text = self.config_card_ax.text(
            0.04,
            0.345,
            SOLVER_LABELS[self._solver_name],
            fontsize=8,
            color=TEXT_MUTED,
            va="center",
        )

        n_box_ax = self.fig.add_axes([0.788, 0.885, 0.175, 0.033])
        self.n_textbox = TextBox(
            n_box_ax, "", initial=str(initial_n), color="#F8FAFC", hovercolor="#EFF6FF"
        )
        self.n_textbox.on_submit(lambda _txt: self._on_find_all())

        max_box_ax = self.fig.add_axes([0.788, 0.840, 0.175, 0.033])
        self.max_classes_textbox = TextBox(
            max_box_ax,
            "",
            initial=self._max_classes_text,
            color="#F8FAFC",
            hovercolor="#EFF6FF",
        )
        self.max_classes_textbox.on_submit(lambda _txt: self._on_find_all())

        radio_ax = self.fig.add_axes([0.730, 0.708, 0.236, 0.106])
        radio_ax.set_facecolor(CARD_BG)
        for spine in radio_ax.spines.values():
            spine.set_visible(False)
        active_solver_idx = SOLVER_NAMES.index(self._solver_name)
        self.solver_radio = RadioButtons(
            radio_ax,
            SOLVER_NAMES,
            active=active_solver_idx,
            activecolor=ACCENT,
        )
        for lbl in self.solver_radio.labels:
            lbl.set_fontsize(8.5)
            lbl.set_color(TEXT_PRIMARY)
        self.solver_radio.on_clicked(self._on_solver_selected)

        check_ax = self.fig.add_axes([0.678, 0.646, 0.285, 0.038])
        check_ax.set_facecolor(CARD_BG)
        for spine in check_ax.spines.values():
            spine.set_visible(False)
        self.coords_check = CheckButtons(
            check_ax,
            ["Show axis labels"],
            [self._show_coords],
        )
        for lbl in self.coords_check.labels:
            lbl.set_fontsize(8.5)
            lbl.set_color(TEXT_PRIMARY)
        self.coords_check.on_clicked(self._on_toggle_coords)

        self.find_all_btn = Button(
            self.fig.add_axes([0.680, 0.602, 0.138, 0.036]),
            "Find All Unique",
            color=ACCENT,
            hovercolor=ACCENT_HOVER,
        )
        self.find_all_btn.label.set_fontsize(8.8)
        self.find_all_btn.label.set_fontweight("bold")
        self.find_all_btn.on_clicked(lambda _e: self._on_find_all())

        self.solve_one_btn = Button(
            self.fig.add_axes([0.828, 0.602, 0.138, 0.036]),
            "Find One",
            color=BTN_BG,
            hovercolor=BTN_HOVER,
        )
        self.solve_one_btn.label.set_fontsize(8.8)
        self.solve_one_btn.on_clicked(lambda _e: self._on_solve_one())

        self.compare_btn = Button(
            self.fig.add_axes([0.680, 0.558, 0.138, 0.036]),
            "Compare Solvers",
            color=BTN_BG,
            hovercolor=BTN_HOVER,
        )
        self.compare_btn.label.set_fontsize(8.8)
        self.compare_btn.on_clicked(lambda _e: self._on_compare_all())

        self.cancel_btn = Button(
            self.fig.add_axes([0.828, 0.558, 0.138, 0.036]),
            "Cancel",
            color=BTN_DISABLED_BG,
            hovercolor=BTN_DISABLED_BG,
        )
        self.cancel_btn.label.set_fontsize(8.8)
        self.cancel_btn.on_clicked(lambda _e: self._on_cancel())

        # --- Right sidebar: 2. Summary card ---
        self.summary_ax = self.fig.add_axes([0.668, 0.366, 0.310, 0.170])
        _style_card_axes(self.summary_ax, "Summary")

        # --- Right sidebar: 3. Solver comparison card ---
        self.comp_ax = self.fig.add_axes([0.668, 0.190, 0.310, 0.164])
        _style_card_axes(self.comp_ax, "Solver Comparison (Single)")

        # --- Right sidebar: 4. Active tab coordinates card ---
        self.coords_ax = self.fig.add_axes([0.668, 0.016, 0.310, 0.162])
        _style_card_axes(self.coords_ax, "Active Tab Coordinates (row, col)")

        self._update_button_states()

    def _connect_events(self) -> None:
        self.fig.canvas.mpl_connect("button_press_event", self._on_mouse_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.fig.canvas.mpl_connect("resize_event", self._on_resize)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

    def _on_close(self, _event: Any) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._poll_timer is not None:
            self._poll_timer.stop()
            self._poll_timer = None

    def _on_resize(self, _event: Any) -> None:
        self._render_board()
        self.fig.canvas.draw_idle()

    def _on_solver_selected(self, label: str | None) -> None:
        if not label or label not in SOLVERS:
            return
        self._solver_name = label
        self.solver_desc_text.set_text(SOLVER_LABELS.get(label, ""))
        self.fig.canvas.draw_idle()

    def _on_toggle_coords(self, _label: str | None) -> None:
        self._show_coords = bool(self.coords_check.get_status()[0])
        self._render_board()
        self.fig.canvas.draw_idle()

    def _on_key_press(self, event: KeyEvent) -> None:
        if getattr(self.n_textbox, "capturekeystrokes", False) or getattr(
            self.max_classes_textbox, "capturekeystrokes", False
        ):
            return
        if event.key == "left":
            self._step_solution(-1)
        elif event.key == "right":
            self._step_solution(1)
        elif event.key == "pageup":
            self._change_page(-1)
        elif event.key == "pagedown":
            self._change_page(1)

    def _on_mouse_click(self, event: MouseEvent) -> None:
        if event.button != 1 or event.inaxes is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return

        if event.inaxes is self.board_ax:
            self._handle_board_click(event.xdata, event.ydata)
        elif event.inaxes is self.tabs_ax:
            self._handle_tab_click(event.xdata)
        elif event.inaxes is self.comp_ax:
            self._handle_comparison_click(event.ydata)

    def _handle_board_click(self, xdata: float, ydata: float) -> None:
        if not self._classes or self._current_n > 80:
            return
        solution = self._classes[self._active_global_idx].representative
        col = int(math.floor(xdata + 0.5))
        row = int(math.floor(ydata + 0.5))
        if 0 <= row < self._current_n and 0 <= col < self._current_n and solution[row] == col:
            if self._selected_queen == (row, col):
                self._selected_queen = None
            else:
                self._selected_queen = (row, col)
            self._render_board()
            self.fig.canvas.draw_idle()
        elif self._selected_queen is not None:
            self._selected_queen = None
            self._render_board()
            self.fig.canvas.draw_idle()

    def _handle_tab_click(self, xdata: float) -> None:
        for x0, x1, global_idx in self._tab_bounds:
            if x0 <= xdata <= x1:
                if global_idx != self._active_global_idx:
                    self._select_class(global_idx)
                return

    def _handle_comparison_click(self, ydata: float) -> None:
        for y0, y1, solver_name in self._comparison_row_bounds:
            if y0 <= ydata <= y1 and solver_name in self._comparison_results:
                self._selected_comp_solver = solver_name
                self._display_single_result(self._comparison_results[solver_name])
                return

    # --- Parsing & validation ---

    def _parse_n(self) -> int | None:
        raw = self.n_textbox.text.strip()
        try:
            n = int(raw)
        except ValueError:
            self._set_status(f"Invalid n: '{raw}' is not an integer", STATUS_INVALID)
            return None
        if n < 1:
            self._set_status("Board size n must be >= 1", STATUS_INVALID)
            return None
        return n

    def _parse_max_classes(self) -> int | None:
        raw = self.max_classes_textbox.text.strip()
        try:
            limit = int(raw)
        except ValueError:
            self._set_status(f"Invalid max classes: '{raw}'", STATUS_INVALID)
            return -1
        if limit < 0:
            self._set_status("Max classes must be >= 0 (0 = unlimited)", STATUS_INVALID)
            return -1
        return None if limit == 0 else limit

    def _set_status(self, message: str, color: str = TEXT_PRIMARY) -> None:
        self._status_text = message
        self._status_color = color
        self._render_summary()
        self.fig.canvas.draw_idle()

    def _update_button_states(self) -> None:
        _set_button_state(self.find_all_btn, enabled=not self._busy, primary=True)
        _set_button_state(self.solve_one_btn, enabled=not self._busy)
        _set_button_state(self.compare_btn, enabled=not self._busy)
        _set_button_state(
            self.cancel_btn,
            enabled=self._busy and self._cancel_event is not None,
        )

        total = len(self._classes)
        has_classes = total > 0 and not self._busy
        _set_button_state(
            self.prev_sol_btn,
            enabled=has_classes and self._active_global_idx > 0,
        )
        _set_button_state(
            self.next_sol_btn,
            enabled=has_classes and self._active_global_idx < total - 1,
        )

        _, _, total_pages = compute_page_slice(total, self._current_page, TABS_PER_PAGE)
        show_pages = total_pages > 1
        self.prev_page_ax.set_visible(show_pages)
        self.page_label_ax.set_visible(show_pages)
        self.next_page_ax.set_visible(show_pages)
        if show_pages:
            self.page_label_text.set_text(
                f"Page {self._current_page + 1}/{total_pages}"
            )
            _set_button_state(
                self.prev_page_btn,
                enabled=not self._busy and self._current_page > 0,
            )
            _set_button_state(
                self.next_page_btn,
                enabled=not self._busy and self._current_page < total_pages - 1,
            )

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = busy
        if busy and message:
            self._status_text = message
            self._status_color = TEXT_MUTED
        self._update_button_states()
        self._render_summary()
        self.fig.canvas.draw_idle()

    # --- Background worker polling (main-thread safe for all Matplotlib backends) ---

    def _start_worker(self, kind: str, target: Any) -> None:
        if not self._use_background_thread:
            payload = target()
            self._dispatch_payload(kind, payload)
            return

        with self._pending_lock:
            self._pending_payload = None

        def worker() -> None:
            result = target()
            with self._pending_lock:
                self._pending_payload = (kind, result)

        threading.Thread(target=worker, daemon=True).start()

        if self._poll_timer is None:
            self._poll_timer = self.fig.canvas.new_timer(interval=50)
            self._poll_timer.add_callback(self._poll_worker)
        self._poll_timer.start()

    def _poll_worker(self) -> None:
        with self._pending_lock:
            payload = self._pending_payload
            self._pending_payload = None

        if payload is None:
            return

        if self._poll_timer is not None:
            self._poll_timer.stop()

        kind, data = payload
        self._dispatch_payload(kind, data)

    def _dispatch_payload(self, kind: str, data: Any) -> None:
        if kind == "all":
            self._handle_all_complete(data)
        elif kind == "single":
            self._handle_single_complete(data)
        elif kind == "compare":
            results, skipped = data
            self._handle_compare_complete(results, skipped)

    # --- Actions ---

    def _on_cancel(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._set_status("Cancelling...", STATUS_WARN)

    def _run_find_all_sync(self) -> None:
        n = self._parse_n()
        if n is None:
            return
        max_classes = self._parse_max_classes()
        if max_classes == -1:
            return
        solver_name = (
            self._solver_name
            if self._solver_name in ALL_SOLUTIONS_SOLVERS
            else "backtracking"
        )
        result = run_all_fundamental_solutions(
            n, solver=solver_name, max_classes=max_classes
        )
        self._handle_all_complete(result)

    def _on_find_all(self) -> None:
        if self._busy:
            return
        n = self._parse_n()
        if n is None:
            return
        max_classes = self._parse_max_classes()
        if max_classes == -1:
            return

        solver_name = (
            self._solver_name
            if self._solver_name in ALL_SOLUTIONS_SOLVERS
            else "backtracking"
        )
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        self._set_busy(True, f"Finding classes for n={n} ({solver_name})...")
        self._start_worker(
            "all",
            lambda: run_all_fundamental_solutions(
                n,
                solver=solver_name,
                max_classes=max_classes,
                cancel_event=cancel_event,
            ),
        )

    def _handle_all_complete(self, result: AllSolutionsResult) -> None:
        self._cancel_event = None
        self._busy = False
        self._current_n = result.n
        self._classes = result.classes
        self._current_page = 0
        self._active_global_idx = 0
        self._selected_queen = None
        self._selected_comp_solver = None

        self._time_text = f"{result.solver} • {format_duration(result.elapsed_seconds)}"

        if not result.classes:
            self._status_text = f"No solution exists for n = {result.n}"
            self._status_color = STATUS_WARN
            self._unique_text = "0"
            self._total_text = "0"
            self._orbit_text = "—"
            self._empty_message = (
                f"No solution exists for n = {result.n}\n"
                "(N-Queens is unsolvable for n = 2 and n = 3)"
            )
            self._coords_text = "No valid placement exists."
            self._render_all()
            return

        if result.cancelled:
            self._status_text = "Cancelled (partial results)"
            self._status_color = STATUS_WARN
        elif result.truncated:
            self._status_text = f"Capped at {result.fundamental_count} classes"
            self._status_color = STATUS_WARN
        else:
            self._status_text = "All equivalence classes found"
            self._status_color = STATUS_VALID

        suffix = "+" if (result.truncated or result.cancelled) else ""
        self._unique_text = f"{result.fundamental_count}{suffix}"
        self._total_text = f"{result.total_solutions}{suffix}"
        self._empty_message = ""
        self._select_class(0)

    def _on_solve_one(self) -> None:
        if self._busy:
            return
        n = self._parse_n()
        if n is None:
            return

        solver_name = self._solver_name
        seed = None
        if solver_name == "min-conflicts":
            self._min_conflicts_run += 1
            seed = self._min_conflicts_run

        self._cancel_event = None
        self._set_busy(True, f"Solving n={n} with {solver_name}...")
        self._start_worker(
            "single",
            lambda: run_solver(solver_name, n, seed=seed),
        )

    def _handle_single_complete(self, result: SolveResult) -> None:
        self._busy = False
        self._selected_comp_solver = None
        self._display_single_result(result)

    def _display_single_result(self, result: SolveResult) -> None:
        self._current_n = result.n
        self._selected_queen = None
        self._time_text = f"{result.solver} • {format_duration(result.elapsed_seconds)}"

        if result.solution is None:
            self._classes = []
            self._status_text = f"No solution exists for n = {result.n}"
            self._status_color = STATUS_WARN
            self._unique_text = "0"
            self._total_text = "0"
            self._orbit_text = "—"
            self._empty_message = f"No solution exists for n = {result.n}"
            self._coords_text = "No valid placement exists."
            self._render_all()
            return

        eq = equivalence_class_of(result.solution)
        self._classes = [
            EquivalenceClass(representative=result.solution, orbit_size=eq.orbit_size)
        ]
        self._current_page = 0
        self._active_global_idx = 0

        if result.valid:
            self._status_text = f"Single solution verified ({result.n} queens)"
            self._status_color = STATUS_VALID
        else:
            self._status_text = "Invalid solution"
            self._status_color = STATUS_INVALID

        self._unique_text = "1 (single mode)"
        self._total_text = f"≥ {eq.orbit_size} (this class)"
        self._empty_message = ""
        self._select_class(0)

    def _on_compare_all(self) -> None:
        if self._busy:
            return
        n = self._parse_n()
        if n is None:
            return

        self._cancel_event = None
        self._set_busy(True, f"Comparing solvers for n={n}...")

        def compare_worker() -> tuple[list[SolveResult], list[str]]:
            results: list[SolveResult] = []
            skipped: list[str] = []
            for solver_name in SOLVERS:
                if solver_name == "backtracking" and n > 32:
                    skipped.append(solver_name)
                    continue
                results.append(run_solver(solver_name, n))
            return results, skipped

        self._start_worker("compare", compare_worker)

    def _handle_compare_complete(
        self, results: list[SolveResult], skipped: list[str]
    ) -> None:
        self._busy = False
        self._comparison_results.clear()
        self._comparison_rows.clear()

        for res in results:
            self._comparison_results[res.solver] = res
            status = (
                "Valid"
                if res.valid
                else ("No sol" if res.solution is None else "Invalid")
            )
            self._comparison_rows.append(
                (res.solver, status, format_duration(res.elapsed_seconds))
            )
        for name in skipped:
            self._comparison_rows.append((name, "Skipped (>32)", "—"))

        if results:
            preferred = next(
                (r for r in results if r.solver == self._solver_name),
                results[0],
            )
            self._selected_comp_solver = preferred.solver
            self._display_single_result(preferred)
        else:
            self._render_all()

    # --- Navigation ---

    def _select_class(self, global_idx: int) -> None:
        total = len(self._classes)
        if total == 0:
            self._render_all()
            return

        global_idx = max(0, min(global_idx, total - 1))
        self._active_global_idx = global_idx
        self._current_page = global_idx // TABS_PER_PAGE
        self._selected_queen = None

        eq = self._classes[global_idx]
        self._orbit_text = f"{eq.orbit_size} symmetric board(s)"

        coords = [f"({r}, {c})" for r, c in enumerate(eq.representative)]
        if len(coords) > 24:
            coords_str = ", ".join(coords[:24]) + f", ... ({len(coords)} total)"
            vec_str = str(eq.representative[:24])[:-1] + ", ...]"
        else:
            coords_str = ", ".join(coords)
            vec_str = str(eq.representative)

        self._coords_text = (
            f"Class #{global_idx + 1} (orbit size {eq.orbit_size}):\n"
            f"Positions: {coords_str}\n"
            f"Vector: {vec_str}"
        )
        self._render_all()

    def _step_solution(self, delta: int) -> None:
        if not self._classes or self._busy:
            return
        target = max(0, min(len(self._classes) - 1, self._active_global_idx + delta))
        if target != self._active_global_idx:
            self._select_class(target)

    def _change_page(self, delta: int) -> None:
        if not self._classes or self._busy:
            return
        total_pages = max(1, math.ceil(len(self._classes) / TABS_PER_PAGE))
        new_page = max(0, min(total_pages - 1, self._current_page + delta))
        if new_page != self._current_page:
            self._select_class(new_page * TABS_PER_PAGE)

    # --- Rendering ---

    def _render_all(self) -> None:
        self._update_button_states()
        self._render_banner()
        self._render_tabs()
        self._render_board()
        self._render_summary()
        self._render_comparison()
        self._render_coords()
        self.fig.canvas.draw_idle()

    def _render_banner(self) -> None:
        total = len(self._classes)
        if total == 0:
            self.banner_text.set_text(f"No solutions for n = {self._current_n}")
            return
        eq = self._classes[self._active_global_idx]
        badge = "Valid" if validate_solution(self._current_n, eq.representative) else "Invalid"
        self.banner_text.set_text(
            f"n = {self._current_n}  •  Class #{self._active_global_idx + 1} of {total}  •  "
            f"Orbit: {eq.orbit_size}  •  {badge}"
        )

    def _render_tabs(self) -> None:
        ax = self.tabs_ax
        ax.cla()
        ax.set_facecolor(FIG_BG)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")
        self._tab_bounds.clear()

        total = len(self._classes)
        if total == 0:
            patch = FancyBboxPatch(
                (0.0, 0.08),
                0.18,
                0.82,
                boxstyle="round,pad=0.0,rounding_size=0.015",
                facecolor=TAB_INACTIVE_BG,
                edgecolor=CARD_BORDER,
                linewidth=0.9,
            )
            ax.add_patch(patch)
            ax.text(
                0.09,
                0.49,
                "No Solution",
                fontsize=8.5,
                color=TEXT_MUTED,
                ha="center",
                va="center",
            )
            return

        start, end, _ = compute_page_slice(total, self._current_page, TABS_PER_PAGE)
        count = end - start
        gap = 0.005
        max_tab_w = 0.092
        tab_w = min(max_tab_w, (1.0 - gap * max(0, count - 1)) / max(1, count))
        font_size = 8.5 if count <= 14 else 7.5

        for offset, global_idx in enumerate(range(start, end)):
            x0 = offset * (tab_w + gap)
            x1 = x0 + tab_w
            is_active = global_idx == self._active_global_idx
            face = TAB_ACTIVE_BG if is_active else TAB_INACTIVE_BG
            edge = ACCENT_HOVER if is_active else CARD_BORDER
            fg = "#FFFFFF" if is_active else TEXT_PRIMARY

            patch = FancyBboxPatch(
                (x0, 0.06 if is_active else 0.12),
                tab_w,
                0.88 if is_active else 0.78,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.0,
            )
            ax.add_patch(patch)
            ax.text(
                (x0 + x1) / 2,
                0.50,
                f"#{global_idx + 1}",
                fontsize=font_size,
                fontweight="bold" if is_active else "normal",
                color=fg,
                ha="center",
                va="center",
            )
            self._tab_bounds.append((x0, x1, global_idx))

    def _render_board(self) -> None:
        ax = self.board_ax
        ax.cla()
        ax.set_facecolor(BOARD_BG)
        ax.set_aspect("equal", adjustable="box")

        if not self._classes:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                self._empty_message or f"No solution exists for n = {self._current_n}",
                color="#F0B429",
                fontsize=13,
                fontweight="bold",
                ha="center",
                va="center",
            )
            return

        n = self._current_n
        solution = self._classes[self._active_global_idx].representative

        if n > 80:
            ax.add_patch(
                Rectangle(
                    (-0.5, -0.5),
                    n,
                    n,
                    facecolor=LIGHT_SQUARE,
                    edgecolor="#555555",
                    linewidth=1.0,
                )
            )
            rows = np.arange(n)
            cols = np.array(solution)
            marker_size = max(2.0, min(28.0, (220.0 / n) ** 2))
            ax.scatter(cols, rows, s=marker_size, c="#B42318", edgecolors="none", zorder=3)
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#555555")
            return

        # Build (n, n, 3) chessboard RGB image
        rows_idx, cols_idx = np.indices((n, n))
        is_light = (rows_idx + cols_idx) % 2 == 0
        board_rgb = np.where(is_light[..., None], _RGB_LIGHT, _RGB_DARK)

        if self._selected_queen is not None:
            sr, sc = self._selected_queen
            attacked = compute_attacked_squares(n, sr, sc)
            for ar, ac in attacked:
                board_rgb[ar, ac] = _RGB_LIGHT_ATK if is_light[ar, ac] else _RGB_DARK_ATK
            board_rgb[sr, sc] = _RGB_SELECTED

        ax.imshow(
            board_rgb,
            origin="upper",
            interpolation="nearest",
            extent=(-0.5, n - 0.5, n - 0.5, -0.5),
            zorder=1,
        )
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)

        if n <= 32:
            ax.set_xticks(np.arange(-0.5, n, 1.0), minor=True)
            ax.set_yticks(np.arange(-0.5, n, 1.0), minor=True)
            ax.grid(which="minor", color="#7A5B3E", linestyle="-", linewidth=0.75, zorder=2)
            ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)

        # Estimate cell size in points for crisp queen sizing
        bbox = ax.get_window_extent()
        cell_px = min(bbox.width, bbox.height) / max(1, n)
        cell_pts = cell_px * 72.0 / self.fig.dpi

        if cell_pts >= 12.0:
            queen_fs = max(8.0, min(42.0, cell_pts * 0.62))
            for row, col in enumerate(solution):
                fg = (
                    "#FFFFFF"
                    if self._selected_queen == (row, col)
                    else (QUEEN_LIGHT_BG if is_light[row, col] else QUEEN_DARK_BG)
                )
                ax.text(
                    col,
                    row,
                    "♛",
                    color=fg,
                    fontsize=queen_fs,
                    fontfamily="DejaVu Sans",
                    ha="center",
                    va="center",
                    zorder=4,
                )
        else:
            rows = np.arange(n)
            cols = np.array(solution)
            marker_size = max(10.0, (cell_pts * 0.65) ** 2)
            ax.scatter(
                cols,
                rows,
                s=marker_size,
                c="#B42318",
                edgecolors="#FFFFFF",
                linewidths=0.6,
                zorder=4,
            )

        show_labels = self._show_coords and n <= 40
        if show_labels:
            ticks = list(range(n))
            label_fs = max(6.5, min(9.5, cell_pts * 0.30))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.xaxis.tick_top()
            ax.tick_params(
                axis="both",
                which="major",
                colors=LABEL_FG,
                labelsize=label_fs,
                length=0,
                pad=4,
            )
        else:
            ax.set_xticks([])
            ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_edgecolor("#7A5B3E")
            spine.set_linewidth(1.0)

    def _render_summary(self) -> None:
        ax = self.summary_ax
        ax.cla()
        _style_card_axes(ax, "Summary")

        rows = [
            ("Status:", self._status_text, self._status_color, True),
            ("Unique classes:", self._unique_text, TEXT_PRIMARY, False),
            ("Total solutions:", self._total_text, TEXT_PRIMARY, False),
            ("Active orbit:", self._orbit_text, TEXT_PRIMARY, False),
            ("Solver / Time:", self._time_text, TEXT_PRIMARY, False),
        ]
        y_positions = [0.74, 0.58, 0.42, 0.26, 0.10]
        for (label, value, color, bold), y in zip(rows, y_positions):
            ax.text(0.04, y, label, fontsize=8.3, color=TEXT_MUTED, va="center", ha="left")
            ax.text(
                0.38,
                y,
                value,
                fontsize=8.3,
                fontweight="bold" if bold else "normal",
                color=color,
                va="center",
                ha="left",
                clip_on=True,
            )

    def _render_comparison(self) -> None:
        ax = self.comp_ax
        ax.cla()
        _style_card_axes(ax, "Solver Comparison (Single)")
        self._comparison_row_bounds.clear()

        if not self._comparison_rows:
            ax.text(
                0.5,
                0.45,
                "Click 'Compare Solvers' to benchmark\nand inspect each solver's solution.",
                fontsize=8.3,
                color=TEXT_MUTED,
                ha="center",
                va="center",
            )
            return

        # Header
        ax.text(0.04, 0.77, "Solver", fontsize=8, fontweight="bold", color=TEXT_MUTED, va="center")
        ax.text(0.46, 0.77, "Status", fontsize=8, fontweight="bold", color=TEXT_MUTED, va="center")
        ax.text(
            0.96, 0.77, "Time", fontsize=8, fontweight="bold", color=TEXT_MUTED, va="center", ha="right"
        )
        ax.plot([0.03, 0.97], [0.70, 0.70], color=CARD_BORDER, linewidth=0.8)

        row_h = 0.145
        top_y = 0.68
        for idx, (solver_name, status, elapsed) in enumerate(self._comparison_rows[:4]):
            y1 = top_y - idx * row_h
            y0 = y1 - row_h
            ymid = (y0 + y1) / 2
            is_selected = solver_name == self._selected_comp_solver

            if is_selected:
                ax.add_patch(
                    Rectangle(
                        (0.025, y0 + 0.01),
                        0.95,
                        row_h - 0.02,
                        facecolor="#DBEAFE",
                        edgecolor="none",
                    )
                )

            status_color = (
                STATUS_VALID
                if status == "Valid"
                else (STATUS_INVALID if status == "Invalid" else STATUS_WARN)
            )
            ax.text(0.04, ymid, solver_name, fontsize=8.2, color=TEXT_PRIMARY, va="center")
            ax.text(0.46, ymid, status, fontsize=8.2, color=status_color, va="center")
            ax.text(0.96, ymid, elapsed, fontsize=8.2, color=TEXT_PRIMARY, va="center", ha="right")
            if solver_name in self._comparison_results:
                self._comparison_row_bounds.append((y0, y1, solver_name))

    def _render_coords(self) -> None:
        ax = self.coords_ax
        ax.cla()
        _style_card_axes(ax, "Active Tab Coordinates (row, col)")

        wrapped_lines: list[str] = []
        for raw_line in self._coords_text.splitlines():
            wrapped_lines.extend(textwrap.wrap(raw_line, width=42) or [""])
        display_text = "\n".join(wrapped_lines[:7])

        ax.text(
            0.04,
            0.79,
            display_text,
            fontsize=7.8,
            fontfamily="monospace",
            color=TEXT_PRIMARY,
            va="top",
            ha="left",
            linespacing=1.35,
            clip_on=True,
        )

    def show(self) -> None:
        """Display the Matplotlib window and start its event loop."""
        plt.show()


def launch_gui(initial_n: int = 8, initial_solver: str = "backtracking") -> int:
    """Launch the dedicated Matplotlib N-Queens desktop GUI."""
    backend = matplotlib.get_backend()
    if not _is_interactive_backend():
        print(
            f"Could not open the GUI window (non-interactive Matplotlib backend '{backend}').\n"
            "Make sure a graphical display is available, or run with --cli for console mode."
        )
        return 1

    try:
        app = NQueensGUI(initial_n=initial_n, initial_solver=initial_solver)
        app.show()
    except Exception as exc:
        print(
            f"Could not open the GUI window ({exc}).\n"
            "Make sure a graphical display is available, or run with --cli for console mode."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(launch_gui())
