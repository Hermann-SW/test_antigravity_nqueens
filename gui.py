#!/usr/bin/env python3
"""Dedicated desktop GUI for solving and inspecting N-Queens equivalence classes."""

from __future__ import annotations

import math
import threading
import tkinter as tk
from tkinter import messagebox, ttk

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

SOLVER_LABELS: dict[str, str] = {
    "backtracking": "Bitmask Backtracking (all & single)",
    "cpsat": "OR-Tools CP-SAT (all & single)",
    "min-conflicts": "Min-Conflicts (single only)",
    "explicit": "Explicit O(n) (single only)",
}

TABS_PER_PAGE = 20
DEFAULT_MAX_CLASSES = 500

LIGHT_SQUARE = "#F0D9B5"
DARK_SQUARE = "#B58863"
LIGHT_ATTACK = "#F6E2A1"
DARK_ATTACK = "#D4A359"
SELECTED_SQUARE = "#E06C75"
QUEEN_LIGHT_BG = "#1E1E2E"
QUEEN_DARK_BG = "#FFF8E7"
BOARD_BG = "#2B2B2B"
LABEL_FG = "#D8DEE9"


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


class BoardCanvas(tk.Canvas):
    """Interactive chessboard widget for a single N-Queens solution."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        n: int,
        solution: list[int] | None,
        show_coords_var: tk.BooleanVar,
        empty_message: str = "",
    ) -> None:
        super().__init__(master, bg=BOARD_BG, highlightthickness=0)
        self.n = n
        self.solution = solution
        self.show_coords_var = show_coords_var
        self.empty_message = empty_message
        self._selected_queen: tuple[int, int] | None = None
        self._board_origin = (0.0, 0.0)
        self._cell_size = 0.0

        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_click)

    def _on_click(self, event: tk.Event[tk.Canvas]) -> None:
        if self.solution is None or self._cell_size <= 0 or self.n > 80:
            return
        ox, oy = self._board_origin
        col = int((event.x - ox) // self._cell_size)
        row = int((event.y - oy) // self._cell_size)
        if 0 <= row < self.n and 0 <= col < self.n and self.solution[row] == col:
            if self._selected_queen == (row, col):
                self._selected_queen = None
            else:
                self._selected_queen = (row, col)
            self.redraw()
        elif self._selected_queen is not None:
            self._selected_queen = None
            self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return

        if self.solution is None:
            self.create_text(
                width / 2,
                height / 2,
                text=self.empty_message or f"No solution exists for n = {self.n}",
                fill="#F0B429",
                font=("Sans", 14, "bold"),
                justify="center",
            )
            return

        n = self.n
        show_labels = self.show_coords_var.get() and n <= 40
        margin = 30 if show_labels else 14
        board_px = max(20, min(width, height) - 2 * margin)
        cell = board_px / n
        ox = (width - board_px) / 2
        oy = (height - board_px) / 2
        self._board_origin = (ox, oy)
        self._cell_size = cell

        if n > 80:
            self.create_rectangle(
                ox, oy, ox + board_px, oy + board_px, fill=LIGHT_SQUARE, outline="#555555"
            )
            dot_r = max(1.5, cell * 0.42)
            for row, col in enumerate(self.solution):
                cx = ox + (col + 0.5) * cell
                cy = oy + (row + 0.5) * cell
                self.create_oval(
                    cx - dot_r,
                    cy - dot_r,
                    cx + dot_r,
                    cy + dot_r,
                    fill="#B42318",
                    outline="",
                )
            return

        attacked: set[tuple[int, int]] = set()
        if self._selected_queen is not None:
            attacked = compute_attacked_squares(n, *self._selected_queen)

        outline_color = "" if n > 32 else "#7A5B3E"
        for row in range(n):
            y0 = oy + row * cell
            y1 = y0 + cell
            for col in range(n):
                x0 = ox + col * cell
                x1 = x0 + cell
                is_light = (row + col) % 2 == 0
                if self._selected_queen == (row, col):
                    fill = SELECTED_SQUARE
                elif (row, col) in attacked:
                    fill = LIGHT_ATTACK if is_light else DARK_ATTACK
                else:
                    fill = LIGHT_SQUARE if is_light else DARK_SQUARE
                self.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline_color)

        for row, col in enumerate(self.solution):
            cx = ox + (col + 0.5) * cell
            cy = oy + (row + 0.5) * cell
            is_light = (row + col) % 2 == 0
            if cell >= 16:
                font_size = max(8, int(cell * 0.62))
                fg = (
                    "#FFFFFF"
                    if self._selected_queen == (row, col)
                    else (QUEEN_LIGHT_BG if is_light else QUEEN_DARK_BG)
                )
                self.create_text(
                    cx,
                    cy,
                    text="♛",
                    fill=fg,
                    font=("DejaVu Sans", font_size),
                )
            else:
                r = max(2.0, cell * 0.36)
                self.create_oval(
                    cx - r,
                    cy - r,
                    cx + r,
                    cy + r,
                    fill="#B42318",
                    outline="#FFFFFF",
                    width=1,
                )

        if show_labels:
            label_font = ("Sans", max(7, min(10, int(cell * 0.32))))
            for i in range(n):
                cx = ox + (i + 0.5) * cell
                cy = oy + (i + 0.5) * cell
                self.create_text(cx, oy - 12, text=str(i), fill=LABEL_FG, font=label_font)
                self.create_text(ox - 14, cy, text=str(i), fill=LABEL_FG, font=label_font)


class NQueensGUI(tk.Tk):
    """Main Tkinter window showing one tab per D4 equivalence class."""

    def __init__(
        self,
        *,
        initial_n: int = 8,
        initial_solver: str = "backtracking",
        auto_solve: bool = True,
    ) -> None:
        super().__init__()
        self.title("N-Queens Problem Solver — Fundamental Solutions")
        self.geometry("1120x740")
        self.minsize(860, 580)

        self._current_n: int = initial_n
        self._classes: list[EquivalenceClass] = []
        self._current_page: int = 0
        self._tab_global_indices: list[int] = []
        self._tab_canvases: dict[int, BoardCanvas] = {}
        self._comparison_results: dict[str, SolveResult] = {}
        self._busy = False
        self._cancel_event: threading.Event | None = None
        self._min_conflicts_run = 0
        self._rebuilding_tabs = False

        self._configure_style()
        self._build_layout(initial_n=initial_n, initial_solver=initial_solver)

        if auto_solve:
            self.after(50, self._on_find_all)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        available = style.theme_names()
        for preferred in ("clam", "alt", "default"):
            if preferred in available:
                style.theme_use(preferred)
                break

        style.configure("Subtle.TLabel", foreground="#555555", font=("Sans", 9))
        style.configure("StatusValid.TLabel", foreground="#1B7F3A", font=("Sans", 10, "bold"))
        style.configure("StatusInvalid.TLabel", foreground="#B42318", font=("Sans", 10, "bold"))
        style.configure("StatusWarn.TLabel", foreground="#B54708", font=("Sans", 10, "bold"))
        style.configure("TNotebook.Tab", padding=(8, 4))

    def _build_layout(self, *, initial_n: int, initial_solver: str) -> None:
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1, minsize=330)
        self.rowconfigure(0, weight=1)

        # Left pane: navigation bar + per-equivalence-class tabbed notebook
        left_frame = ttk.Frame(self, padding=(12, 12, 6, 12))
        left_frame.grid(row=0, column=0, sticky="nsew")
        left_frame.rowconfigure(1, weight=1)
        left_frame.columnconfigure(0, weight=1)

        nav_bar = ttk.Frame(left_frame)
        nav_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        nav_bar.columnconfigure(2, weight=1)

        self.prev_sol_btn = ttk.Button(
            nav_bar, text="◀ Prev", width=8, command=lambda: self._step_solution(-1)
        )
        self.prev_sol_btn.grid(row=0, column=0, padx=(0, 4))

        self.next_sol_btn = ttk.Button(
            nav_bar, text="Next ▶", width=8, command=lambda: self._step_solution(1)
        )
        self.next_sol_btn.grid(row=0, column=1, padx=(0, 8))

        self.class_banner_label = ttk.Label(
            nav_bar,
            text="Ready — click 'Find All Unique' to enumerate equivalence classes.",
            font=("Sans", 10, "bold"),
        )
        self.class_banner_label.grid(row=0, column=2, sticky="w")

        self.page_bar = ttk.Frame(nav_bar)
        self.page_bar.grid(row=0, column=3, sticky="e")

        self.prev_page_btn = ttk.Button(
            self.page_bar,
            text="⟪ Page",
            width=7,
            command=lambda: self._change_page(-1),
        )
        self.prev_page_btn.grid(row=0, column=0, padx=(0, 4))

        self.page_label = ttk.Label(self.page_bar, text="Page 1/1")
        self.page_label.grid(row=0, column=1, padx=4)

        self.next_page_btn = ttk.Button(
            self.page_bar,
            text="Page ⟫",
            width=7,
            command=lambda: self._change_page(1),
        )
        self.next_page_btn.grid(row=0, column=2, padx=(4, 0))
        self.page_bar.grid_remove()

        self.notebook = ttk.Notebook(left_frame)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.hint_label = ttk.Label(
            left_frame,
            text="Tip: One tab per D4 equivalence class (rotations & reflections deduplicated). Click a queen to highlight attacks.",
            style="Subtle.TLabel",
        )
        self.hint_label.grid(row=2, column=0, sticky="w", pady=(6, 0))

        # Right pane: controls, summary, comparison, coordinates
        sidebar = ttk.Frame(self, padding=(6, 12, 12, 12))
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(3, weight=1)

        controls = ttk.LabelFrame(sidebar, text="Configuration", padding=10)
        controls.grid(row=0, column=0, sticky="ew")
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="Board size (n):").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.n_var = tk.StringVar(value=str(initial_n))
        self.n_spin = ttk.Spinbox(
            controls, from_=1, to=2000, textvariable=self.n_var, width=12
        )
        self.n_spin.grid(row=0, column=1, sticky="ew", pady=3)
        self.n_spin.bind("<Return>", lambda _e: self._on_find_all())

        ttk.Label(controls, text="Solver:").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=3
        )
        default_solver = initial_solver if initial_solver in SOLVERS else "backtracking"
        self.solver_var = tk.StringVar(value=default_solver)
        self.solver_combo = ttk.Combobox(
            controls,
            textvariable=self.solver_var,
            values=list(SOLVERS.keys()),
            state="readonly",
        )
        self.solver_combo.grid(row=1, column=1, sticky="ew", pady=3)

        self.solver_desc = ttk.Label(
            controls,
            text=SOLVER_LABELS[default_solver],
            style="Subtle.TLabel",
        )
        self.solver_desc.grid(row=2, column=1, sticky="w", pady=(0, 4))
        self.solver_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self.solver_desc.config(
                text=SOLVER_LABELS.get(self.solver_var.get(), "")
            ),
        )

        ttk.Label(controls, text="Max classes:").grid(
            row=3, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.max_classes_var = tk.StringVar(value=str(DEFAULT_MAX_CLASSES))
        self.max_classes_spin = ttk.Spinbox(
            controls, from_=0, to=100000, textvariable=self.max_classes_var, width=12
        )
        self.max_classes_spin.grid(row=3, column=1, sticky="ew", pady=3)
        ttk.Label(
            controls, text="0 = unlimited (careful for n > 12)", style="Subtle.TLabel"
        ).grid(row=4, column=1, sticky="w", pady=(0, 4))

        self.show_coords_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls,
            text="Show axis labels",
            variable=self.show_coords_var,
            command=self._redraw_active_canvas,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 8))

        btn_row1 = ttk.Frame(controls)
        btn_row1.grid(row=6, column=0, columnspan=2, sticky="ew")
        btn_row1.columnconfigure(0, weight=1)
        btn_row1.columnconfigure(1, weight=1)

        self.find_all_btn = ttk.Button(
            btn_row1, text="Find All Unique", command=self._on_find_all
        )
        self.find_all_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.solve_one_btn = ttk.Button(
            btn_row1, text="Find One", command=self._on_solve_one
        )
        self.solve_one_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        btn_row2 = ttk.Frame(controls)
        btn_row2.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        btn_row2.columnconfigure(0, weight=1)
        btn_row2.columnconfigure(1, weight=1)

        self.compare_btn = ttk.Button(
            btn_row2, text="Compare Solvers", command=self._on_compare_all
        )
        self.compare_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.cancel_btn = ttk.Button(
            btn_row2, text="Cancel", command=self._on_cancel, state="disabled"
        )
        self.cancel_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Status card
        status_frame = ttk.LabelFrame(sidebar, text="Summary", padding=10)
        status_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        status_frame.columnconfigure(1, weight=1)

        ttk.Label(status_frame, text="Status:").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.status_label = ttk.Label(status_frame, text="Ready")
        self.status_label.grid(row=0, column=1, sticky="w")

        ttk.Label(status_frame, text="Unique classes:").grid(
            row=1, column=0, sticky="w", padx=(0, 8)
        )
        self.unique_label = ttk.Label(status_frame, text="—")
        self.unique_label.grid(row=1, column=1, sticky="w")

        ttk.Label(status_frame, text="Total solutions:").grid(
            row=2, column=0, sticky="w", padx=(0, 8)
        )
        self.total_label = ttk.Label(status_frame, text="—")
        self.total_label.grid(row=2, column=1, sticky="w")

        ttk.Label(status_frame, text="Active orbit:").grid(
            row=3, column=0, sticky="w", padx=(0, 8)
        )
        self.orbit_label = ttk.Label(status_frame, text="—")
        self.orbit_label.grid(row=3, column=1, sticky="w")

        ttk.Label(status_frame, text="Solver / Time:").grid(
            row=4, column=0, sticky="w", padx=(0, 8)
        )
        self.time_label = ttk.Label(status_frame, text="—")
        self.time_label.grid(row=4, column=1, sticky="w")

        # Comparison table
        comp_frame = ttk.LabelFrame(sidebar, text="Solver Comparison (Single)", padding=8)
        comp_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        comp_frame.columnconfigure(0, weight=1)

        self.comp_tree = ttk.Treeview(
            comp_frame,
            columns=("solver", "status", "time"),
            show="headings",
            height=4,
        )
        self.comp_tree.heading("solver", text="Solver")
        self.comp_tree.heading("status", text="Status")
        self.comp_tree.heading("time", text="Time")
        self.comp_tree.column("solver", width=110, anchor="w")
        self.comp_tree.column("status", width=80, anchor="center")
        self.comp_tree.column("time", width=85, anchor="e")
        self.comp_tree.grid(row=0, column=0, sticky="ew")
        self.comp_tree.bind("<<TreeviewSelect>>", self._on_comparison_select)

        # Coordinates output
        coords_frame = ttk.LabelFrame(
            sidebar, text="Active Tab Coordinates (row, col)", padding=8
        )
        coords_frame.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        coords_frame.rowconfigure(0, weight=1)
        coords_frame.columnconfigure(0, weight=1)

        self.coords_text = tk.Text(
            coords_frame,
            height=5,
            wrap="word",
            font=("Monospace", 9),
            state="disabled",
        )
        coords_scroll = ttk.Scrollbar(
            coords_frame, orient="vertical", command=self.coords_text.yview
        )
        self.coords_text.configure(yscrollcommand=coords_scroll.set)
        self.coords_text.grid(row=0, column=0, sticky="nsew")
        coords_scroll.grid(row=0, column=1, sticky="ns")

    def _parse_n(self) -> int | None:
        raw = self.n_var.get().strip()
        try:
            n = int(raw)
        except ValueError:
            messagebox.showerror("Invalid Input", f"'{raw}' is not a valid integer.")
            return None
        if n < 1:
            messagebox.showerror("Invalid Input", "Board size n must be at least 1.")
            return None
        return n

    def _parse_max_classes(self) -> int | None:
        raw = self.max_classes_var.get().strip()
        try:
            limit = int(raw)
        except ValueError:
            messagebox.showerror("Invalid Input", f"Max classes '{raw}' is not an integer.")
            return -1
        if limit < 0:
            messagebox.showerror("Invalid Input", "Max classes must be >= 0 (0 = unlimited).")
            return -1
        return None if limit == 0 else limit

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.find_all_btn.config(state=state)
        self.solve_one_btn.config(state=state)
        self.compare_btn.config(state=state)
        self.n_spin.config(state=state)
        self.max_classes_spin.config(state=state)
        self.solver_combo.config(state="disabled" if busy else "readonly")
        self.cancel_btn.config(state="normal" if busy else "disabled")
        if busy and message:
            self.status_label.config(text=message, style="TLabel")

    def _on_cancel(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.status_label.config(text="Cancelling...", style="StatusWarn.TLabel")

    def _on_find_all(self) -> None:
        if self._busy:
            return
        n = self._parse_n()
        if n is None:
            return
        max_classes = self._parse_max_classes()
        if max_classes == -1:
            return

        selected = self.solver_var.get()
        solver_name = selected if selected in ALL_SOLUTIONS_SOLVERS else "backtracking"

        self._cancel_event = threading.Event()
        cancel_event = self._cancel_event
        self._set_busy(True, f"Finding equivalence classes for n={n} ({solver_name})...")

        def worker() -> None:
            result = run_all_fundamental_solutions(
                n,
                solver=solver_name,
                max_classes=max_classes,
                cancel_event=cancel_event,
            )
            self.after(0, lambda: self._handle_all_complete(result))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_all_complete(self, result: AllSolutionsResult) -> None:
        self._cancel_event = None
        self._set_busy(False)
        self._current_n = result.n
        self._classes = result.classes
        self._current_page = 0

        self.time_label.config(
            text=f"{result.solver} • {format_duration(result.elapsed_seconds)}"
        )

        if not result.classes:
            self.status_label.config(
                text=f"No solution exists for n = {result.n}",
                style="StatusWarn.TLabel",
            )
            self.unique_label.config(text="0")
            self.total_label.config(text="0")
            self.orbit_label.config(text="—")
            self._show_empty_tab(
                f"No solution exists for n = {result.n}\n"
                "(N-Queens is unsolvable for n = 2 and n = 3)"
            )
            self._set_coords_text("No valid placement exists.")
            return

        if result.cancelled:
            self.status_label.config(
                text="Cancelled (partial results)", style="StatusWarn.TLabel"
            )
        elif result.truncated:
            self.status_label.config(
                text=f"Capped at {result.fundamental_count} classes",
                style="StatusWarn.TLabel",
            )
        else:
            self.status_label.config(
                text="All equivalence classes found", style="StatusValid.TLabel"
            )

        suffix = "+" if (result.truncated or result.cancelled) else ""
        self.unique_label.config(text=f"{result.fundamental_count}{suffix}")
        self.total_label.config(text=f"{result.total_solutions}{suffix}")
        self._rebuild_tabs(select_global_idx=0)

    def _on_solve_one(self) -> None:
        if self._busy:
            return
        n = self._parse_n()
        if n is None:
            return

        solver_name = self.solver_var.get()
        seed = None
        if solver_name == "min-conflicts":
            self._min_conflicts_run += 1
            seed = self._min_conflicts_run

        self._cancel_event = None
        self._set_busy(True, f"Solving n={n} with {solver_name}...")

        def worker() -> None:
            result = run_solver(solver_name, n, seed=seed)
            self.after(0, lambda: self._handle_single_complete(result))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_single_complete(self, result: SolveResult) -> None:
        self._set_busy(False)
        self._display_single_result(result)

    def _display_single_result(self, result: SolveResult) -> None:
        self._current_n = result.n
        self.time_label.config(
            text=f"{result.solver} • {format_duration(result.elapsed_seconds)}"
        )

        if result.solution is None:
            self._classes = []
            self.status_label.config(
                text=f"No solution exists for n = {result.n}",
                style="StatusWarn.TLabel",
            )
            self.unique_label.config(text="0")
            self.total_label.config(text="0")
            self.orbit_label.config(text="—")
            self._show_empty_tab(f"No solution exists for n = {result.n}")
            self._set_coords_text("No valid placement exists.")
            return

        eq = equivalence_class_of(result.solution)
        self._classes = [EquivalenceClass(representative=result.solution, orbit_size=eq.orbit_size)]
        self._current_page = 0

        status_text = (
            f"Single solution verified ({result.n} queens)"
            if result.valid
            else "Invalid solution"
        )
        style = "StatusValid.TLabel" if result.valid else "StatusInvalid.TLabel"
        self.status_label.config(text=status_text, style=style)
        self.unique_label.config(text="1 (single mode)")
        self.total_label.config(text=f"≥ {eq.orbit_size} (this class)")
        self._rebuild_tabs(select_global_idx=0)

    def _on_compare_all(self) -> None:
        if self._busy:
            return
        n = self._parse_n()
        if n is None:
            return

        self._cancel_event = None
        self._set_busy(True, f"Comparing solvers for n={n}...")

        def worker() -> None:
            results: list[SolveResult] = []
            skipped: list[str] = []
            for solver_name in SOLVERS:
                if solver_name == "backtracking" and n > 32:
                    skipped.append(solver_name)
                    continue
                results.append(run_solver(solver_name, n))
            self.after(0, lambda: self._handle_compare_complete(results, skipped))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_compare_complete(
        self, results: list[SolveResult], skipped: list[str]
    ) -> None:
        self._set_busy(False)
        self._comparison_results.clear()
        for item in self.comp_tree.get_children():
            self.comp_tree.delete(item)

        for res in results:
            self._comparison_results[res.solver] = res
            status = "Valid" if res.valid else ("No sol" if res.solution is None else "Invalid")
            self.comp_tree.insert(
                "",
                "end",
                iid=res.solver,
                values=(res.solver, status, format_duration(res.elapsed_seconds)),
            )
        for name in skipped:
            self.comp_tree.insert("", "end", values=(name, "Skipped (>32)", "—"))

        if results:
            preferred = next(
                (r for r in results if r.solver == self.solver_var.get()),
                results[0],
            )
            self._display_single_result(preferred)

    def _on_comparison_select(self, _event: tk.Event[ttk.Treeview]) -> None:
        selection = self.comp_tree.selection()
        if not selection:
            return
        solver_name = selection[0]
        if solver_name in self._comparison_results:
            self._display_single_result(self._comparison_results[solver_name])

    def _clear_notebook(self) -> None:
        self._rebuilding_tabs = True
        try:
            for tab_id in self.notebook.tabs():
                widget = self.nametowidget(tab_id)
                self.notebook.forget(tab_id)
                widget.destroy()
            self._tab_global_indices.clear()
            self._tab_canvases.clear()
        finally:
            self._rebuilding_tabs = False

    def _show_empty_tab(self, message: str) -> None:
        self._clear_notebook()
        self.page_bar.grid_remove()
        self.prev_sol_btn.config(state="disabled")
        self.next_sol_btn.config(state="disabled")
        self.class_banner_label.config(text=f"No solutions for n = {self._current_n}")

        frame = ttk.Frame(self.notebook)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        canvas = BoardCanvas(
            frame,
            n=self._current_n,
            solution=None,
            show_coords_var=self.show_coords_var,
            empty_message=message,
        )
        canvas.grid(row=0, column=0, sticky="nsew")
        self.notebook.add(frame, text="No Solution")
        self.after(20, canvas.redraw)

    def _rebuild_tabs(self, *, select_global_idx: int = 0) -> None:
        self._clear_notebook()
        total = len(self._classes)
        if total == 0:
            return

        select_global_idx = max(0, min(select_global_idx, total - 1))
        self._current_page = select_global_idx // TABS_PER_PAGE
        start, end, total_pages = compute_page_slice(total, self._current_page, TABS_PER_PAGE)

        if total_pages > 1:
            self.page_bar.grid()
            self.page_label.config(text=f"Page {self._current_page + 1}/{total_pages}")
            self.prev_page_btn.config(state="normal" if self._current_page > 0 else "disabled")
            self.next_page_btn.config(
                state="normal" if self._current_page < total_pages - 1 else "disabled"
            )
        else:
            self.page_bar.grid_remove()

        self._rebuilding_tabs = True
        try:
            for global_idx in range(start, end):
                eq = self._classes[global_idx]
                frame = ttk.Frame(self.notebook)
                frame.rowconfigure(0, weight=1)
                frame.columnconfigure(0, weight=1)
                canvas = BoardCanvas(
                    frame,
                    n=self._current_n,
                    solution=eq.representative,
                    show_coords_var=self.show_coords_var,
                )
                canvas.grid(row=0, column=0, sticky="nsew")
                self.notebook.add(frame, text=f"#{global_idx + 1}")
                self._tab_global_indices.append(global_idx)
                self._tab_canvases[global_idx] = canvas

            local_idx = select_global_idx - start
            self.notebook.select(local_idx)
        finally:
            self._rebuilding_tabs = False

        self._update_active_class_info(select_global_idx)

    def _on_tab_changed(self, _event: tk.Event[ttk.Notebook]) -> None:
        if self._rebuilding_tabs or not self._tab_global_indices:
            return
        current_tab = self.notebook.select()
        if not current_tab:
            return
        local_idx = self.notebook.index(current_tab)
        if 0 <= local_idx < len(self._tab_global_indices):
            global_idx = self._tab_global_indices[local_idx]
            self._update_active_class_info(global_idx)

    def _update_active_class_info(self, global_idx: int) -> None:
        total = len(self._classes)
        eq = self._classes[global_idx]
        is_valid = validate_solution(self._current_n, eq.representative)
        badge = "Valid" if is_valid else "Invalid"

        self.class_banner_label.config(
            text=(
                f"Class #{global_idx + 1} of {total}  •  "
                f"Orbit size: {eq.orbit_size}  •  {badge}"
            )
        )
        self.orbit_label.config(text=f"{eq.orbit_size} symmetric board(s)")
        self.prev_sol_btn.config(state="normal" if global_idx > 0 else "disabled")
        self.next_sol_btn.config(state="normal" if global_idx < total - 1 else "disabled")

        coords_str = ", ".join(f"({r}, {c})" for r, c in enumerate(eq.representative))
        self._set_coords_text(
            f"Class #{global_idx + 1} (orbit size {eq.orbit_size}):\n"
            f"Positions:\n{coords_str}\n\n"
            f"Column vector:\n{eq.representative}"
        )

        canvas = self._tab_canvases.get(global_idx)
        if canvas is not None:
            canvas.after_idle(canvas.redraw)

    def _step_solution(self, delta: int) -> None:
        if not self._classes or not self._tab_global_indices:
            return
        local_idx = self.notebook.index(self.notebook.select())
        current_global = self._tab_global_indices[local_idx]
        target = max(0, min(len(self._classes) - 1, current_global + delta))
        if target == current_global:
            return

        target_page = target // TABS_PER_PAGE
        if target_page != self._current_page:
            self._rebuild_tabs(select_global_idx=target)
        else:
            start = self._current_page * TABS_PER_PAGE
            self.notebook.select(target - start)

    def _change_page(self, delta: int) -> None:
        if not self._classes:
            return
        total_pages = max(1, math.ceil(len(self._classes) / TABS_PER_PAGE))
        new_page = max(0, min(total_pages - 1, self._current_page + delta))
        if new_page != self._current_page:
            self._rebuild_tabs(select_global_idx=new_page * TABS_PER_PAGE)

    def _redraw_active_canvas(self) -> None:
        if not self._tab_global_indices:
            return
        current_tab = self.notebook.select()
        if not current_tab:
            return
        local_idx = self.notebook.index(current_tab)
        if 0 <= local_idx < len(self._tab_global_indices):
            canvas = self._tab_canvases.get(self._tab_global_indices[local_idx])
            if canvas is not None:
                canvas.redraw()

    def _set_coords_text(self, text: str) -> None:
        self.coords_text.config(state="normal")
        self.coords_text.delete("1.0", "end")
        self.coords_text.insert("1.0", text)
        self.coords_text.config(state="disabled")


def launch_gui(initial_n: int = 8, initial_solver: str = "backtracking") -> int:
    """Launch the dedicated N-Queens desktop GUI."""
    try:
        app = NQueensGUI(initial_n=initial_n, initial_solver=initial_solver)
    except tk.TclError as exc:
        print(
            f"Could not open the GUI window ({exc}).\n"
            "Make sure a graphical display is available, or run with --cli for console mode."
        )
        return 1

    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(launch_gui())
