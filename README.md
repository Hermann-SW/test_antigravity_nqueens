# N-Queens Solver

A Python application with a dedicated desktop GUI (and optional CLI mode) for finding and inspecting all fundamental (symmetry-unique) solutions to the N-Queens problem.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies:
- `ortools` (Google OR-Tools CP-SAT constraint solver)
- `matplotlib` (desktop GUI, interactive chessboard rendering, and widgets)
- `rich` (terminal chessboard and table rendering for `--cli` mode)
- `pytest` (test suite)

## Usage

### Desktop GUI (default)

```bash
# Open the GUI (starts with n=8 and displays all 12 equivalence classes as tabs)
python nqueens.py

# Open the GUI for a specific board size and solver
python nqueens.py 9 --solver cpsat

# Or launch the GUI module directly
python gui.py
```

GUI features (powered by Matplotlib):
- **One tab per equivalence class**: Deduplicates all 8 symmetries of the square ($D_4$ rotations and reflections), showing one canonical representative per class (e.g., 12 tabs for $n=8$ covering all 92 total solutions, 46 for $n=9$, 92 for $n=10$).
- **Pagination & navigation**: Automatically paginates tabs (20 per page) for large counts so the window stays compact, with `◀ Prev` / `Next ▶`, `⟪ Page` / `Page ⟫`, and keyboard shortcuts (`←`/`→`, `PageUp`/`PageDown`).
- **Interactive board inspection**: Click any queen to highlight its attacked row, column, and diagonals; view each class's symmetry orbit size and queen coordinates; use the Matplotlib toolbar to zoom, pan, or save board images.
- **Exact & heuristic solvers**: Enumerate all unique solutions via `backtracking` or Google OR-Tools `cpsat`, find a single solution for large `n` via `min-conflicts` or `explicit`, or compare solver timings.

### Console Mode (`--cli`)

```bash
# Enumerate all unique equivalence classes in the terminal
python nqueens.py 8 --cli --all-solutions

# Find a single solution or compare solvers
python nqueens.py 8 --cli --solver cpsat
python nqueens.py 16 --cli --solver all --no-board
```

## Testing

```bash
pytest
```

## Screenshot of GUI

<img width="1288" height="896" alt="Screenshot from 2026-12-26 15-17-48" src="https://github.com/user-attachments/assets/91970e4b-1508-4be5-95b2-4bd625c93d98" />


