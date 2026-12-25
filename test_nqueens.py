"""Unit tests for N-Queens solvers, D4 symmetry equivalence classes, CLI, and GUI."""

from __future__ import annotations

import threading

import pytest

from nqueens import main
from solvers import (
    ALL_SOLUTIONS_SOLVERS,
    SOLVERS,
    all_symmetries,
    canonical_form,
    run_all_fundamental_solutions,
    run_solver,
    solve_explicit,
    solve_min_conflicts,
    validate_solution,
)

# OEIS A002562 (fundamental solutions) and A000170 (total solutions)
EXPECTED_COUNTS: dict[int, tuple[int, int]] = {
    1: (1, 1),
    2: (0, 0),
    3: (0, 0),
    4: (1, 2),
    5: (2, 10),
    6: (1, 4),
    7: (6, 40),
    8: (12, 92),
    9: (46, 352),
    10: (92, 724),
}


@pytest.mark.parametrize("solver_name", list(SOLVERS.keys()))
@pytest.mark.parametrize("n", [1, 4, 5, 6, 7, 8, 9, 10, 12, 15])
def test_all_solvers_produce_valid_solutions(solver_name: str, n: int) -> None:
    result = run_solver(solver_name, n, seed=42)
    assert result.solution is not None
    assert result.valid is True
    assert validate_solution(n, result.solution) is True


@pytest.mark.parametrize("solver_name", list(SOLVERS.keys()))
@pytest.mark.parametrize("n", [0, 2, 3])
def test_unsolvable_and_invalid_sizes_return_none(solver_name: str, n: int) -> None:
    result = run_solver(solver_name, n, seed=42)
    assert result.solution is None
    assert result.valid is False


@pytest.mark.parametrize("n", range(4, 120))
def test_explicit_solver_many_sizes(n: int) -> None:
    sol = solve_explicit(n)
    assert validate_solution(n, sol) is True


def test_min_conflicts_large_board() -> None:
    sol = solve_min_conflicts(100, seed=123)
    assert validate_solution(100, sol) is True


def test_cpsat_medium_board() -> None:
    result = run_solver("cpsat", 30)
    assert result.valid is True


def test_validate_solution_rejects_bad_boards() -> None:
    assert validate_solution(4, None) is False
    assert validate_solution(4, [0, 1, 2]) is False
    assert validate_solution(4, [0, 0, 2, 3]) is False
    assert validate_solution(4, [0, 1, 2, 3]) is False
    assert validate_solution(4, [0, 4, 1, 2]) is False
    assert validate_solution(4, [1, 3, 0, 2]) is True


@pytest.mark.parametrize("solver_name", list(ALL_SOLUTIONS_SOLVERS.keys()))
@pytest.mark.parametrize("n,expected", list(EXPECTED_COUNTS.items()))
def test_fundamental_and_total_solution_counts_match_oeis(
    solver_name: str, n: int, expected: tuple[int, int]
) -> None:
    expected_fundamental, expected_total = expected
    result = run_all_fundamental_solutions(n, solver=solver_name)
    assert result.truncated is False
    assert result.cancelled is False
    assert result.fundamental_count == expected_fundamental
    assert result.total_solutions == expected_total

    # Every representative must be valid and distinct up to D4 symmetry
    seen_canon: set[tuple[int, ...]] = set()
    for eq in result.classes:
        assert validate_solution(n, eq.representative) is True
        canon = canonical_form(eq.representative)
        assert list(canon) == eq.representative
        assert canon not in seen_canon
        seen_canon.add(canon)


def test_backtracking_and_cpsat_return_identical_equivalence_classes() -> None:
    for n in (4, 5, 6, 7, 8, 9):
        bt = run_all_fundamental_solutions(n, solver="backtracking")
        cp = run_all_fundamental_solutions(n, solver="cpsat")
        assert bt.classes == cp.classes


def test_d4_symmetry_invariance() -> None:
    result = run_all_fundamental_solutions(8, solver="backtracking")
    # For n=8, 11 classes have orbit size 8 and 1 symmetric class has orbit size 4
    orbit_sizes = sorted(eq.orbit_size for eq in result.classes)
    assert orbit_sizes == [4] + [8] * 11

    for eq in result.classes:
        expected_canon = canonical_form(eq.representative)
        syms = all_symmetries(eq.representative)
        assert len(syms) == 8
        for sym in syms:
            sym_list = list(sym)
            assert validate_solution(8, sym_list) is True
            assert canonical_form(sym_list) == expected_canon


@pytest.mark.parametrize("solver_name", list(ALL_SOLUTIONS_SOLVERS.keys()))
def test_all_solutions_max_classes_and_cancel(solver_name: str) -> None:
    capped = run_all_fundamental_solutions(8, solver=solver_name, max_classes=5)
    assert capped.fundamental_count == 5
    assert capped.truncated is True

    cancel = threading.Event()
    cancel.set()
    cancelled = run_all_fundamental_solutions(8, solver=solver_name, cancel_event=cancel)
    assert cancelled.cancelled is True


def test_cli_runs_and_exits_cleanly() -> None:
    assert main(["8", "--cli", "--solver", "cpsat", "--ascii"]) == 0
    assert main(["8", "--cli", "--solver", "all", "--no-board"]) == 0
    assert main(["5", "--cli", "--all-solutions", "--ascii"]) == 0
    assert main(["8", "--cli", "--all-solutions", "--no-board"]) == 0
    assert main(["3", "--cli", "--all-solutions"]) == 1
    assert main(["3", "--cli", "--solver", "cpsat"]) == 1
    assert main(["0", "--cli"]) == 2
    assert main(["0"]) == 2


def test_gui_compute_attacked_squares() -> None:
    from gui import compute_attacked_squares

    attacked = compute_attacked_squares(4, 1, 1)
    assert (1, 1) not in attacked
    assert {(1, 0), (1, 2), (1, 3), (0, 1), (2, 1), (3, 1)}.issubset(attacked)
    assert {(0, 0), (2, 2), (3, 3), (0, 2), (2, 0)}.issubset(attacked)
    assert (0, 3) not in attacked
    assert (2, 3) not in attacked
    assert (3, 0) not in attacked
    assert (3, 2) not in attacked


def test_gui_compute_page_slice() -> None:
    from gui import compute_page_slice

    assert compute_page_slice(0, 0, per_page=20) == (0, 0, 1)
    assert compute_page_slice(12, 0, per_page=20) == (0, 12, 1)
    assert compute_page_slice(46, 0, per_page=20) == (0, 20, 3)
    assert compute_page_slice(46, 1, per_page=20) == (20, 40, 3)
    assert compute_page_slice(46, 2, per_page=20) == (40, 46, 3)
    assert compute_page_slice(46, 99, per_page=20) == (40, 46, 3)


def test_gui_headless_fallback_or_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    import tkinter as tk
    from gui import launch_gui

    def fail_init(*_args: object, **_kwargs: object) -> None:
        raise tk.TclError("no display name and no $DISPLAY environment variable")

    monkeypatch.setattr("gui.NQueensGUI", fail_init)
    assert launch_gui(initial_n=8) == 1
