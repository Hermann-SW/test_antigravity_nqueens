"""N-Queens problem solvers, symmetry equivalence reduction, and validator.

Solutions are represented as a list ``cols`` of length ``n`` where ``cols[row]``
is the 0-indexed column of the queen placed in ``row``.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Callable

from ortools.sat.python import cp_model


@dataclass(frozen=True)
class SolveResult:
    """Outcome of running a single-solution N-Queens solver."""

    solver: str
    n: int
    solution: list[int] | None
    elapsed_seconds: float
    valid: bool


@dataclass(frozen=True)
class EquivalenceClass:
    """Canonical representative of an equivalence class under D4 board symmetries."""

    representative: list[int]
    orbit_size: int


@dataclass(frozen=True)
class AllSolutionsResult:
    """Outcome of enumerating all unique (up to symmetry) N-Queens solutions."""

    solver: str
    n: int
    classes: list[EquivalenceClass]
    elapsed_seconds: float
    truncated: bool = False
    cancelled: bool = False

    @property
    def fundamental_count(self) -> int:
        return len(self.classes)

    @property
    def total_solutions(self) -> int:
        return sum(cls.orbit_size for cls in self.classes)


def validate_solution(n: int, solution: list[int] | None) -> bool:
    """Return True if ``solution`` is a valid placement of ``n`` non-attacking queens."""
    if solution is None or n < 1 or len(solution) != n:
        return False

    cols: set[int] = set()
    diag_main: set[int] = set()
    diag_anti: set[int] = set()

    for row, col in enumerate(solution):
        if not isinstance(col, int) or col < 0 or col >= n:
            return False
        if col in cols or (row - col) in diag_main or (row + col) in diag_anti:
            return False
        cols.add(col)
        diag_main.add(row - col)
        diag_anti.add(row + col)

    return True


def all_symmetries(solution: list[int]) -> list[tuple[int, ...]]:
    """Return all 8 D4 symmetries (rotations and reflections) of ``solution``."""
    n = len(solution)
    s_id = tuple(solution)
    s_fh = tuple(n - 1 - c for c in solution)
    s_fv = tuple(reversed(solution))
    s_r180 = tuple(n - 1 - c for c in reversed(solution))

    s_tr = [0] * n
    s_r90 = [0] * n
    s_r270 = [0] * n
    s_atr = [0] * n
    for r, c in enumerate(solution):
        s_tr[c] = r
        s_r90[c] = n - 1 - r
        s_r270[n - 1 - c] = r
        s_atr[n - 1 - c] = n - 1 - r

    return [
        s_id,
        s_fh,
        s_fv,
        s_r180,
        tuple(s_tr),
        tuple(s_r90),
        tuple(s_r270),
        tuple(s_atr),
    ]


def canonical_form(solution: list[int]) -> tuple[int, ...]:
    """Return the lexicographically smallest D4-symmetric representative."""
    return min(all_symmetries(solution))


def equivalence_class_of(solution: list[int]) -> EquivalenceClass:
    """Compute the canonical EquivalenceClass (representative and orbit size)."""
    syms = all_symmetries(solution)
    return EquivalenceClass(
        representative=list(min(syms)),
        orbit_size=len(set(syms)),
    )


def solve_cpsat(n: int, time_limit_seconds: float | None = 30.0) -> list[int] | None:
    """Solve N-Queens using Google OR-Tools CP-SAT constraint programming solver."""
    if n < 1:
        return None
    if n == 1:
        return [0]
    if n in (2, 3):
        return None

    model = cp_model.CpModel()
    queens = [model.new_int_var(0, n - 1, f"q_{row}") for row in range(n)]

    model.add_all_different(queens)
    model.add_all_different([queens[row] + row for row in range(n)])
    model.add_all_different([queens[row] - row for row in range(n)])

    solver = cp_model.CpSolver()
    if time_limit_seconds is not None:
        solver.parameters.max_time_in_seconds = time_limit_seconds

    status = solver.solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [int(solver.value(q)) for q in queens]
    return None


def solve_backtracking(n: int) -> list[int] | None:
    """Solve N-Queens using bitmask-accelerated recursive backtracking."""
    if n < 1:
        return None
    if n == 1:
        return [0]
    if n in (2, 3):
        return None

    full_mask = (1 << n) - 1
    solution = [-1] * n

    def backtrack(row: int, cols: int, diag_left: int, diag_right: int) -> bool:
        if row == n:
            return True
        available = full_mask & ~(cols | diag_left | diag_right)
        while available:
            bit = available & -available
            available ^= bit
            col = bit.bit_length() - 1
            solution[row] = col
            if backtrack(
                row + 1,
                cols | bit,
                (diag_left | bit) << 1,
                (diag_right | bit) >> 1,
            ):
                return True
        return False

    return solution if backtrack(0, 0, 0, 0) else None


def solve_min_conflicts(
    n: int,
    max_steps: int | None = None,
    max_restarts: int = 10,
    seed: int | None = None,
) -> list[int] | None:
    """Solve N-Queens using the Min-Conflicts local search heuristic."""
    if n < 1:
        return None
    if n == 1:
        return [0]
    if n in (2, 3):
        return None

    rng = random.Random(seed)
    steps_per_restart = max_steps if max_steps is not None else max(200, 10 * n)
    diag_size = 2 * n - 1

    for _ in range(max_restarts):
        queens = list(range(n))
        rng.shuffle(queens)

        col_counts = [0] * n
        diag_main = [0] * diag_size
        diag_anti = [0] * diag_size

        for r, c in enumerate(queens):
            col_counts[c] += 1
            diag_main[r - c + n - 1] += 1
            diag_anti[r + c] += 1

        for _ in range(steps_per_restart):
            conflicted = [
                r
                for r in range(n)
                if (
                    col_counts[queens[r]]
                    + diag_main[r - queens[r] + n - 1]
                    + diag_anti[r + queens[r]]
                    > 3
                )
            ]
            if not conflicted:
                return queens

            row = rng.choice(conflicted)
            old_col = queens[row]

            col_counts[old_col] -= 1
            diag_main[row - old_col + n - 1] -= 1
            diag_anti[row + old_col] -= 1

            best_conflicts = n + 1
            best_cols: list[int] = []
            row_offset = row + n - 1
            for col in range(n):
                conflicts = (
                    col_counts[col]
                    + diag_main[row_offset - col]
                    + diag_anti[row + col]
                )
                if conflicts < best_conflicts:
                    best_conflicts = conflicts
                    best_cols = [col]
                elif conflicts == best_conflicts:
                    best_cols.append(col)

            new_col = rng.choice(best_cols)
            queens[row] = new_col
            col_counts[new_col] += 1
            diag_main[row - new_col + n - 1] += 1
            diag_anti[row + new_col] += 1

    return None


def solve_explicit(n: int) -> list[int] | None:
    """Solve N-Queens in O(n) time using the Hoffman-Loessi-Moore construction."""
    if n < 1:
        return None
    if n == 1:
        return [0]
    if n in (2, 3):
        return None

    evens = list(range(2, n + 1, 2))
    odds = list(range(1, n + 1, 2))

    rem = n % 6
    if rem == 2:
        odds[0], odds[1] = odds[1], odds[0]
        odds.remove(5)
        odds.append(5)
    elif rem == 3:
        evens.append(evens.pop(0))
        odds.extend([odds.pop(0), odds.pop(0)])

    return [col - 1 for col in evens + odds]


def find_all_fundamental_backtracking(
    n: int,
    *,
    max_classes: int | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[EquivalenceClass], bool, bool]:
    """Enumerate all D4-unique N-Queens solutions using bitmask backtracking.

    Returns ``(classes, truncated, cancelled)``.
    """
    if n < 1 or n in (2, 3):
        return [], False, False
    if n == 1:
        return [EquivalenceClass(representative=[0], orbit_size=1)], False, False

    full_mask = (1 << n) - 1
    half_cols = (n + 1) // 2
    solution = [-1] * n
    seen: dict[tuple[int, ...], int] = {}
    truncated = False
    cancelled = False
    node_counter = 0

    def backtrack(row: int, cols: int, diag_left: int, diag_right: int) -> None:
        nonlocal truncated, cancelled, node_counter
        if truncated or cancelled:
            return
        if cancel_event is not None:
            node_counter += 1
            if (node_counter & 1023) == 0 and cancel_event.is_set():
                cancelled = True
                return

        if row == n:
            syms = all_symmetries(solution)
            canon = min(syms)
            if canon not in seen:
                seen[canon] = len(set(syms))
                if max_classes is not None and len(seen) >= max_classes:
                    truncated = True
            return

        available = full_mask & ~(cols | diag_left | diag_right)
        while available and not truncated and not cancelled:
            bit = available & -available
            available ^= bit
            solution[row] = bit.bit_length() - 1
            backtrack(
                row + 1,
                cols | bit,
                (diag_left | bit) << 1,
                (diag_right | bit) >> 1,
            )

    # Every equivalence class has a representative with row 0 in [0, (n-1)//2]
    for col0 in range(half_cols):
        if truncated or cancelled:
            break
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        bit = 1 << col0
        solution[0] = col0
        backtrack(1, bit, bit << 1, bit >> 1)

    classes = [
        EquivalenceClass(representative=list(rep), orbit_size=orbit)
        for rep, orbit in sorted(seen.items())
    ]
    return classes, truncated, cancelled


def find_all_fundamental_cpsat(
    n: int,
    *,
    max_classes: int | None = None,
    cancel_event: threading.Event | None = None,
    time_limit_seconds: float | None = 60.0,
) -> tuple[list[EquivalenceClass], bool, bool]:
    """Enumerate all D4-unique N-Queens solutions using Google OR-Tools CP-SAT.

    Returns ``(classes, truncated, cancelled)``.
    """
    if n < 1 or n in (2, 3):
        return [], False, False
    if n == 1:
        return [EquivalenceClass(representative=[0], orbit_size=1)], False, False

    model = cp_model.CpModel()
    queens = [model.new_int_var(0, n - 1, f"q_{row}") for row in range(n)]

    model.add_all_different(queens)
    model.add_all_different([queens[row] + row for row in range(n)])
    model.add_all_different([queens[row] - row for row in range(n)])
    # Horizontal flip symmetry breaking: every class has a member in the left half of row 0
    model.add(queens[0] <= (n - 1) // 2)

    seen: dict[tuple[int, ...], int] = {}
    truncated = False
    cancelled = False

    class _Collector(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self) -> None:
            nonlocal truncated, cancelled
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                self.stop_search()
                return

            sol = [int(self.value(q)) for q in queens]
            syms = all_symmetries(sol)
            canon = min(syms)
            if canon not in seen:
                seen[canon] = len(set(syms))
                if max_classes is not None and len(seen) >= max_classes:
                    truncated = True
                    self.stop_search()

    solver = cp_model.CpSolver()
    solver.parameters.enumerate_all_solutions = True
    solver.parameters.num_search_workers = 1
    if time_limit_seconds is not None:
        solver.parameters.max_time_in_seconds = time_limit_seconds

    status = solver.solve(model, _Collector())
    if status == cp_model.UNKNOWN and not cancelled:
        truncated = True

    classes = [
        EquivalenceClass(representative=list(rep), orbit_size=orbit)
        for rep, orbit in sorted(seen.items())
    ]
    return classes, truncated, cancelled


SOLVERS: dict[str, Callable[[int], list[int] | None]] = {
    "cpsat": solve_cpsat,
    "backtracking": solve_backtracking,
    "min-conflicts": solve_min_conflicts,
    "explicit": solve_explicit,
}

ALL_SOLUTIONS_SOLVERS: dict[str, Callable[..., tuple[list[EquivalenceClass], bool, bool]]] = {
    "backtracking": find_all_fundamental_backtracking,
    "cpsat": find_all_fundamental_cpsat,
}


def run_solver(
    name: str,
    n: int,
    *,
    seed: int | None = None,
) -> SolveResult:
    """Run a named single-solution solver, measure its runtime, and validate."""
    if name not in SOLVERS:
        raise ValueError(f"Unknown solver '{name}'. Choose from: {', '.join(SOLVERS)}")

    start = time.perf_counter()
    if name == "min-conflicts":
        solution = solve_min_conflicts(n, seed=seed)
    else:
        solution = SOLVERS[name](n)
    elapsed = time.perf_counter() - start

    is_valid = validate_solution(n, solution)
    return SolveResult(
        solver=name,
        n=n,
        solution=solution,
        elapsed_seconds=elapsed,
        valid=is_valid,
    )


def run_all_fundamental_solutions(
    n: int,
    *,
    solver: str = "backtracking",
    max_classes: int | None = None,
    cancel_event: threading.Event | None = None,
) -> AllSolutionsResult:
    """Enumerate all fundamental (unique up to D4 symmetry) solutions for ``n``."""
    if solver not in ALL_SOLUTIONS_SOLVERS:
        raise ValueError(
            f"Solver '{solver}' does not support enumerating all solutions. "
            f"Choose from: {', '.join(ALL_SOLUTIONS_SOLVERS)}"
        )

    start = time.perf_counter()
    classes, truncated, cancelled = ALL_SOLUTIONS_SOLVERS[solver](
        n,
        max_classes=max_classes,
        cancel_event=cancel_event,
    )
    elapsed = time.perf_counter() - start

    return AllSolutionsResult(
        solver=solver,
        n=n,
        classes=classes,
        elapsed_seconds=elapsed,
        truncated=truncated,
        cancelled=cancelled,
    )
