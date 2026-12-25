#!/usr/bin/env python3
"""Application entry point to solve and visualize the N-Queens problem."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console

from display import display_all_solutions, display_comparison, display_result
from solvers import (
    ALL_SOLUTIONS_SOLVERS,
    SOLVERS,
    SolveResult,
    run_all_fundamental_solutions,
    run_solver,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve and visualize N-Queens equivalence classes (launches GUI by default).",
    )
    parser.add_argument(
        "n",
        nargs="?",
        type=int,
        help="Board size and number of queens (positive integer). Defaults to 8 in GUI mode.",
    )
    parser.add_argument(
        "-s",
        "--solver",
        choices=[*SOLVERS.keys(), "all"],
        default="backtracking",
        help="Solver algorithm to use (default: backtracking).",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in console/terminal mode instead of opening the desktop GUI.",
    )
    parser.add_argument(
        "--all-solutions",
        action="store_true",
        help="(CLI mode) Enumerate all unique solutions (one per D4 equivalence class).",
    )
    parser.add_argument(
        "--max-classes",
        type=int,
        default=None,
        help="(CLI mode with --all-solutions) Maximum number of equivalence classes to find.",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="(CLI mode) Render the chessboard using plain ASCII characters (Q / .).",
    )
    parser.add_argument(
        "--no-board",
        action="store_true",
        help="(CLI mode) Do not draw the chessboard; only print coordinates and timing.",
    )
    parser.add_argument(
        "--full-board",
        action="store_true",
        help="(CLI mode) Force drawing the full board and all coordinates even for large n.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="(CLI mode) Random seed for the min-conflicts solver.",
    )
    return parser.parse_args(argv)


def prompt_for_n() -> int:
    """Prompt the user interactively for n in CLI mode."""
    while True:
        try:
            raw = input("Enter board size n (positive integer): ").strip()
            value = int(raw)
            if value < 1:
                print("Please enter an integer >= 1.")
                continue
            return value
        except ValueError:
            print("Invalid integer. Please try again.")


def run_cli(args: argparse.Namespace) -> int:
    console = Console()

    n = args.n if args.n is not None else prompt_for_n()
    if n < 1:
        console.print("[bold red]Error:[/bold red] n must be a positive integer (>= 1).")
        return 2

    if args.all_solutions:
        enum_solver = args.solver if args.solver in ALL_SOLUTIONS_SOLVERS else "backtracking"
        all_result = run_all_fundamental_solutions(
            n,
            solver=enum_solver,
            max_classes=args.max_classes,
        )
        display_all_solutions(
            all_result,
            console=console,
            use_ascii=args.ascii,
            show_boards=not args.no_board,
        )
        return 0 if all_result.classes else 1

    if args.solver == "all":
        results: list[SolveResult] = []
        for solver_name in SOLVERS:
            if solver_name == "backtracking" and n > 32:
                console.print(
                    f"[yellow]Skipping backtracking for n={n} (> 32) to avoid long runtime.[/yellow]"
                )
                continue
            results.append(run_solver(solver_name, n, seed=args.seed))

        display_comparison(results, console=console)

        chosen = next((r for r in results if r.solution is not None), results[0])
        display_result(
            chosen,
            console=console,
            use_ascii=args.ascii,
            show_board=not args.no_board,
            full_board=args.full_board,
        )
        return 0 if chosen.solution is not None else 1

    result = run_solver(args.solver, n, seed=args.seed)
    display_result(
        result,
        console=console,
        use_ascii=args.ascii,
        show_board=not args.no_board,
        full_board=args.full_board,
    )
    return 0 if result.solution is not None else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.cli:
        return run_cli(args)

    if args.n is not None and args.n < 1:
        print("Error: n must be a positive integer (>= 1).")
        return 2

    from gui import launch_gui

    initial_n = args.n if args.n is not None else 8
    initial_solver = "backtracking" if args.solver == "all" else args.solver
    return launch_gui(initial_n=initial_n, initial_solver=initial_solver)


if __name__ == "__main__":
    sys.exit(main())
