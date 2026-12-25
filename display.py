"""Terminal rendering utilities for N-Queens solutions."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from solvers import AllSolutionsResult, SolveResult

DEFAULT_MAX_BOARD_DISPLAY = 25


def format_duration(seconds: float) -> str:
    """Format elapsed seconds in human-friendly units."""
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def render_board_ascii(solution: list[int]) -> str:
    """Return a plain-text ASCII representation of the board."""
    n = len(solution)
    lines: list[str] = []
    for row, q_col in enumerate(solution):
        cells = ["Q" if col == q_col else "." for col in range(n)]
        lines.append(f"{row:>3} | " + " ".join(cells))
    return "\n".join(lines)


def render_board_rich(solution: list[int], *, use_ascii: bool = False) -> Text:
    """Build a Rich Text chessboard with alternating square colors."""
    n = len(solution)
    queen_char = " Q " if use_ascii else " ♛ "
    empty_char = " . " if use_ascii else "   "

    row_width = len(str(n - 1))
    board = Text()

    # Column header
    board.append(" " * (row_width + 2))
    for col in range(n):
        board.append(f"{col:^3}", style="dim")
    board.append("\n")

    for row, q_col in enumerate(solution):
        board.append(f"{row:>{row_width}}  ", style="dim")
        for col in range(n):
            is_light = (row + col) % 2 == 0
            bg = "grey70" if is_light else "grey30"
            if col == q_col:
                fg = "bold red" if is_light else "bold bright_yellow"
                board.append(queen_char, style=f"{fg} on {bg}")
            else:
                fg = "grey37" if is_light else "grey58"
                board.append(empty_char, style=f"{fg} on {bg}")
        if row < n - 1:
            board.append("\n")

    return board


def display_result(
    result: SolveResult,
    *,
    console: Console | None = None,
    use_ascii: bool = False,
    show_board: bool = True,
    full_board: bool = False,
) -> None:
    """Display solver metadata, coordinates, and the board."""
    out = console or Console()

    if result.solution is None:
        out.print(
            Panel(
                f"[bold yellow]No solution exists for n = {result.n}[/bold yellow]\n"
                f"Solver: [cyan]{result.solver}[/cyan]  |  "
                f"Time: [green]{format_duration(result.elapsed_seconds)}[/green]",
                title=f"N-Queens (n={result.n})",
                border_style="yellow",
            )
        )
        return

    status = "[bold green]VALID[/bold green]" if result.valid else "[bold red]INVALID[/bold red]"
    summary = (
        f"Solver: [cyan]{result.solver}[/cyan]  |  "
        f"Time: [green]{format_duration(result.elapsed_seconds)}[/green]  |  "
        f"Verification: {status}"
    )

    out.print(Panel(summary, title=f"N-Queens Solution (n={result.n})", border_style="blue"))

    n = result.n
    if show_board:
        if n <= DEFAULT_MAX_BOARD_DISPLAY or full_board:
            if use_ascii or out.color_system is None:
                out.print(render_board_ascii(result.solution))
            else:
                out.print(render_board_rich(result.solution, use_ascii=False))
        else:
            out.print(
                f"[dim]Board omitted because n={n} > {DEFAULT_MAX_BOARD_DISPLAY}. "
                f"Pass --full-board to render the full {n}x{n} grid.[/dim]"
            )

    coords = [(r, c) for r, c in enumerate(result.solution)]
    if n <= 30 or full_board:
        out.print(f"\n[bold]Queen positions (row, col):[/bold] {coords}")
        out.print(f"[bold]Column vector:[/bold] {result.solution}")
    else:
        preview = ", ".join(str(p) for p in coords[:10])
        out.print(
            f"\n[bold]Queen positions (row, col):[/bold] [{preview}, ... "
            f"({n} total); pass --full-board to print all]"
        )


def display_comparison(
    results: list[SolveResult],
    *,
    console: Console | None = None,
) -> None:
    """Display a benchmark comparison table across multiple solvers."""
    out = console or Console()
    table = Table(title=f"N-Queens Solver Comparison (n={results[0].n})")
    table.add_column("Solver", style="cyan", no_wrap=True)
    table.add_column("Status", justify="center")
    table.add_column("Time", justify="right", style="green")
    table.add_column("Verified", justify="center")

    for res in results:
        status = "Solved" if res.solution is not None else "No solution"
        verified = (
            "[green]Yes[/green]"
            if res.valid
            else ("[dim]—[/dim]" if res.solution is None else "[red]No[/red]")
        )
        table.add_row(res.solver, status, format_duration(res.elapsed_seconds), verified)

    out.print(table)


def display_all_solutions(
    result: AllSolutionsResult,
    *,
    console: Console | None = None,
    use_ascii: bool = False,
    show_boards: bool = True,
) -> None:
    """Display all fundamental (unique up to D4 symmetry) solutions in the terminal."""
    out = console or Console()

    if not result.classes:
        out.print(
            Panel(
                f"[bold yellow]No solution exists for n = {result.n}[/bold yellow]\n"
                f"Solver: [cyan]{result.solver}[/cyan]  |  "
                f"Time: [green]{format_duration(result.elapsed_seconds)}[/green]",
                title=f"N-Queens Fundamental Solutions (n={result.n})",
                border_style="yellow",
            )
        )
        return

    suffix = "+" if (result.truncated or result.cancelled) else ""
    summary = (
        f"Solver: [cyan]{result.solver}[/cyan]  |  "
        f"Time: [green]{format_duration(result.elapsed_seconds)}[/green]  |  "
        f"Unique classes: [bold]{result.fundamental_count}{suffix}[/bold]  |  "
        f"Total solutions: [bold]{result.total_solutions}{suffix}[/bold]"
    )
    out.print(
        Panel(
            summary,
            title=f"N-Queens Fundamental Solutions (n={result.n})",
            border_style="blue",
        )
    )

    for idx, eq in enumerate(result.classes, start=1):
        out.print(
            f"\n[bold cyan]Class #{idx}[/bold cyan] "
            f"[dim](orbit size: {eq.orbit_size})[/dim]  "
            f"columns={eq.representative}"
        )
        if show_boards and result.n <= DEFAULT_MAX_BOARD_DISPLAY:
            if use_ascii or out.color_system is None:
                out.print(render_board_ascii(eq.representative))
            else:
                out.print(render_board_rich(eq.representative, use_ascii=False))
