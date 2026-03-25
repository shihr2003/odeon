"""
Generic CLI prompt utilities for the ODEON pipeline.
Reusable input/output primitives.
Author: Casey Shi
"""

from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


# ── Print Helpers ────────────────────────────────────────────────────────────

def print_header(stage_num: int, total: int, title: str) -> None:
    """Print a bold stage banner."""
    console.print()
    console.rule(
        f"[bold cyan]Stage {stage_num}/{total}: {title}[/bold cyan]",
        style="cyan",
    )
    console.print()


def print_section(title: str) -> None:
    """Print a subsection heading within a stage."""
    console.print(f"\n  [bold]── {title} ──[/bold]")


def print_success(msg: str) -> None:
    console.print(f"  [green]✔ OK[/green] {msg}")


def print_error(msg: str) -> None:
    console.print(f"  [red]✘ ERROR:[/red] {msg}")


def print_warning(msg: str) -> None:
    console.print(f"  [yellow]⚠ WARN:[/yellow] {msg}")


def print_info(msg: str) -> None:
    console.print(f"  [blue]ℹ INFO[/blue] {msg}")


def print_step(msg: str) -> None:
    console.print(f"  [dim]>>>[/dim] {msg}")


# ── Generic Input Primitives ─────────────────────────────────────────────────

def prompt_str(label: str, default: str = "") -> str:
    """Prompt for a string value. Enter accepts default."""
    hint = f" [yellow]\\[{default}][/yellow]" if default else ""
    raw = console.input(f"  [bold]{label}[/bold]{hint}: ").strip()
    return raw if raw else default


def prompt_int(label: str, default: int,
               min_val: int = None, max_val: int = None) -> int:
    """Prompt for an integer with optional range validation."""
    while True:
        raw = console.input(
            f"  [bold]{label}[/bold] [yellow]\\[{default}][/yellow]: "
        ).strip()
        if not raw:
            return default
        try:
            val = int(raw)
        except ValueError:
            print_error(f"Expected an integer, got '{raw}'")
            continue
        if min_val is not None and val < min_val:
            print_error(f"Value must be >= {min_val}")
            continue
        if max_val is not None and val > max_val:
            print_error(f"Value must be <= {max_val}")
            continue
        return val


def prompt_float(label: str, default: float,
                 min_val: float = None, max_val: float = None) -> float:
    """Prompt for a float with optional range validation."""
    while True:
        raw = console.input(
            f"  [bold]{label}[/bold] [yellow]\\[{default}][/yellow]: "
        ).strip()
        if not raw:
            return default
        try:
            val = float(raw)
        except ValueError:
            print_error(f"Expected a number, got '{raw}'")
            continue
        if min_val is not None and val < min_val:
            print_error(f"Value must be >= {min_val}")
            continue
        if max_val is not None and val > max_val:
            print_error(f"Value must be <= {max_val}")
            continue
        return val


def prompt_path(label: str, default: str = "",
                must_exist: bool = True, is_dir: bool = False,
                extensions: list[str] = None) -> Path:
    """Prompt for a filesystem path with validation."""
    while True:
        hint = f" [yellow]\\[{default}][/yellow]" if default else ""
        raw = console.input(f"  [bold]{label}[/bold]{hint}: ").strip()
        if not raw:
            if default:
                raw = default
            else:
                print_error("A path is required.")
                continue
        p = Path(raw).expanduser().resolve()
        if must_exist and not p.exists():
            print_error(f"Path does not exist: {p}")
            continue
        if must_exist and is_dir and not p.is_dir():
            print_error(f"Not a directory: {p}")
            continue
        if must_exist and not is_dir and p.is_dir():
            print_error(f"Expected a file, got a directory: {p}")
            continue
        if extensions and p.suffix.lower() not in [e.lower() for e in extensions]:
            print_error(f"Expected file type {extensions}, got '{p.suffix}'")
            continue
        return p


def prompt_yes_no(label: str, default: bool = True) -> bool:
    """Prompt for yes/no. Enter accepts default."""
    hint = "Y/n" if default else "y/N"
    while True:
        raw = console.input(
            f"  [bold]{label}[/bold] [yellow]\\[{hint}][/yellow]: "
        ).strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print_error("Please enter y or n.")


def prompt_choice(label: str, options: list[str], default: int = 0) -> int:
    """Numbered single-select list. Returns 0-based index."""
    console.print(f"  [bold]{label}[/bold]")
    for i, opt in enumerate(options):
        marker = "[green]●[/green]" if i == default else "[dim]○[/dim]"
        console.print(f"    {marker} [yellow]{i + 1})[/yellow] {opt}")
    while True:
        raw = console.input(
            f"  [bold]Select[/bold] [yellow]\\[{default + 1}][/yellow]: "
        ).strip()
        if not raw:
            return default
        try:
            idx = int(raw) - 1
        except ValueError:
            print_error("Enter a number from the list.")
            continue
        if 0 <= idx < len(options):
            return idx
        print_error(f"Choose between 1 and {len(options)}.")


def prompt_multi_choice(label: str, options: list[str],
                        defaults: list[int] = None) -> list[int]:
    """Comma-separated multi-select. Returns list of 0-based indices."""
    if defaults is None:
        defaults = list(range(len(options)))
    default_display = ",".join(str(d + 1) for d in defaults)
    console.print(f"  [bold]{label}[/bold]")
    for i, opt in enumerate(options):
        marker = "[green]✓[/green]" if i in defaults else "[dim]○[/dim]"
        console.print(f"    {marker} [yellow]{i + 1})[/yellow] {opt}")
    while True:
        raw = console.input(
            f"  [bold]Select (comma-separated)[/bold] "
            f"[yellow]\\[{default_display}][/yellow]: "
        ).strip()
        if not raw:
            return list(defaults)
        try:
            indices = [int(x.strip()) - 1 for x in raw.split(",")]
        except ValueError:
            print_error("Enter numbers separated by commas (e.g. 1,2,3).")
            continue
        if all(0 <= i < len(options) for i in indices):
            return indices
        print_error(f"All numbers must be between 1 and {len(options)}.")


# ── Summary / Confirmation ───────────────────────────────────────────────────

def display_summary(title: str, items: dict) -> None:
    """Print a key-value summary table in a bordered panel."""
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="white")
    table.add_column("Value", style="yellow")
    for k, v in items.items():
        table.add_row(k, str(v))
    console.print()
    console.print(
        Panel(table, title=f"[bold cyan]{title}[/bold cyan]",
              border_style="cyan", expand=False),
    )


def confirm_and_proceed(title: str, items: dict) -> bool:
    """Display summary then ask for confirmation."""
    display_summary(title, items)
    return prompt_yes_no("Proceed with these settings?", default=True)


# ── Banners ──────────────────────────────────────────────────────────────────

def print_welcome_banner(software_version: str, author_name: str) -> None:
    """Print the ODEON welcome banner."""
    title = Text()
    title.append("ODEON\n", style="bold cyan")
    subtitle = Text()
    subtitle.append("O", style="bold cyan")
    subtitle.append("bject ")
    subtitle.append("D", style="bold cyan")
    subtitle.append("etection on ")
    subtitle.append("E", style="bold cyan")
    subtitle.append("arth ")
    subtitle.append("O", style="bold cyan")
    subtitle.append("bservation imagery for a")
    subtitle.append("N", style="bold cyan")
    subtitle.append("tiquity\n")
    version_line = Text(f"v{software_version}  •  Author(s): {author_name}", style="dim")
    console.print()
    console.print(
        Panel(
            Text.assemble(title, subtitle, version_line),
            border_style="cyan", expand=False, padding=(1, 4),
        )
    )
    console.print()


def print_completion_banner(results_path: Path) -> None:
    """Print the final pipeline-complete banner."""
    console.print()
    console.rule("[bold cyan]Pipeline Complete[/bold cyan]", style="cyan")
    print_success(f"Results saved to: [magenta]{results_path}[/magenta]")
    console.print()
