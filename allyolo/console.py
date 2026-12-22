"""Terminal output. Uses `rich` when it is installed, plain text otherwise."""
import sys

try:
    from rich.console import Console
    from rich.table import Table
    from rich import box as _box

    _con = Console(highlight=False)
    RICH = True
except Exception:  # pragma: no cover
    _con = None
    RICH = False


def info(msg):
    _con.print(msg) if RICH else print(_strip(msg))


def ok(msg):
    _con.print(f"[green]✓[/] {msg}") if RICH else print(f"OK  {_strip(msg)}")


def warn(msg):
    _con.print(f"[yellow]![/] {msg}") if RICH else print(f"WARN {_strip(msg)}", file=sys.stderr)


def err(msg):
    _con.print(f"[red]✗[/] {msg}") if RICH else print(f"ERROR {_strip(msg)}", file=sys.stderr)


def rule(title=""):
    _con.rule(f"[bold]{title}") if RICH else print(f"\n==== {_strip(title)} ====")


def kv(pairs, title=None):
    """Print aligned key / value lines."""
    if title:
        rule(title)
    w = max((len(k) for k, _ in pairs), default=0)
    for k, v in pairs:
        info(f"  [dim]{k.ljust(w)}[/]  {v}" if RICH else f"  {k.ljust(w)}  {v}")


def table(headers, rows, title=None, align=None):
    if RICH:
        t = Table(title=title, box=_box.SIMPLE_HEAVY, header_style="bold", title_justify="left")
        for i, h in enumerate(headers):
            t.add_column(h, justify=(align[i] if align else "left"))
        for r in rows:
            t.add_row(*[str(c) for c in r])
        _con.print(t)
    else:
        if title:
            print(title)
        cols = [[str(h)] + [_strip(str(r[i])) for r in rows] for i, h in enumerate(headers)]
        w = [max(len(c) for c in col) for col in cols]
        print("  ".join(str(h).ljust(w[i]) for i, h in enumerate(headers)))
        print("  ".join("-" * x for x in w))
        for r in rows:
            print("  ".join(_strip(str(c)).ljust(w[i]) for i, c in enumerate(r)))


def _strip(s):
    import re
    return re.sub(r"\[/?[a-z ]*\]", "", str(s))


def esc(s):
    """Escape user text (paths, names) so rich does not read [..] as markup."""
    if RICH:
        from rich.markup import escape
        return escape(str(s))
    return str(s)
