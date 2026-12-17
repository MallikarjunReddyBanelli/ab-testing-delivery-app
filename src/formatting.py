"""One set of number formats shared by the CLI, the evidence pack, the memo and the dashboard.

Using the same formatter everywhere matters: the AI grounding check compares numbers in the
memo against these exact renderings.
"""

from __future__ import annotations

import math


def rate(value: float, decimals: int = 2) -> str:
    """0.40543 -> '40.54%'."""
    return f"{value * 100:.{decimals}f}%"


def pp(value: float, decimals: int = 2) -> str:
    """Absolute difference between two rates, in percentage points: 0.0136 -> '+1.36 pp'."""
    return f"{value * 100:+.{decimals}f} pp"


def pct(value: float, decimals: int = 2) -> str:
    """Relative change: 0.0346 -> '+3.46%'."""
    return f"{value * 100:+.{decimals}f}%"


def usd(value: float, decimals: int = 2, signed: bool = False) -> str:
    sign = ("+" if value >= 0 else "-") if signed else ("-" if value < 0 else "")
    return f"{sign}${abs(value):,.{decimals}f}"


def mins(value: float, decimals: int = 2, signed: bool = False) -> str:
    return f"{value:+.{decimals}f} min" if signed else f"{value:.{decimals}f} min"


def count(value: float) -> str:
    return f"{round(value):,}"


def p_value(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def number(value: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}"


def level(unit: str, value: float) -> str:
    """Format a metric level (a variant's value) for its unit."""
    if unit == "rate":
        return rate(value)
    if unit == "usd":
        return usd(value)
    if unit == "mins":
        return mins(value)
    if unit == "number":
        return f"{value:.3f}"
    return count(value)


def diff(unit: str, value: float) -> str:
    """Format a treatment-minus-control difference for its unit."""
    if unit == "rate":
        return pp(value)
    if unit == "usd":
        return usd(value, signed=True)
    if unit == "mins":
        return mins(value, signed=True)
    if unit == "number":
        return f"{value:+.3f}"
    return f"{value:+,.2f}"


def share(value: float) -> str:
    """A proportion shown without needless decimals: 0.95 -> '95%', 0.2032 -> '20.32%'."""
    scaled = value * 100
    return f"{scaled:.0f}%" if abs(scaled - round(scaled)) < 1e-9 else f"{scaled:.2f}%"


def trimmed(value: float, decimals: int = 4) -> str:
    """0.05 -> '0.05', 0.001 -> '0.001', 40.8412 -> '40.8412'."""
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return text or "0"


def by_unit(unit: str, value: float) -> str:
    """Render a value for any evidence-pack unit."""
    renderers = {
        "rate": rate,
        "pp": pp,
        "pct": pct,
        "share": share,
        "usd": usd,
        "usd_diff": lambda v: usd(v, signed=True),
        "mins": mins,
        "mins_diff": lambda v: mins(v, signed=True),
        "count": count,
        "p_value": p_value,
        "days": lambda v: f"{round(v)} days",
        "number": trimmed,
    }
    return renderers[unit](value)


def p_text(value: float) -> str:
    """'p = 0.0123', or 'p < 0.0001' for tiny p-values."""
    shown = p_value(value)
    return f"p < {shown[1:]}" if shown.startswith("<") else f"p = {shown}"
