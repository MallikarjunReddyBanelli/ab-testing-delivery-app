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
    return count(value)


def diff(unit: str, value: float) -> str:
    """Format a treatment-minus-control difference for its unit."""
    if unit == "rate":
        return pp(value)
    if unit == "usd":
        return usd(value, signed=True)
    if unit == "mins":
        return mins(value, signed=True)
    return f"{value:+,.2f}"
