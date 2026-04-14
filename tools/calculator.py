"""
Calculator tool — safe symbolic + numeric computation using SymPy.
Handles arithmetic, algebra, calculus, statistics, and unit conversions.
Never uses eval() — fully sandboxed via SymPy parsing.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

import sympy as sp
from loguru import logger
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


@dataclass
class CalcResult:
    expression: str
    result: Any
    result_str: str
    numeric: float | None = None
    steps: list[str] | None = None
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None

    def __str__(self) -> str:
        if not self.success:
            return f"Error evaluating {self.expression!r}: {self.error}"
        out = f"Expression: {self.expression}\nResult: {self.result_str}"
        if self.numeric is not None and str(self.numeric) != self.result_str:
            out += f" ≈ {self.numeric:.6g}"
        if self.steps:
            out += "\nSteps:\n" + "\n".join(f"  {s}" for s in self.steps)
        return out


TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

SAFE_LOCALS: dict[str, Any] = {
    name: getattr(sp, name)
    for name in dir(sp)
    if not name.startswith("_")
}
SAFE_LOCALS.update(
    {
        "e": sp.E,
        "pi": sp.pi,
        "inf": sp.oo,
        "oo": sp.oo,
        "I": sp.I,
        "sqrt": sp.sqrt,
        "log": sp.log,
        "ln": sp.log,
        "exp": sp.exp,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "atan2": sp.atan2,
        "abs": sp.Abs,
        "factorial": sp.factorial,
        "gcd": sp.gcd,
        "lcm": sp.lcm,
        "ceiling": sp.ceiling,
        "floor": sp.floor,
        "round": sp.Float,
        "Rational": sp.Rational,
        "diff": sp.diff,
        "integrate": sp.integrate,
        "limit": sp.limit,
        "solve": sp.solve,
        "simplify": sp.simplify,
        "expand": sp.expand,
        "factor": sp.factor,
        "Matrix": sp.Matrix,
        "series": sp.series,
    }
)


class CalculatorTool:
    """
    Multi-mode calculator:
      - Arithmetic & algebra (sympy symbolic)
      - Calculus: differentiation, integration, limits
      - Equation solving
      - Statistics on lists
      - Unit conversions

    Usage:
        calc = CalculatorTool()
        result = calc.run("diff(x**3 + 2*x, x)")
        print(result)
    """

    def run(self, expression: str) -> CalcResult:
        expr = expression.strip()
        logger.info(f"Calculator: {expr!r}")

        # Route to specialised handlers first
        if self._is_stats(expr):
            return self._handle_stats(expr)
        if self._is_unit_conversion(expr):
            return self._handle_unit_conversion(expr)
        if "=" in expr and not expr.startswith("solve"):
            return self._handle_equation(expr)

        return self._eval_symbolic(expr)

    # ------------------------------------------------------------------
    # Symbolic eval
    # ------------------------------------------------------------------

    def _eval_symbolic(self, expr: str) -> CalcResult:
        try:
            result = parse_expr(
                expr,
                local_dict=SAFE_LOCALS,
                transformations=TRANSFORMATIONS,
            )
            result = sp.simplify(result)
            numeric = None
            try:
                n = complex(result.evalf())
                if n.imag == 0:
                    numeric = float(n.real)
            except Exception:
                pass

            return CalcResult(
                expression=expr,
                result=result,
                result_str=str(result),
                numeric=numeric,
            )
        except Exception as exc:
            logger.warning(f"Symbolic eval failed for {expr!r}: {exc}")
            return CalcResult(
                expression=expr,
                result=None,
                result_str="",
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Equation solving  (e.g. "x**2 - 4 = 0")
    # ------------------------------------------------------------------

    def _handle_equation(self, expr: str) -> CalcResult:
        try:
            lhs_str, rhs_str = expr.split("=", 1)
            lhs = parse_expr(lhs_str, local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
            rhs = parse_expr(rhs_str, local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
            equation = sp.Eq(lhs, rhs)
            free = list(equation.free_symbols)
            if not free:
                truth = sp.simplify(lhs - rhs) == 0
                return CalcResult(
                    expression=expr,
                    result=truth,
                    result_str=str(truth),
                )
            var = sorted(free, key=str)[0]
            solutions = sp.solve(equation, var)
            result_str = f"{var} = {', '.join(str(s) for s in solutions)}"
            steps = [
                f"Equation: {equation}",
                f"Solving for: {var}",
                f"Solutions: {solutions}",
            ]
            return CalcResult(
                expression=expr,
                result=solutions,
                result_str=result_str,
                steps=steps,
            )
        except Exception as exc:
            return CalcResult(expression=expr, result=None, result_str="", error=str(exc))

    # ------------------------------------------------------------------
    # Statistics  (e.g. "stats([1, 2, 3, 4, 5])")
    # ------------------------------------------------------------------

    def _is_stats(self, expr: str) -> bool:
        return bool(re.match(r"^stats\s*\(", expr, re.I))

    def _handle_stats(self, expr: str) -> CalcResult:
        try:
            inner = re.search(r"\((.+)\)", expr, re.S)
            if not inner:
                raise ValueError("Could not parse list from stats()")
            data = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", inner.group(1))]
            n = len(data)
            mean = statistics.mean(data)
            median = statistics.median(data)
            std = statistics.stdev(data) if n > 1 else 0.0
            result_str = (
                f"n={n}, mean={mean:.4g}, median={median:.4g}, "
                f"stdev={std:.4g}, min={min(data)}, max={max(data)}"
            )
            return CalcResult(expression=expr, result=data, result_str=result_str)
        except Exception as exc:
            return CalcResult(expression=expr, result=None, result_str="", error=str(exc))

    # ------------------------------------------------------------------
    # Unit conversions  (e.g. "100 km to miles")
    # ------------------------------------------------------------------

    CONVERSIONS: dict[tuple[str, str], float] = {
        ("km", "miles"): 0.621371,
        ("miles", "km"): 1.60934,
        ("kg", "lbs"): 2.20462,
        ("lbs", "kg"): 0.453592,
        ("m", "ft"): 3.28084,
        ("ft", "m"): 0.3048,
        ("c", "f"): None,  # special case
        ("f", "c"): None,
        ("l", "gal"): 0.264172,
        ("gal", "l"): 3.78541,
        ("mph", "kph"): 1.60934,
        ("kph", "mph"): 0.621371,
    }

    def _is_unit_conversion(self, expr: str) -> bool:
        return bool(re.search(r"\bto\b", expr, re.I))

    def _handle_unit_conversion(self, expr: str) -> CalcResult:
        try:
            m = re.match(r"([\d.]+)\s*(\w+)\s+to\s+(\w+)", expr, re.I)
            if not m:
                raise ValueError("Format: <value> <unit> to <unit>")
            value, from_u, to_u = float(m.group(1)), m.group(2).lower(), m.group(3).lower()

            key = (from_u, to_u)
            if key == ("c", "f"):
                result = value * 9 / 5 + 32
            elif key == ("f", "c"):
                result = (value - 32) * 5 / 9
            elif key in self.CONVERSIONS:
                factor = self.CONVERSIONS[key]
                if factor is None:
                    raise ValueError("Unsupported conversion")
                result = value * factor
            else:
                raise ValueError(f"Unknown conversion: {from_u} → {to_u}")

            result_str = f"{value} {from_u} = {result:.6g} {to_u}"
            return CalcResult(
                expression=expr,
                result=result,
                result_str=result_str,
                numeric=result,
            )
        except Exception as exc:
            return CalcResult(expression=expr, result=None, result_str="", error=str(exc))