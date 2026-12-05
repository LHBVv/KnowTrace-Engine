"""Fixed calculations over figures the evidence gives (#86, K6 step 1).

Pure and deterministic, with no model and no code execution. ``calculate(op, inputs)`` takes
figures written as the sources write them ("16,883,810.25万元"), each with the evidence text
it was read from, checks every one against that text as the number check does (#29: the same
digits, or a money figure moved between 元, 千元, 万元 and 亿元), and computes in decimal:

- ``yoy`` 同比: (current − previous) ÷ |previous|, as a percentage;
- ``share`` 占比: part ÷ whole, as a percentage;
- ``diff`` 差额: first − second, in the first figure's unit (two percentages: 个百分点);
- ``sum`` 合计: two to eight figures, in the first figure's unit.

Money figures may mix units (they are compared in 元); other figures must share one unit. The
result keeps its formula, so a reader, and the number check's ``derived``, can redo it.
"""

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from kb_agent.grounding.number_check import MONEY, _source_values, classify, figures

OPS = {"yoy": (2, 2), "share": (2, 2), "diff": (2, 2), "sum": (2, 8)}
ERRORS = {"CALC_INVALID", "CALC_NOT_IN_SOURCE", "CALC_UNITS", "CALC_ZERO"}
YUAN = {"元": 1, "千元": 1000, "万元": 10_000, "万": 10_000, "亿元": 100_000_000, "亿": 100_000_000}
PERCENT = Decimal("0.01")


class CalculationError(ValueError):
    def __init__(self, code):
        if code not in ERRORS:
            raise ValueError("Unknown calculation error")
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Calculation:
    op: str
    inputs: tuple[str, ...]  # The figures as written.
    result: str  # "14.32%", or "2,114,449.75万元".
    formula: str  # "(16,883,810.25万元 − 14,769,360.50万元) ÷ 14,769,360.50万元 × 100% = 14.32%"


def _read(written, source):
    """(Figure, exact Decimal) for one input that its source text gives."""
    if type(written) is not str or type(source) is not str or not source.strip():
        raise CalculationError("CALC_INVALID")
    found = figures(written.strip())
    if len(found) != 1 or found[0].text != written.strip():
        raise CalculationError("CALC_INVALID")
    figure = found[0]
    if classify(figure, _source_values([source])) not in {"verbatim", "converted"}:
        raise CalculationError("CALC_NOT_IN_SOURCE")
    digits = re.sub(
        r"[^\d.]", "", figure.text.split(figure.unit)[0] if figure.unit else figure.text
    )
    try:
        value = Decimal(digits)
    except InvalidOperation:
        raise CalculationError("CALC_INVALID") from None
    return figure, -value if figure.signed else value


def _amount(figure, value):
    return value * YUAN[figure.unit] if figure.unit in MONEY else value


def _money(figures_):
    if all(f.unit in MONEY for f in figures_):
        return True
    if len({f.unit for f in figures_}) == 1:
        return False
    raise CalculationError("CALC_UNITS")


def _format(value, unit, decimals):
    quantum = Decimal(1).scaleb(-decimals)
    rounded = value.quantize(quantum, rounding=ROUND_HALF_UP)
    sign = "-" if rounded < 0 else ""
    whole, _, part = f"{abs(rounded):f}".partition(".")
    text = f"{int(whole):,}" + (f".{part}" if part else "")
    return f"{sign}{text}{unit or ''}"


def calculate(op, inputs):
    """A ``Calculation`` from ``inputs``, a list of (figure as written, its evidence text)."""
    if op not in OPS or type(inputs) is not list:
        raise CalculationError("CALC_INVALID")
    low, high = OPS[op]
    if not low <= len(inputs) <= high or any(type(i) is not tuple or len(i) != 2 for i in inputs):
        raise CalculationError("CALC_INVALID")
    read = [_read(written, source) for written, source in inputs]
    shown = [figure.text for figure, _ in read]
    money = _money([figure for figure, _ in read])
    amounts = [_amount(figure, value) if money else value for figure, value in read]
    if op in {"yoy", "share"}:
        base = amounts[1]
        if base == 0:
            raise CalculationError("CALC_ZERO")
        if op == "yoy":
            ratio = (amounts[0] - amounts[1]) / abs(base) * 100
            formula = f"({shown[0]} − {shown[1]}) ÷ {shown[1]} × 100%"
        else:
            ratio = amounts[0] / base * 100
            formula = f"{shown[0]} ÷ {shown[1]} × 100%"
        result = _format(ratio, "%", 2)
    else:
        total = amounts[0] - amounts[1] if op == "diff" else sum(amounts, Decimal(0))
        first = read[0][0]
        if money:
            total /= YUAN[first.unit]
        decimals = max(f.decimals for f, _ in read)
        unit = "个百分点" if op == "diff" and first.unit == "%" else first.unit
        result = _format(total, unit, decimals)
        formula = f" {'−' if op == 'diff' else '+'} ".join(shown)
    return Calculation(op=op, inputs=tuple(shown), result=result, formula=f"{formula} = {result}")
