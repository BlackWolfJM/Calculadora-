"""Validación de límites y evaluación de integrales definidas con singularidades."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import sympy as sp
from sympy.calculus.util import continuous_domain

from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter

DefiniteStatus = Literal["ok", "improper_convergent", "divergent", "unevaluated"]


@dataclass(frozen=True)
class DefiniteEvaluation:
    """Resultado estructurado de una integral definida sobre [lower, upper]."""

    status: DefiniteStatus
    value: sp.Expr | None = None
    singularities: tuple[sp.Expr, ...] = ()
    warnings: tuple[str, ...] = ()
    reason: str | None = None


def parse_safe_real_bound(
    raw: object,
    parser: MathParser | None = None,
    adapter: SympyAdapter | None = None,
) -> sp.Expr:
    """Convierte un límite de integración usando únicamente MathParser + SympyAdapter.

    Nunca ejecuta `sympy.sympify()` sobre cadenas arbitrarias de usuario.
    """
    if isinstance(raw, bool):
        raise ValueError(
            "El límite de integración debe ser un número o expresión real."
        )

    expr: sp.Expr
    if isinstance(raw, int):
        expr = sp.Integer(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise ValueError("El límite de integración debe ser un número real finito.")
        expr = sp.nsimplify(raw, rational=False)
    elif isinstance(raw, sp.Expr):
        expr = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("El límite de integración no puede estar vacío.")
        active_parser = parser or MathParser()
        active_adapter = adapter or SympyAdapter()
        ast_node = active_parser.parse(text)
        expr = active_adapter.ast_to_sympy(ast_node)
    else:
        raise ValueError("Tipo de límite de integración no soportado.")

    if expr.free_symbols:
        raise ValueError(
            "Los límites de integración deben ser constantes reales sin variables."
        )
    if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        raise ValueError("Los límites de integración deben ser reales y finitos.")
    if expr.is_real is not True or expr.is_finite is not True:
        raise ValueError("Los límites de integración deben evaluar a un real finito.")
    return sp.simplify(expr)


def _is_finite_real(expr: sp.Expr) -> bool:
    if expr.has(sp.Integral, sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        return False
    if expr.is_real is True and expr.is_finite is True:
        return True
    try:
        numeric = complex(expr.evalf(25))
        return math.isfinite(numeric.real) and abs(numeric.imag) < 1e-12
    except Exception:
        return False


def _collect_interval_singularities(
    expr: sp.Expr,
    var: sp.Symbol,
    low: sp.Expr,
    high: sp.Expr,
) -> tuple[list[sp.Expr], list[sp.Expr], bool]:
    """Localiza singularidades interiores y de frontera en [low, high].

    Devuelve (interior_points, endpoint_points, domain_has_gap_interval).
    """
    closed_interval = sp.Interval(low, high)
    open_interval = sp.Interval.open(low, high)

    try:
        cont = continuous_domain(expr, var, closed_interval)
    except Exception:
        cont = closed_interval

    complement = closed_interval - cont
    candidates: set[sp.Expr] = set()
    has_gap_interval = False

    def _collect_from_set(target: sp.Set) -> None:
        nonlocal has_gap_interval
        if target is sp.EmptySet:
            return
        if isinstance(target, sp.FiniteSet):
            for item in target:
                if item.is_real is True and item.is_finite is True:
                    candidates.add(sp.simplify(item))
            return
        if isinstance(target, sp.Union):
            for part in target.args:
                _collect_from_set(part)
            return
        if isinstance(target, sp.Interval):
            if target.measure != 0:
                has_gap_interval = True
            else:
                candidates.add(sp.simplify(target.start))
            return
        has_gap_interval = True

    _collect_from_set(complement)

    # Respaldo explícito sobre ceros del denominador
    try:
        _, denom = sp.fraction(sp.together(expr))
        if denom != 1 and denom.has(var):
            denom_zeros = sp.solveset(denom, var, domain=closed_interval)
            _collect_from_set(denom_zeros)
    except Exception:
        pass

    interior: list[sp.Expr] = []
    endpoints: list[sp.Expr] = []
    for pt in candidates:
        if sp.simplify(pt - low) == 0 or sp.simplify(pt - high) == 0:
            endpoints.append(pt)
        elif open_interval.contains(pt) is sp.S.true:
            interior.append(pt)

    interior.sort(key=lambda val: float(val.evalf()))
    endpoints.sort(key=lambda val: float(val.evalf()))
    return interior, endpoints, has_gap_interval


def interval_is_continuous(
    expr: sp.Expr,
    var: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
) -> bool:
    """Indica si `expr` es continua en el intervalo cerrado [min(a,b), max(a,b)]."""
    if sp.simplify(lower - upper) == 0:
        try:
            return _is_finite_real(expr.subs(var, lower))
        except Exception:
            return False
    low, high = (lower, upper) if (lower <= upper) is sp.S.true else (upper, lower)
    interior, endpoints, has_gap = _collect_interval_singularities(expr, var, low, high)
    return not interior and not endpoints and not has_gap


def evaluate_definite_integral(
    expr: sp.Expr,
    var: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
) -> DefiniteEvaluation:
    """Evalúa ∫[lower, upper] expr d(var) con detección de polos y divergencia."""
    if sp.simplify(lower - upper) == 0:
        try:
            at_point = expr.subs(var, lower)
            if not _is_finite_real(at_point):
                return DefiniteEvaluation(
                    status="divergent",
                    singularities=(lower,),
                    reason=(
                        "La función presenta una singularidad en el punto "
                        f"{sp.latex(lower)}."
                    ),
                )
        except Exception:
            return DefiniteEvaluation(
                status="divergent",
                singularities=(lower,),
                reason="La función no está definida en el límite indicado.",
            )
        return DefiniteEvaluation(status="ok", value=sp.Integer(0))

    inverted = (lower > upper) is sp.S.true
    low, high = (upper, lower) if inverted else (lower, upper)
    sign = sp.Integer(-1) if inverted else sp.Integer(1)

    interior, endpoints, has_gap = _collect_interval_singularities(expr, var, low, high)

    if has_gap:
        return DefiniteEvaluation(
            status="divergent",
            singularities=tuple(interior + endpoints),
            reason=(
                "La integral definida no está definida en los reales porque el "
                "integrando carece de dominio real en parte del intervalo."
            ),
        )

    if interior:
        split_points = [low, *interior, high]
        total = sp.Integer(0)
        for left_pt, right_pt in zip(split_points[:-1], split_points[1:]):
            part = sp.integrate(expr, (var, left_pt, right_pt))
            if part.has(sp.Integral):
                return DefiniteEvaluation(
                    status="divergent",
                    singularities=tuple(interior),
                    reason=(
                        "La integral definida diverge o no se puede confirmar su "
                        "convergencia por una singularidad interior en el intervalo."
                    ),
                )
            if not _is_finite_real(part):
                pts_txt = ", ".join(str(p) for p in interior)
                return DefiniteEvaluation(
                    status="divergent",
                    singularities=tuple(interior),
                    reason=(
                        "La integral definida diverge: existe una singularidad "
                        f"interior en {var} = {pts_txt} dentro de [{low}, {high}]."
                    ),
                )
            total += part

        value = sp.simplify(sign * total)
        pts_txt = ", ".join(str(p) for p in interior)
        return DefiniteEvaluation(
            status="improper_convergent",
            value=value,
            singularities=tuple(interior),
            warnings=(
                "Integral impropia convergente: el integrando presenta una "
                f"singularidad integrable en {var} = {pts_txt}.",
            ),
        )

    if endpoints:
        raw_val = sp.integrate(expr, (var, low, high))
        if raw_val.has(sp.Integral):
            return DefiniteEvaluation(
                status="unevaluated",
                singularities=tuple(endpoints),
                warnings=(
                    "Integral impropia en un extremo del intervalo sin forma cerrada.",
                ),
            )
        if not _is_finite_real(raw_val):
            pts_txt = ", ".join(str(p) for p in endpoints)
            return DefiniteEvaluation(
                status="divergent",
                singularities=tuple(endpoints),
                reason=(
                    "La integral impropia diverge debido a una singularidad "
                    f"en el extremo {var} = {pts_txt}."
                ),
            )
        pts_txt = ", ".join(str(p) for p in endpoints)
        return DefiniteEvaluation(
            status="improper_convergent",
            value=sp.simplify(sign * raw_val),
            singularities=tuple(endpoints),
            warnings=(
                "Integral impropia convergente: presenta una singularidad "
                f"integrable en el extremo {var} = {pts_txt}.",
            ),
        )

    raw_val = sp.integrate(expr, (var, lower, upper))
    if raw_val.has(sp.Integral):
        return DefiniteEvaluation(
            status="unevaluated",
            warnings=(
                "No se encontró una forma cerrada exacta para esta integral definida.",
            ),
        )
    if not _is_finite_real(raw_val):
        return DefiniteEvaluation(
            status="divergent",
            reason=(
                "La integral definida diverge o no produce un valor real finito "
                "en el intervalo indicado."
            ),
        )
    return DefiniteEvaluation(status="ok", value=sp.simplify(raw_val))
