"""Modelado y validación de regiones 2D/3D y cambio de orden de integración.

Implementa:
- Validación estricta de dependencia triangular en límites iterados 2D y 3D.
- Representación simbólica de regiones 2D (Tipo I / Tipo II).
- Inversión automática del orden de integración con división en subregiones
  cuando la proyección o las curvas frontera lo requieren.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import sympy as sp

RegionKind = Literal["type_1", "type_2", "general"]


@dataclass(frozen=True)
class BoundSpec:
    """Límite de integración estructurado `[var, lower, upper]`."""

    var: sp.Symbol
    lower: sp.Expr
    upper: sp.Expr


@dataclass(frozen=True)
class Region2D:
    """Región plana `outer_lower <= outer_var <= outer_upper`,
    `inner_lower(outer_var) <= inner_var <= inner_upper(outer_var)`.
    """

    inner_var: sp.Symbol
    outer_var: sp.Symbol
    inner_lower: sp.Expr
    inner_upper: sp.Expr
    outer_lower: sp.Expr
    outer_upper: sp.Expr

    @property
    def kind(self) -> RegionKind:
        if self.outer_var.name == "x" and self.inner_var.name == "y":
            return "type_1"
        if self.outer_var.name == "y" and self.inner_var.name == "x":
            return "type_2"
        return "general"

    def inequality_text(self) -> str:
        return (
            f"{self.outer_lower} <= {self.outer_var} <= {self.outer_upper}, "
            f"{self.inner_lower} <= {self.inner_var} <= {self.inner_upper}"
        )

    def inequality_latex(self) -> str:
        return (
            rf"{sp.latex(self.outer_lower)} \le {sp.latex(self.outer_var)} "
            rf"\le {sp.latex(self.outer_upper)},\; "
            rf"{sp.latex(self.inner_lower)} \le {sp.latex(self.inner_var)} "
            rf"\le {sp.latex(self.inner_upper)}"
        )

    def integral_latex(self, integrand: sp.Expr | None = None) -> str:
        body = (
            sp.latex(integrand)
            if integrand is not None
            else rf"f({sp.latex(self.outer_var)}, {sp.latex(self.inner_var)})"
        )
        return (
            rf"\int_{{{sp.latex(self.outer_lower)}}}^{{{sp.latex(self.outer_upper)}}} "
            rf"\int_{{{sp.latex(self.inner_lower)}}}^{{{sp.latex(self.inner_upper)}}} "
            rf"{body}\, d{sp.latex(self.inner_var)}\, d{sp.latex(self.outer_var)}"
        )


def expr_to_finite_float(expr: sp.Expr) -> float | None:
    """Evalúa una expresión constante a `float` finito, o `None` si es simbólica."""
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(25))
    except Exception:
        return None
    if abs(val.imag) > 1e-9 or not math.isfinite(val.real):
        return None
    return float(val.real)


def validate_iterated_bounds(
    bounds: Sequence[BoundSpec],
    *,
    allow_external_params: bool = False,
) -> None:
    """Valida unicidad de variables y dependencia triangular estricta.

    `bounds[0]` es el límite más interno y `bounds[-1]` el más externo.
    Cada límite `bounds[i]` solo puede depender de las variables en `bounds[i+1:]`.
    """
    if not bounds:
        raise ValueError("Se requiere al menos un límite de integración.")

    seen: set[sp.Symbol] = set()
    for b in bounds:
        if b.var in seen:
            raise ValueError(
                f"La variable de integración '{b.var.name}' aparece repetida."
            )
        seen.add(b.var)

    all_vars = {b.var for b in bounds}
    for idx, b in enumerate(bounds):
        allowed_outer = {other.var for other in bounds[idx + 1 :]}
        forbidden_inner = all_vars - allowed_outer
        for endpoint_name, expr in (("inferior", b.lower), ("superior", b.upper)):
            if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
                raise ValueError(
                    f"El límite {endpoint_name} de '{b.var.name}' debe ser real finito."
                )
            syms = expr.free_symbols
            if b.var in syms:
                raise ValueError(
                    f"El límite {endpoint_name} de '{b.var.name}' no puede "
                    f"depender de la propia '{b.var.name}'."
                )
            bad_inner = syms & forbidden_inner
            if bad_inner:
                bad_names = ", ".join(sorted(s.name for s in bad_inner))
                raise ValueError(
                    f"Dependencia inválida en el límite {endpoint_name} de "
                    f"'{b.var.name}': no puede depender de variables internas "
                    f"({bad_names})."
                )
            if not allow_external_params:
                extra = syms - allowed_outer
                if extra:
                    extra_names = ", ".join(sorted(s.name for s in extra))
                    if not allowed_outer:
                        raise ValueError(
                            f"El límite exterior {endpoint_name} de '{b.var.name}' "
                            f"debe ser constante (contiene: {extra_names})."
                        )
                    allowed_names = ", ".join(sorted(s.name for s in allowed_outer))
                    raise ValueError(
                        f"El límite {endpoint_name} de '{b.var.name}' solo puede "
                        f"depender de {{{allowed_names}}} (contiene: {extra_names})."
                    )


def _dedupe_sorted_exprs(values: Sequence[sp.Expr]) -> list[sp.Expr]:
    """Ordena y elimina duplicados reales finitos preservando forma exacta."""
    pairs: list[tuple[float, sp.Expr]] = []
    for raw in values:
        simp = sp.simplify(raw)
        num = expr_to_finite_float(simp)
        if num is None:
            continue
        pairs.append((num, simp))
    pairs.sort(key=lambda item: item[0])

    unique: list[tuple[float, sp.Expr]] = []
    for num, expr in pairs:
        if not unique:
            unique.append((num, expr))
            continue
        prev_num, prev_expr = unique[-1]
        if abs(num - prev_num) < 1e-9:
            try:
                if sp.simplify(expr - prev_expr) == 0:
                    continue
            except Exception:
                continue
            continue
        unique.append((num, expr))
    return [expr for _, expr in unique]


def _real_solutions_in_interval(
    expr: sp.Expr,
    var: sp.Symbol,
    lo_num: float,
    hi_num: float,
    *,
    strict: bool = True,
) -> list[sp.Expr]:
    """Encuentra raíces reales de `expr = 0` en `(lo, hi)` o `[lo, hi]`."""
    if var not in expr.free_symbols:
        return []
    tol = 1e-9
    try:
        sols = sp.solve(sp.Eq(expr, 0), var)
    except Exception:
        sols = []
    found: list[sp.Expr] = []
    for sol in sols:
        num = expr_to_finite_float(sol)
        if num is None:
            continue
        if strict:
            if lo_num + tol < num < hi_num - tol:
                found.append(sp.simplify(sol))
        else:
            if lo_num - tol <= num <= hi_num + tol:
                found.append(sp.simplify(sol))
    return _dedupe_sorted_exprs(found)


def _split_abs_subintervals(
    g1: sp.Expr,
    g2: sp.Expr,
    u: sp.Symbol,
    a: sp.Expr,
    b: sp.Expr,
) -> list[tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]]:
    """Divide `[a, b]` en subintervalos donde cualquier `Abs(...)` es suave."""
    a_num = expr_to_finite_float(a)
    b_num = expr_to_finite_float(b)
    assert a_num is not None and b_num is not None

    kinks: list[sp.Expr] = [a, b]
    for fn in (g1, g2):
        for abs_node in fn.atoms(sp.Abs):
            kinks.extend(
                _real_solutions_in_interval(abs_node.args[0], u, a_num, b_num)
            )
    pts = _dedupe_sorted_exprs(kinks)
    if len(pts) < 2:
        return [(a, b, g1, g2)]

    pieces: list[tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]] = []
    for left, right in zip(pts[:-1], pts[1:]):
        mid = sp.simplify((left + right) / 2)
        s1 = _resolve_abs_at_midpoint(g1, u, mid)
        s2 = _resolve_abs_at_midpoint(g2, u, mid)
        pieces.append((left, right, s1, s2))
    return pieces


def _resolve_abs_at_midpoint(expr: sp.Expr, u: sp.Symbol, mid: sp.Expr) -> sp.Expr:
    """Reemplaza cada `Abs(arg)` por `arg` o `-arg` según el signo en `mid`."""
    out = expr
    for abs_node in list(out.atoms(sp.Abs)):
        inner = abs_node.args[0]
        val = expr_to_finite_float(inner.subs(u, mid))
        if val is None:
            continue
        replacement = inner if val >= 0 else -inner
        out = out.subs(abs_node, replacement)
    return sp.simplify(out)


def _invert_curve(expr: sp.Expr, u: sp.Symbol, v: sp.Symbol) -> list[sp.Expr]:
    """Resuelve `expr(u) = v` para `u` en términos de `v`."""
    if u not in expr.free_symbols:
        return []
    try:
        sols = sp.solve(sp.Eq(expr, v), u)
    except Exception:
        return []
    branches: list[sp.Expr] = []
    for sol in sols:
        if sol.has(sp.I, sp.LambertW, sp.CRootOf):
            continue
        branches.append(sp.simplify(sol))
    return branches


def _eval_piece_bounds_at_u(
    smooth_pieces: list[tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]],
    u: sp.Symbol,
    u_val: float,
) -> tuple[float, float] | None:
    """Evalúa `(g1(u_val), g2(u_val))` en el subintervalo suave correspondiente."""
    tol = 1e-9
    for left, right, s1, s2 in smooth_pieces:
        l_num = expr_to_finite_float(left)
        r_num = expr_to_finite_float(right)
        if l_num is None or r_num is None:
            continue
        if l_num - tol <= u_val <= r_num + tol:
            y1 = expr_to_finite_float(s1.subs(u, sp.Float(u_val)))
            y2 = expr_to_finite_float(s2.subs(u, sp.Float(u_val)))
            if y1 is None or y2 is None:
                return None
            return (y1, y2)
    return None


def invert_region_2d(region: Region2D) -> tuple[Region2D, ...]:
    """Invierte una región 2D de `(inner, outer)` a `(outer, inner)`.

    Divide automáticamente en una o varias subregiones disjuntas cuando las
    fronteras cambian a lo largo de la proyección en el nuevo eje exterior.
    """
    u = region.outer_var
    v = region.inner_var
    a, b = sp.simplify(region.outer_lower), sp.simplify(region.outer_upper)
    g1, g2 = sp.simplify(region.inner_lower), sp.simplify(region.inner_upper)

    a_num = expr_to_finite_float(a)
    b_num = expr_to_finite_float(b)
    if a_num is None or b_num is None:
        raise ValueError(
            "Para cambiar el orden de integración, los límites exteriores "
            "deben ser constantes numéricas finitas."
        )
    if a_num >= b_num - 1e-12:
        raise ValueError(
            "El límite exterior inferior debe ser estrictamente menor que el superior."
        )

    # Caso rápido: rectángulo
    if u not in g1.free_symbols and u not in g2.free_symbols:
        g1_num = expr_to_finite_float(g1)
        g2_num = expr_to_finite_float(g2)
        if g1_num is not None and g2_num is not None and g1_num >= g2_num - 1e-12:
            raise ValueError(
                "El límite interior inferior debe ser menor que el superior."
            )
        return (
            Region2D(
                inner_var=u,
                outer_var=v,
                inner_lower=a,
                inner_upper=b,
                outer_lower=g1,
                outer_upper=g2,
            ),
        )

    smooth_pieces = _split_abs_subintervals(g1, g2, u, a, b)

    # 1. Validar orientación g1 <= g2 y recolectar valores críticos de v
    v_crit_raw: list[sp.Expr] = []
    candidate_branches: list[sp.Expr] = [a, b]

    for left, right, s1, s2 in smooth_pieces:
        l_num = expr_to_finite_float(left)
        r_num = expr_to_finite_float(right)
        assert l_num is not None and r_num is not None

        u_crit: list[sp.Expr] = [left, right]
        u_crit.extend(_real_solutions_in_interval(sp.diff(s1, u), u, l_num, r_num))
        u_crit.extend(_real_solutions_in_interval(sp.diff(s2, u), u, l_num, r_num))
        u_crit.extend(_real_solutions_in_interval(s2 - s1, u, l_num, r_num))
        u_pts = _dedupe_sorted_exprs(u_crit)

        # Comprobar que g1 <= g2 en cada subintervalo entre puntos críticos
        for p_l, p_r in zip(u_pts[:-1], u_pts[1:]):
            mid = sp.simplify((p_l + p_r) / 2)
            v1_mid = expr_to_finite_float(s1.subs(u, mid))
            v2_mid = expr_to_finite_float(s2.subs(u, mid))
            if v1_mid is None or v2_mid is None:
                raise ValueError(
                    "Las curvas frontera no son reales finitas en el intervalo."
                )
            if v1_mid > v2_mid + 1e-9:
                raise ValueError(
                    "El límite inferior supera al superior en parte del dominio; "
                    "verifica el orden de las fronteras."
                )

        for pt in u_pts:
            v_crit_raw.append(sp.simplify(s1.subs(u, pt)))
            v_crit_raw.append(sp.simplify(s2.subs(u, pt)))

        candidate_branches.extend([left, right])
        candidate_branches.extend(_invert_curve(s1, u, v))
        candidate_branches.extend(_invert_curve(s2, u, v))

    v_crit = _dedupe_sorted_exprs(v_crit_raw)
    if len(v_crit) < 2:
        raise ValueError(
            "La región degenerada tiene área nula; no se puede invertir el orden."
        )

    # Deduplicar ramas candidatas simbólicamente
    unique_branches: list[sp.Expr] = []
    for br in candidate_branches:
        if not any(sp.simplify(br - existing) == 0 for existing in unique_branches):
            unique_branches.append(br)

    # 2. Para cada franja [c_k, c_{k+1}] en v, encontrar los intervalos interiores de u
    raw_pieces: list[Region2D] = []
    tol = 1e-8
    for c_lo, c_hi in zip(v_crit[:-1], v_crit[1:]):
        c_lo_num = expr_to_finite_float(c_lo)
        c_hi_num = expr_to_finite_float(c_hi)
        assert c_lo_num is not None and c_hi_num is not None
        if c_hi_num - c_lo_num < 1e-11:
            continue

        v_mid = sp.simplify((c_lo + c_hi) / 2)
        v_mid_num = 0.5 * (c_lo_num + c_hi_num)

        # Evaluar ramas candidatas en v_mid
        evaluated: list[tuple[float, int, sp.Expr]] = []
        for br in unique_branches:
            u_val = expr_to_finite_float(br.subs(v, v_mid))
            if u_val is None:
                continue
            if not (a_num - tol <= u_val <= b_num + tol):
                continue
            # Verificar que la rama pertenezca realmente a una frontera activa en v_mid
            is_const = v not in br.free_symbols
            if not is_const:
                bounds_at_u = _eval_piece_bounds_at_u(smooth_pieces, u, u_val)
                if bounds_at_u is None:
                    continue
                y1_at_u, y2_at_u = bounds_at_u
                if (
                    abs(y1_at_u - v_mid_num) > 1e-6
                    and abs(y2_at_u - v_mid_num) > 1e-6
                ):
                    continue
            complexity = 0 if is_const else len(str(br))
            evaluated.append((u_val, complexity, br))

        evaluated.sort(key=lambda item: (item[0], item[1]))
        dedup_u: list[tuple[float, sp.Expr]] = []
        for u_val, _comp, br in evaluated:
            if dedup_u and abs(u_val - dedup_u[-1][0]) < 1e-7:
                continue
            dedup_u.append((u_val, br))

        # Determinar qué subintervalos (u_r, u_{r+1}) pertenecen al interior de D
        interior_spans: list[tuple[sp.Expr, sp.Expr]] = []
        for (u_l_num, br_l), (u_r_num, br_r) in zip(dedup_u[:-1], dedup_u[1:]):
            if u_r_num - u_l_num < 1e-9:
                continue
            u_test = 0.5 * (u_l_num + u_r_num)
            if not (a_num < u_test < b_num):
                continue
            bounds_at_test = _eval_piece_bounds_at_u(smooth_pieces, u, u_test)
            if bounds_at_test is None:
                continue
            y1_t, y2_t = bounds_at_test
            if y1_t < v_mid_num < y2_t:
                if (
                    interior_spans
                    and sp.simplify(interior_spans[-1][1] - br_l) == 0
                ):
                    interior_spans[-1] = (interior_spans[-1][0], br_r)
                else:
                    interior_spans.append((br_l, br_r))

        for lo_br, hi_br in interior_spans:
            raw_pieces.append(
                Region2D(
                    inner_var=u,
                    outer_var=v,
                    inner_lower=sp.simplify(lo_br),
                    inner_upper=sp.simplify(hi_br),
                    outer_lower=c_lo,
                    outer_upper=c_hi,
                )
            )

    if not raw_pieces:
        raise NotImplementedError(
            "No fue posible invertir simbólicamente las fronteras de esta región."
        )

    # 3. Fusionar franjas consecutivas de v si comparten exactamente las mismas cotas
    merged: list[Region2D] = [raw_pieces[0]]
    for piece in raw_pieces[1:]:
        prev = merged[-1]
        if (
            sp.simplify(prev.outer_upper - piece.outer_lower) == 0
            and sp.simplify(prev.inner_lower - piece.inner_lower) == 0
            and sp.simplify(prev.inner_upper - piece.inner_upper) == 0
        ):
            merged[-1] = Region2D(
                inner_var=prev.inner_var,
                outer_var=prev.outer_var,
                inner_lower=prev.inner_lower,
                inner_upper=prev.inner_upper,
                outer_lower=prev.outer_lower,
                outer_upper=piece.outer_upper,
            )
        else:
            merged.append(piece)

    return tuple(merged)
