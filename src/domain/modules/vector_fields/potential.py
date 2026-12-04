"""Detección de singularidades, conservatividad y potencial escalar (CAM-01/02/05/06).

Implementa la verificación simbólica de campos conservativos en R² y R³,
detección de obstrucciones topológicas en dominios perforados (por ejemplo,
el campo vórtice (-y/(x²+y²), x/(x²+y²)) en R² \\ {(0, 0)}), reconstrucción
paso a paso del potencial escalar φ y verificación independiente ∇φ = F.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from src.domain.math_types.typed_input import format_vector_latex
from src.domain.steps import EducationalStep

X, Y, Z, T = sp.symbols("x y z t", real=True)


@dataclass(frozen=True)
class PotentialResult:
    """Resultado completo del análisis de potencial escalar de un campo."""

    is_conservative: bool
    is_locally_irrotational: bool
    potential: sp.Expr | None
    curl: sp.Expr | sp.Matrix
    singularities: tuple[sp.Expr, ...]
    obstruction_point: tuple[sp.Expr, sp.Expr] | None
    obstruction_circulation: sp.Expr | None
    reason: str
    verified: bool
    steps: tuple[EducationalStep, ...]
    warnings: tuple[str, ...] = ()


def is_identically_zero(expr: sp.Expr) -> bool:
    """Devuelve True solo si la expresión es idénticamente nula."""
    simplified = sp.simplify(sp.cancel(sp.trigsimp(expr)))
    if simplified == 0 or simplified.is_zero is True:
        return True
    expanded = sp.simplify(sp.expand_trig(simplified))
    if expanded == 0 or expanded.is_zero is True:
        return True
    if not expanded.free_symbols:
        try:
            val = complex(expanded.evalf(25))
            if math.isfinite(val.real) and abs(val) < 1e-12:
                return True
        except Exception:
            pass
    return False


def compute_divergence(
    field: sp.Matrix, vars_tuple: tuple[sp.Symbol, ...]
) -> sp.Expr:
    """Calcula la divergencia div F = Σ ∂F_i/∂x_i."""
    total = sum(sp.diff(field[i], vars_tuple[i]) for i in range(field.rows))
    return sp.simplify(sp.cancel(total))


def compute_curl(
    field: sp.Matrix, vars_tuple: tuple[sp.Symbol, ...]
) -> sp.Expr | sp.Matrix:
    """Calcula el rotacional escalar (2D) o vectorial (3D)."""
    if field.rows == 2:
        x_sym, y_sym = vars_tuple
        p_comp, q_comp = field[0], field[1]
        return sp.simplify(sp.cancel(q_comp.diff(x_sym) - p_comp.diff(y_sym)))
    x_sym, y_sym, z_sym = vars_tuple
    p_comp, q_comp, r_comp = field[0], field[1], field[2]
    return sp.Matrix(
        [
            sp.simplify(sp.cancel(r_comp.diff(y_sym) - q_comp.diff(z_sym))),
            sp.simplify(sp.cancel(p_comp.diff(z_sym) - r_comp.diff(x_sym))),
            sp.simplify(sp.cancel(q_comp.diff(x_sym) - p_comp.diff(y_sym))),
        ]
    )


def _add_unique_factor(
    factors: list[sp.Expr], candidate: sp.Expr, var_set: set[sp.Symbol]
) -> None:
    expr = sp.simplify(candidate)
    if not (expr.free_symbols & var_set):
        return
    try:
        _, factor_list = sp.factor_list(sp.expand(expr))
        pieces = [base for base, _ in factor_list if base.free_symbols & var_set]
    except Exception:
        pieces = [expr]
    for piece in pieces:
        cleaned = sp.simplify(piece)
        if not (cleaned.free_symbols & var_set):
            continue
        is_dup = False
        for existing in factors:
            ratio = sp.simplify(sp.cancel(cleaned / existing))
            if not (ratio.free_symbols & var_set) and ratio != 0:
                is_dup = True
                break
        if not is_dup:
            factors.append(cleaned)


def find_field_singularities(
    field: sp.Matrix, vars_tuple: tuple[sp.Symbol, ...]
) -> list[sp.Expr]:
    """Identifica factores de denominadores o argumentos singulares del campo."""
    var_set = set(vars_tuple)
    factors: list[sp.Expr] = []
    for comp in field:
        together = sp.together(comp)
        _, den = sp.fraction(together)
        if den.free_symbols & var_set:
            _add_unique_factor(factors, den, var_set)
        for power in comp.atoms(sp.Pow):
            base, exp = power.as_base_exp()
            if exp.is_negative is True and (base.free_symbols & var_set):
                _add_unique_factor(factors, base, var_set)
        for log_term in comp.atoms(sp.log):
            arg = log_term.args[0]
            if arg.free_symbols & var_set:
                _add_unique_factor(factors, arg, var_set)
        for tan_term in comp.atoms(sp.tan):
            arg = tan_term.args[0]
            if arg.free_symbols & var_set:
                _add_unique_factor(factors, sp.cos(arg), var_set)
        for cot_term in comp.atoms(sp.cot):
            arg = cot_term.args[0]
            if arg.free_symbols & var_set:
                _add_unique_factor(factors, sp.sin(arg), var_set)
    return factors


def detect_isolated_punctures_2d(
    singular_exprs: list[sp.Expr], x_sym: sp.Symbol, y_sym: sp.Symbol
) -> list[tuple[sp.Expr, sp.Expr]]:
    """Detecta puntos aislados (x0, y0) donde un denominador 2D se anula."""
    punctures: list[tuple[sp.Expr, sp.Expr]] = []
    for expr in singular_exprs:
        if expr.free_symbols - {x_sym, y_sym}:
            continue
        expanded = sp.expand(expr)
        candidates: list[tuple[sp.Expr, sp.Expr]] = []
        # Caso general cuadrático (por ejemplo, (x-a)^2 + (y-b)^2)
        try:
            poly = sp.Poly(expanded, x_sym, y_sym)
            if poly.total_degree() == 2:
                sol = sp.solve(
                    [sp.diff(expanded, x_sym), sp.diff(expanded, y_sym)],
                    (x_sym, y_sym),
                    dict=True,
                )
                for item in sol:
                    if x_sym in item and y_sym in item:
                        candidates.append(
                            (sp.simplify(item[x_sym]), sp.simplify(item[y_sym]))
                        )
        except Exception:
            pass
        # También comprobar el origen (0, 0) si anula la expresión
        if not candidates:
            try:
                at_origin = sp.simplify(expanded.subs({x_sym: 0, y_sym: 0}))
                if at_origin == 0:
                    candidates.append((sp.Integer(0), sp.Integer(0)))
            except Exception:
                pass
        for px, py in candidates:
            if px.has(sp.I, sp.zoo, sp.nan) or py.has(sp.I, sp.zoo, sp.nan):
                continue
            val_at_p = sp.simplify(expanded.subs({x_sym: px, y_sym: py}))
            if not is_identically_zero(val_at_p):
                continue
            # Verificar que no se anule sobre un círculo pequeño alrededor de (px, py)
            on_circle = sp.simplify(
                sp.trigsimp(
                    expanded.subs(
                        {x_sym: px + sp.Rational(1, 2) * sp.cos(T),
                         y_sym: py + sp.Rational(1, 2) * sp.sin(T)}
                    )
                )
            )
            is_isolated = False
            if not on_circle.free_symbols and not is_identically_zero(on_circle):
                is_isolated = True
            else:
                ts = np.linspace(0.0, 2.0 * math.pi, 37)[:-1]
                try:
                    fn = sp.lambdify(T, on_circle, modules="numpy", docstring_limit=0)
                    with np.errstate(all="ignore"):
                        vals = np.asarray(fn(ts), dtype=float)
                    if np.all(np.isfinite(vals)) and np.all(np.abs(vals) > 1e-8):
                        is_isolated = True
                except Exception:
                    pass
            if is_isolated and (px, py) not in punctures:
                punctures.append((px, py))
    return punctures


def compute_circle_circulation(
    field: sp.Matrix,
    vars_tuple: tuple[sp.Symbol, ...],
    center: tuple[sp.Expr, sp.Expr],
    radius: sp.Expr = sp.Integer(1),
    plane_indices: tuple[int, int] = (0, 1),
) -> sp.Expr | None:
    """Calcula ∮_C F·dr antihorario en el círculo centrado en `center`."""
    i0, i1 = plane_indices
    cx, cy = center
    r0 = cx + radius * sp.cos(T)
    r1 = cy + radius * sp.sin(T)
    dr0 = -radius * sp.sin(T)
    dr1 = radius * sp.cos(T)
    sub: dict[sp.Symbol, sp.Expr] = {vars_tuple[i0]: r0, vars_tuple[i1]: r1}
    if field.rows == 3:
        other = ({0, 1, 2} - {i0, i1}).pop()
        sub[vars_tuple[other]] = sp.Integer(0)
    f0 = field[i0].subs(sub, simultaneous=True)
    f1 = field[i1].subs(sub, simultaneous=True)
    integrand = sp.simplify(sp.trigsimp(f0 * dr0 + f1 * dr1))
    if integrand.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return None
    val = sp.integrate(integrand, (T, 0, 2 * sp.pi))
    if val.has(sp.Integral, sp.zoo, sp.nan, sp.oo, -sp.oo):
        return None
    return sp.simplify(val)


def point_hits_singularity(
    point_dict: dict[sp.Symbol, sp.Expr], singular_exprs: list[sp.Expr]
) -> sp.Expr | None:
    """Devuelve el primer factor singular que se anula en `point_dict`, o None."""
    for expr in singular_exprs:
        try:
            val = sp.simplify(expr.subs(point_dict, simultaneous=True))
            if val.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or is_identically_zero(val):
                return expr
        except Exception:
            return expr
    return None


def curve_hits_singularity(
    r_vec: sp.Matrix,
    vars_tuple: tuple[sp.Symbol, ...],
    t_sym: sp.Symbol,
    lo: sp.Expr,
    hi: sp.Expr,
    singular_exprs: list[sp.Expr],
) -> sp.Expr | None:
    """Detecta si una curva parametrizada r(t) cruza alguna singularidad en [lo, hi]."""
    if not singular_exprs:
        return None
    sub = {vars_tuple[i]: r_vec[i] for i in range(r_vec.rows)}
    lo_f = _safe_float(lo)
    hi_f = _safe_float(hi)
    interval: sp.Set | None = None
    if lo_f is not None and hi_f is not None:
        a_ord, b_ord = (lo, hi) if lo_f <= hi_f else (hi, lo)
        interval = sp.Interval(a_ord, b_ord)
    for expr in singular_exprs:
        on_curve = sp.simplify(sp.trigsimp(expr.subs(sub, simultaneous=True)))
        if is_identically_zero(on_curve):
            return expr
        for end_t in (lo, hi):
            if is_identically_zero(on_curve.subs(t_sym, end_t)):
                return expr
        if interval is not None and on_curve.free_symbols <= {t_sym}:
            try:
                roots = sp.solveset(on_curve, t_sym, domain=interval)
                if roots is not sp.EmptySet and not isinstance(roots, sp.ConditionSet):
                    return expr
            except Exception:
                pass
            if lo_f is not None and hi_f is not None and lo_f != hi_f:
                ts = np.linspace(min(lo_f, hi_f), max(lo_f, hi_f), 81)
                try:
                    fn = sp.lambdify(
                        t_sym, on_curve, modules="numpy", docstring_limit=0
                    )
                    with np.errstate(all="ignore"):
                        vals = np.asarray(fn(ts), dtype=float)
                    if np.any(~np.isfinite(vals)) or np.any(np.abs(vals) < 1e-10):
                        return expr
                    finite = vals[np.isfinite(vals)]
                    if finite.size >= 2 and (
                        np.min(finite) < 0.0 < np.max(finite)
                    ):
                        return expr
                except Exception:
                    pass
    return None


def _safe_float(expr: sp.Expr) -> float | None:
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(20))
        if abs(val.imag) > 1e-10 or not math.isfinite(val.real):
            return None
        return float(val.real)
    except Exception:
        return None


def check_region_2d_singularity(
    singular_exprs: list[sp.Expr],
    region_kind: str,
    region_data: dict[str, Any],
) -> str | None:
    """Verifica si alguna singularidad de P o Q cae dentro o sobre la región 2D D."""
    if not singular_exprs:
        return None
    punctures = detect_isolated_punctures_2d(singular_exprs, X, Y)

    if region_kind == "disk":
        x0, y0, rad = region_data["x0"], region_data["y0"], region_data["R"]
        for px, py in punctures:
            dist_sq = sp.simplify((px - x0) ** 2 + (py - y0) ** 2 - rad**2)
            dist_f = _safe_float(dist_sq)
            if dist_sq.is_nonpositive is True or (
                dist_f is not None and dist_f <= 1e-10
            ):
                return (
                    f"El campo presenta una singularidad aislada en ({px}, {py}) "
                    f"contenida en el disco cerrado D; el Teorema de Green exige "
                    f"que P y Q sean C¹ en todo D."
                )
        hit_center = point_hits_singularity({X: x0, Y: y0}, singular_exprs)
        if hit_center is not None:
            return (
                f"El denominador {hit_center} se anula en el centro ({x0}, {y0}) "
                f"del disco; no se puede aplicar el Teorema de Green."
            )
        x0_f, y0_f, r_f = _safe_float(x0), _safe_float(y0), _safe_float(rad)
        if x0_f is not None and y0_f is not None and r_f is not None:
            rs = np.linspace(0.0, r_f, 15)
            thetas = np.linspace(0.0, 2.0 * math.pi, 25)
            rg, tg = np.meshgrid(rs, thetas)
            xg = x0_f + rg * np.cos(tg)
            yg = y0_f + rg * np.sin(tg)
            bad = _numeric_grid_hits_zero(singular_exprs, xg, yg)
            if bad is not None:
                return (
                    f"El denominador {bad} se anula dentro o en la frontera del "
                    f"disco D; el Teorema de Green no es aplicable."
                )
        return None

    if region_kind == "rectangle":
        x0, x1 = region_data["x0"], region_data["x1"]
        y0, y1 = region_data["y0"], region_data["y1"]
        for px, py in punctures:
            if (
                _point_in_interval(px, x0, x1)
                and _point_in_interval(py, y0, y1)
            ):
                return (
                    f"El campo presenta una singularidad aislada en ({px}, {py}) "
                    f"dentro del rectángulo D; no se puede aplicar el Teorema de Green."
                )
        x0_f, x1_f = _safe_float(x0), _safe_float(x1)
        y0_f, y1_f = _safe_float(y0), _safe_float(y1)
        if None not in (x0_f, x1_f, y0_f, y1_f):
            assert (
                x0_f is not None
                and x1_f is not None
                and y0_f is not None
                and y1_f is not None
            )
            xg, yg = np.meshgrid(
                np.linspace(x0_f, x1_f, 21), np.linspace(y0_f, y1_f, 21)
            )
            bad = _numeric_grid_hits_zero(singular_exprs, xg, yg)
            if bad is not None:
                return (
                    f"El denominador {bad} se anula dentro o en la frontera del "
                    f"rectángulo D; el Teorema de Green no es aplicable."
                )
        return None

    # Región Tipo I o Tipo II
    outer_var: sp.Symbol = region_data["outer_var"]
    a_val: sp.Expr = region_data["a"]
    b_val: sp.Expr = region_data["b"]
    g1: sp.Expr = region_data["g1"]
    g2: sp.Expr = region_data["g2"]
    for px, py in punctures:
        if outer_var == X:
            lo_y = sp.simplify(g1.subs(X, px))
            hi_y = sp.simplify(g2.subs(X, px))
            if _point_in_interval(px, a_val, b_val) and _point_in_interval(
                py, lo_y, hi_y
            ):
                return (
                    f"El campo presenta una singularidad aislada en ({px}, {py}) "
                    f"dentro de la región D; no se puede aplicar el Teorema de Green."
                )
        else:
            lo_x = sp.simplify(g1.subs(Y, py))
            hi_x = sp.simplify(g2.subs(Y, py))
            if _point_in_interval(py, a_val, b_val) and _point_in_interval(
                px, lo_x, hi_x
            ):
                return (
                    f"El campo presenta una singularidad aislada en ({px}, {py}) "
                    f"dentro de la región D; no se puede aplicar el Teorema de Green."
                )
    a_f, b_f = _safe_float(a_val), _safe_float(b_val)
    if a_f is not None and b_f is not None and a_f < b_f:
        s_vals = np.linspace(a_f, b_f, 21)
        fracs = np.linspace(0.0, 1.0, 17)
        try:
            g1_fn = sp.lambdify(outer_var, g1, modules="numpy", docstring_limit=0)
            g2_fn = sp.lambdify(outer_var, g2, modules="numpy", docstring_limit=0)
            with np.errstate(all="ignore"):
                l_arr = np.broadcast_to(np.asarray(g1_fn(s_vals), dtype=float), (21,))
                h_arr = np.broadcast_to(np.asarray(g2_fn(s_vals), dtype=float), (21,))
            sg = np.broadcast_to(s_vals[:, None], (21, 17))
            ig = l_arr[:, None] + (h_arr - l_arr)[:, None] * fracs[None, :]
            xg, yg = (sg, ig) if outer_var == X else (ig, sg)
            bad = _numeric_grid_hits_zero(singular_exprs, xg, yg)
            if bad is not None:
                return (
                    f"El denominador {bad} se anula en la región D; el Teorema de "
                    f"Green no es aplicable."
                )
        except Exception:
            pass
    return None


def _point_in_interval(val: sp.Expr, lo: sp.Expr, hi: sp.Expr) -> bool:
    v_f, lo_f, hi_f = _safe_float(val), _safe_float(lo), _safe_float(hi)
    if v_f is not None and lo_f is not None and hi_f is not None:
        return min(lo_f, hi_f) - 1e-10 <= v_f <= max(lo_f, hi_f) + 1e-10
    return False


def _numeric_grid_hits_zero(
    singular_exprs: list[sp.Expr], xg: np.ndarray, yg: np.ndarray
) -> sp.Expr | None:
    for expr in singular_exprs:
        if expr.free_symbols - {X, Y}:
            continue
        try:
            fn = sp.lambdify((X, Y), expr, modules="numpy", docstring_limit=0)
            with np.errstate(all="ignore"):
                vals = np.broadcast_to(np.asarray(fn(xg, yg), dtype=float), xg.shape)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                return expr
            if np.any(np.abs(finite) < 1e-10):
                return expr
            if np.min(finite) < 0.0 < np.max(finite):
                return expr
        except Exception:
            continue
    return None


def find_scalar_potential(
    field: sp.Matrix, vars_tuple: tuple[sp.Symbol, ...]
) -> PotentialResult:
    """Determina si un campo 2D/3D es conservativo y reconstruye su potencial φ."""
    dim = field.rows
    curl = compute_curl(field, vars_tuple)
    singularities = find_field_singularities(field, vars_tuple)
    steps: list[EducationalStep] = []
    warnings: list[str] = []

    if dim == 2:
        assert isinstance(curl, sp.Expr)
        irrot = is_identically_zero(curl)
        curl_latex = sp.latex(curl)
        steps.append(
            EducationalStep(
                "pot_curl_2d",
                "Prueba de rotacional escalar (∂Q/∂x − ∂P/∂y)",
                "Un campo conservativo C¹ debe satisfacer ∂Q/∂x − ∂P/∂y = 0.",
                r"\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}",
                curl_latex,
            )
        )
    else:
        assert isinstance(curl, sp.Matrix)
        irrot = all(is_identically_zero(c) for c in curl)
        curl_latex = format_vector_latex(curl)
        steps.append(
            EducationalStep(
                "pot_curl_3d",
                "Prueba del rotacional ∇ × F",
                "Un campo conservativo C¹ en R³ debe cumplir ∇ × F = (0, 0, 0).",
                r"\nabla\times\mathbf{F}",
                curl_latex,
            )
        )

    if not irrot:
        return PotentialResult(
            is_conservative=False,
            is_locally_irrotational=False,
            potential=None,
            curl=curl,
            singularities=tuple(singularities),
            obstruction_point=None,
            obstruction_circulation=None,
            reason=(
                "El rotacional no es idénticamente nulo; el campo no es conservativo."
            ),
            verified=True,
            steps=tuple(steps),
            warnings=tuple(warnings),
        )

    # Verificar obstrucción topológica en dominios perforados (R² \ {p0} o ejes en R³)
    if singularities:
        planes: list[tuple[int, int]] = (
            [(0, 1), (1, 2), (0, 2)] if dim == 3 else [(0, 1)]
        )
        for i0, i1 in planes:
            v0, v1 = vars_tuple[i0], vars_tuple[i1]
            punctures = detect_isolated_punctures_2d(singularities, v0, v1)
            for p_pt in punctures:
                circ = compute_circle_circulation(
                    field, vars_tuple, p_pt, sp.Integer(1), plane_indices=(i0, i1)
                )
                if circ is None:
                    circ = compute_circle_circulation(
                        field,
                        vars_tuple,
                        p_pt,
                        sp.Rational(1, 2),
                        plane_indices=(i0, i1),
                    )
                if circ is not None and not is_identically_zero(circ):
                    plane_name = f"({v0.name}, {v1.name})"
                    pt_txt = f"({p_pt[0]}, {p_pt[1]}) en plano {plane_name}"
                    steps.append(
                        EducationalStep(
                            "pot_puncture_obstruction",
                            "Obstrucción topológica en dominio perforado",
                            f"Aunque rot F = 0 en su dominio, existe una singularidad "
                            f"en {pt_txt} y la circulación antihoraria alrededor de "
                            f"ella no es nula; por tanto F NO es globalmente "
                            f"conservativo.",
                            rf"\oint_{{C({sp.latex(p_pt[0])},\,{sp.latex(p_pt[1])})}} "
                            r"\mathbf{F}\cdot d\mathbf{r}",
                            rf"{sp.latex(circ)} \neq 0",
                        )
                    )
                    warnings.append(
                        f"Dominio no simplemente conexo (singularidad en {pt_txt}): "
                        f"rot F = 0 localmente, pero ∮ F·dr = {circ} ≠ 0 impide un "
                        f"potencial escalar global."
                    )
                    return PotentialResult(
                        is_conservative=False,
                        is_locally_irrotational=True,
                        potential=None,
                        curl=curl,
                        singularities=tuple(singularities),
                        obstruction_point=p_pt,
                        obstruction_circulation=circ,
                        reason=(
                            f"rot F = 0 localmente, pero el dominio está perforado en "
                            f"{pt_txt} con circulación ∮ F·dr = {circ} ≠ 0."
                        ),
                        verified=True,
                        steps=tuple(steps),
                        warnings=tuple(warnings),
                    )
        sing_list = ", ".join(f"{s} = 0" for s in singularities)
        warnings.append(
            f"El potencial es válido en el dominio que excluye las singularidades "
            f"({sing_list})."
        )

    # Reconstrucción componente a componente del potencial escalar φ
    x_sym, y_sym = vars_tuple[0], vars_tuple[1]
    phi_1 = sp.integrate(field[0], x_sym)
    if phi_1.has(sp.Integral):
        raise NotImplementedError
    steps.append(
        EducationalStep(
            "pot_int_x",
            "Integración respecto a x",
            "Integramos la primera componente P respecto a x introduciendo una "
            "función arbitraria de las demás variables.",
            rf"\varphi_1 = \int {sp.latex(field[0])}\,dx",
            sp.latex(phi_1) + (r" + g(y)" if dim == 2 else r" + g(y,z)"),
        )
    )

    rem_y = sp.simplify(sp.cancel(field[1] - sp.diff(phi_1, y_sym)))
    if x_sym in rem_y.free_symbols:
        rem_y = sp.simplify(sp.trigsimp(rem_y))
    if x_sym in rem_y.free_symbols:
        raise NotImplementedError
    g_y = sp.integrate(rem_y, y_sym)
    if g_y.has(sp.Integral):
        raise NotImplementedError
    phi_2 = sp.simplify(phi_1 + g_y)
    steps.append(
        EducationalStep(
            "pot_int_y",
            "Determinación de la dependencia en y",
            "Igualamos ∂φ/∂y = Q para hallar g'(y) e integramos respecto a y.",
            rf"g_y = {sp.latex(rem_y)}",
            rf"\varphi = {sp.latex(phi_2)}" + (r" + C" if dim == 2 else r" + h(z)"),
        )
    )

    if dim == 3:
        z_sym = vars_tuple[2]
        rem_z = sp.simplify(sp.cancel(field[2] - sp.diff(phi_2, z_sym)))
        if (x_sym in rem_z.free_symbols) or (y_sym in rem_z.free_symbols):
            rem_z = sp.simplify(sp.trigsimp(rem_z))
        if (x_sym in rem_z.free_symbols) or (y_sym in rem_z.free_symbols):
            raise NotImplementedError
        h_z = sp.integrate(rem_z, z_sym)
        if h_z.has(sp.Integral):
            raise NotImplementedError
        phi = sp.simplify(phi_2 + h_z)
        steps.append(
            EducationalStep(
                "pot_int_z",
                "Determinación de la dependencia en z",
                "Igualamos ∂φ/∂z = R para hallar h'(z) e integramos respecto a z.",
                rf"h'(z) = {sp.latex(rem_z)}",
                rf"\varphi(x,y,z) = {sp.latex(phi)} + C",
            )
        )
    else:
        phi = phi_2

    # Verificación independiente ∇φ == F
    grad_phi = sp.Matrix([sp.diff(phi, v) for v in vars_tuple]).applyfunc(
        lambda e: sp.simplify(sp.cancel(e))
    )
    verified = all(
        is_identically_zero(grad_phi[i] - field[i]) for i in range(dim)
    )
    steps.append(
        EducationalStep(
            "pot_verify_grad",
            "Verificación independiente ∇φ = F",
            "Derivamos el potencial obtenido respecto a cada variable y confirmamos "
            "que coincide con todas las componentes de F.",
            r"\nabla\varphi = \mathbf{F}",
            format_vector_latex(grad_phi),
        )
    )

    return PotentialResult(
        is_conservative=verified,
        is_locally_irrotational=True,
        potential=phi if verified else None,
        curl=curl,
        singularities=tuple(singularities),
        obstruction_point=None,
        obstruction_circulation=None,
        reason=(
            "El campo es conservativo y se verificó ∇φ = F."
            if verified
            else "No se pudo verificar ∇φ = F para el potencial candidato."
        ),
        verified=verified,
        steps=tuple(steps),
        warnings=tuple(warnings),
    )
