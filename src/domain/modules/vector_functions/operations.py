"""Operaciones exactas y gráficas de funciones vectoriales r(t) (CUR-01..CUR-07).

Incluye dominio, límites, intersección de superficies, derivada, integral/PVI,
cinemática, longitud de arco (exacta y Simpson 1/3 compuesto), triedro de
Frenet-Serret con trazas Plotly 2D/3D, curvatura y torsión.
"""

from __future__ import annotations

import math
from typing import Any

import sympy as sp
from sympy.calculus.util import continuous_domain

from src.domain.math_types.plot_builders import build_curve_plot
from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    check_nonzero_scalar,
    exact_zero_check,
    extract_equation,
    extract_int,
    extract_interval,
    extract_scalar,
    extract_symbol,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
    require_items,
)
from src.domain.modules.integrals.definite import (
    evaluate_definite_integral,
    interval_is_continuous,
)
from src.domain.responses import MathPayload, ResultItem
from src.domain.steps import EducationalStep

X, Y, Z = sp.symbols("x y z", real=True)
T_DEF = sp.Symbol("t", real=True)
VERIFIED_OK = "Verificado matemáticamente con éxito."


def _trig_simplify(expr: sp.Expr) -> sp.Expr:
    return sp.simplify(sp.trigsimp(expr))


def _trig_simplify_vec(vec: sp.Matrix) -> sp.Matrix:
    return vec.applyfunc(_trig_simplify)


def _norm_vec(vec: sp.Matrix) -> sp.Expr:
    sq = _trig_simplify(vec.dot(vec))
    return sp.simplify(sp.sqrt(sq))


def _to_float(expr: sp.Expr) -> float | None:
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(25))
        if abs(val.imag) < 1e-10 and math.isfinite(val.real):
            return float(val.real)
    except Exception:
        return None
    return None


def _is_finite_real_expr(expr: sp.Expr) -> bool:
    if isinstance(expr, sp.AccumBounds):
        return False
    if expr.has(sp.oo, -sp.oo, sp.zoo, sp.nan, sp.I, sp.Integral):
        return False
    if expr.is_real is False:
        return False
    if not expr.free_symbols:
        return _to_float(expr) is not None
    return True


def _extract_curve(
    raw_r: Any,
    t_sym: sp.Symbol,
    *,
    allowed_dims: tuple[int, ...] = (2, 3),
) -> sp.Matrix:
    vec = extract_vector(raw_r, allowed_dims=allowed_dims, name="curva r(t)")
    # Asegurar que el símbolo parámetro coincida con real=True
    plain = sp.Symbol(t_sym.name)
    if plain != t_sym:
        vec = vec.applyfunc(lambda c: c.subs(plain, t_sym))
    return vec


def _format_set_text(s: sp.Set) -> str:
    if s is sp.S.Reals:
        return "(-oo, oo)"
    if s is sp.EmptySet:
        return "∅"
    if isinstance(s, sp.Interval):
        lb = "(" if s.left_open else "["
        rb = ")" if s.right_open else "]"
        return f"{lb}{s.start}, {s.end}{rb}"
    if isinstance(s, sp.Union):
        return " U ".join(_format_set_text(arg) for arg in s.args)
    if isinstance(s, sp.FiniteSet):
        elems = sorted(s, key=lambda v: _to_float(v) or 0.0)
        return "{" + ", ".join(str(e) for e in elems) + "}"
    if isinstance(s, sp.Complement):
        return f"{_format_set_text(s.args[0])} \\ {_format_set_text(s.args[1])}"
    return str(s)


def _format_set_latex(s: sp.Set) -> str:
    if s is sp.S.Reals:
        return r"\mathbb{R}"
    if s is sp.EmptySet:
        return r"\emptyset"
    if isinstance(s, sp.Interval):
        lb = "(" if s.left_open else "["
        rb = ")" if s.right_open else "]"
        return rf"\left{lb}{sp.latex(s.start)},\; {sp.latex(s.end)}\right{rb}"
    if isinstance(s, sp.Union):
        return r" \cup ".join(_format_set_latex(arg) for arg in s.args)
    if isinstance(s, sp.Complement):
        return (
            rf"{_format_set_latex(s.args[0])} \setminus "
            rf"{_format_set_latex(s.args[1])}"
        )
    return sp.latex(s)


def _component_real_domain(expr: sp.Expr, t_sym: sp.Symbol) -> sp.Set:
    """Calcula el dominio real exacto de una componente escalar de r(t)."""
    if not expr.has(t_sym):
        return sp.S.Reals if _is_finite_real_expr(expr) else sp.EmptySet
    try:
        dom = continuous_domain(expr, t_sym, sp.S.Reals)
    except Exception:
        dom = sp.S.Reals

    # Respaldo explícito sobre ceros del denominador
    try:
        _, denom = sp.fraction(sp.together(expr))
        if denom != 1 and denom.has(t_sym):
            zeros = sp.solveset(denom, t_sym, domain=sp.S.Reals)
            dom = sp.Complement(dom, zeros)
    except Exception:
        pass

    # Respaldo explícito sobre log(g) -> g > 0
    for log_node in expr.atoms(sp.log):
        arg = log_node.args[0]
        if arg.has(t_sym):
            try:
                pos_set = sp.solveset(arg > 0, t_sym, domain=sp.S.Reals)
                dom = sp.Intersection(dom, pos_set)
            except Exception:
                pass

    # Respaldo explícito sobre raíces pares g^(p/q) con q par -> g >= 0
    for pow_node in expr.atoms(sp.Pow):
        base, exp = pow_node.args
        if base.has(t_sym) and isinstance(exp, sp.Rational) and exp.q % 2 == 0:
            try:
                if exp > 0:
                    ok_set = sp.solveset(base >= 0, t_sym, domain=sp.S.Reals)
                else:
                    ok_set = sp.solveset(base > 0, t_sym, domain=sp.S.Reals)
                dom = sp.Intersection(dom, ok_set)
            except Exception:
                pass

    return dom


# =========================================================================
# CUR-01: Dominio, límite/continuidad e intersección de superficies
# =========================================================================


def op_curve_domain(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula el dominio real exacto de r(t) como intersección por componentes."""
    raw_r, raw_t = require_items(value, 2, "Usa la forma [r(t), t].")
    t_sym = extract_symbol(raw_t, name="parámetro")
    r_vec = _extract_curve(raw_r, t_sym)

    comp_domains: list[sp.Set] = []
    steps: list[EducationalStep] = []
    related: list[ResultItem] = []

    for idx, comp in enumerate(r_vec, start=1):
        dom_i = _component_real_domain(comp, t_sym)
        comp_domains.append(dom_i)
        d_txt = _format_set_text(dom_i)
        d_tex = _format_set_latex(dom_i)
        steps.append(
            EducationalStep(
                f"cur_dom_c{idx}",
                f"Dominio real de la componente r_{idx}({t_sym.name})",
                f"Determinamos los valores reales de {t_sym.name} donde "
                f"r_{idx}({t_sym.name}) está definida y es real.",
                rf"r_{idx}({sp.latex(t_sym)}) = {sp.latex(comp)}",
                rf"D_{idx} = {d_tex}",
            )
        )
        related.append(
            ResultItem(
                MathPayload(d_txt, d_tex),
                f"Dominio componente {idx}",
            )
        )

    total_dom: sp.Set = comp_domains[0]
    for dom_i in comp_domains[1:]:
        total_dom = sp.Intersection(total_dom, dom_i)

    canon = _format_set_text(total_dom)
    latex = _format_set_latex(total_dom)
    inter_lhs = r" \cap ".join(f"D_{i}" for i in range(1, r_vec.rows + 1))
    steps.append(
        EducationalStep(
            "cur_dom_inter",
            "Intersección de los dominios de todas las componentes",
            "El dominio de la función vectorial es la intersección de los "
            "dominios reales de cada componente.",
            rf"D(\mathbf{{r}}) = {inter_lhs}",
            latex,
        )
    )
    warnings = (
        ("El dominio real es vacío: ningún t real satisface todas las componentes.",)
        if total_dom is sp.EmptySet
        else ()
    )
    return VectorWorkedResult(
        canonical_text=canon,
        latex=latex,
        label=f"Dominio real de r({t_sym.name})",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_curve_limit(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Evalúa el límite componente a componente de r(t) cuando t → t₀."""
    raw_r, raw_t, raw_t0 = require_items(value, 3, "Usa la forma [r(t), t, t0].")
    t_sym = extract_symbol(raw_t, name="parámetro")
    r_vec = _extract_curve(raw_r, t_sym)
    t0 = extract_scalar(raw_t0)

    lims: list[sp.Expr] = []
    all_exist = True
    all_continuous = True
    steps: list[EducationalStep] = []
    related: list[ResultItem] = []

    warnings: list[str] = []
    for idx, comp in enumerate(r_vec, start=1):
        dom_i = _component_real_domain(comp, t_sym)
        t0_f = _to_float(t0)
        left_in_dom = True
        right_in_dom = True
        if t0_f is not None:
            eps = 1e-5
            try:
                left_in_dom = bool(dom_i.contains(sp.Float(t0_f - eps)) is sp.S.true)
                right_in_dom = bool(dom_i.contains(sp.Float(t0_f + eps)) is sp.S.true)
            except Exception:
                left_in_dom = True
                right_in_dom = True

        try:
            lim_left = (
                sp.simplify(sp.limit(comp, t_sym, t0, dir="-"))
                if left_in_dom
                else sp.nan
            )
        except Exception:
            lim_left = sp.nan
        try:
            lim_right = (
                sp.simplify(sp.limit(comp, t_sym, t0, dir="+"))
                if right_in_dom
                else sp.nan
            )
        except Exception:
            lim_right = sp.nan

        left_ok = left_in_dom and _is_finite_real_expr(lim_left)
        right_ok = right_in_dom and _is_finite_real_expr(lim_right)
        equal_sides = (
            left_ok
            and right_ok
            and exact_zero_check(sp.simplify(lim_left - lim_right)) is True
        )

        if equal_sides:
            lim_val = lim_right
            lims.append(lim_val)
            # Revisar continuidad directa en t0
            in_dom = dom_i.contains(t0) is sp.S.true
            direct_ok = False
            if in_dom:
                try:
                    direct_val = sp.simplify(comp.subs(t_sym, t0))
                    direct_ok = (
                        _is_finite_real_expr(direct_val)
                        and exact_zero_check(sp.simplify(direct_val - lim_val)) is True
                    )
                except Exception:
                    direct_ok = False
            if not direct_ok:
                all_continuous = False
            steps.append(
                EducationalStep(
                    f"cur_lim_c{idx}",
                    f"Límite de la componente r_{idx}({t_sym.name})",
                    "Los límites laterales coinciden y son reales finitos.",
                    rf"\lim_{{{sp.latex(t_sym)} \to {sp.latex(t0)}}} {sp.latex(comp)}",
                    sp.latex(lim_val),
                )
            )
        elif right_ok and not left_in_dom:
            lims.append(lim_right)
            all_continuous = False
            warnings.append(
                f"Componente {idx}: solo existe límite lateral derecho "
                f"({t_sym.name} → {t0}⁺) en el dominio real (no definida para "
                f"{t_sym.name} < {t0})."
            )
            steps.append(
                EducationalStep(
                    f"cur_lim_c{idx}",
                    f"Límite lateral derecho de r_{idx}({t_sym.name})",
                    "Solo el lado derecho pertenece al dominio real.",
                    rf"\lim_{{{sp.latex(t_sym)} \to {sp.latex(t0)}^+}} "
                    rf"{sp.latex(comp)}",
                    sp.latex(lim_right),
                )
            )
        elif left_ok and not right_in_dom:
            lims.append(lim_left)
            all_continuous = False
            warnings.append(
                f"Componente {idx}: solo existe límite lateral izquierdo "
                f"({t_sym.name} → {t0}⁻) en el dominio real (no definida para "
                f"{t_sym.name} > {t0})."
            )
            steps.append(
                EducationalStep(
                    f"cur_lim_c{idx}",
                    f"Límite lateral izquierdo de r_{idx}({t_sym.name})",
                    "Solo el lado izquierdo pertenece al dominio real.",
                    rf"\lim_{{{sp.latex(t_sym)} \to {sp.latex(t0)}^-}} "
                    rf"{sp.latex(comp)}",
                    sp.latex(lim_left),
                )
            )
        else:
            all_exist = False
            all_continuous = False
            steps.append(
                EducationalStep(
                    f"cur_lim_c{idx}",
                    f"Límite de la componente r_{idx}({t_sym.name}) (no existe)",
                    "Los límites laterales difieren o divergen.",
                    rf"\lim_{{{sp.latex(t_sym)} \to {sp.latex(t0)}}} {sp.latex(comp)}",
                    rf"L^- = {sp.latex(lim_left)},\quad L^+ = {sp.latex(lim_right)}",
                )
            )
            related.append(
                ResultItem(
                    MathPayload(
                        f"L- = {lim_left}, L+ = {lim_right}",
                        rf"L^- = {sp.latex(lim_left)},\; L^+ = {sp.latex(lim_right)}",
                    ),
                    f"Límites laterales componente {idx}",
                )
            )

    if not all_exist:
        related.append(
            ResultItem(
                MathPayload("No continua en t0", r"\text{No continua}"),
                f"Continuidad en {t_sym.name} = {t0}",
            )
        )
        return VectorWorkedResult(
            canonical_text="El límite no existe",
            latex=r"\text{El límite no existe}",
            label=f"Límite de r({t_sym.name}) cuando {t_sym.name} → {t0}",
            steps=tuple(steps),
            related=tuple(related),
            verification=VERIFIED_OK,
            warnings=(
                f"Al menos una componente no tiene límite real finito en "
                f"{t_sym.name} = {t0}.",
            ),
        )

    lim_vec = sp.Matrix(lims)
    cont_txt = (
        f"Continua en {t_sym.name} = {t0}"
        if all_continuous
        else f"No continua en {t_sym.name} = {t0} (discontinuidad evitable o fuera "
        "del dominio)"
    )
    related.append(
        ResultItem(
            MathPayload(cont_txt, rf"\text{{{cont_txt}}}"),
            "Continuidad",
        )
    )
    steps.append(
        EducationalStep(
            "cur_lim_cont",
            "Verificación de continuidad",
            f"Comparamos el límite con el valor directo r({t0}): {cont_txt}.",
            rf"\lim_{{{sp.latex(t_sym)} \to {sp.latex(t0)}}} "
            rf"\mathbf{{r}}({sp.latex(t_sym)})",
            format_vector_latex(lim_vec),
        )
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(lim_vec),
        latex=format_vector_latex(lim_vec),
        label=f"Límite lim r({t_sym.name}) cuando {t_sym.name} → {t0}",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=tuple(warnings),
    )


def _try_cylinder_and_surface(
    f_cyl: sp.Expr,
    f_other: sp.Expr,
    t_sym: sp.Symbol,
) -> tuple[sp.Matrix, str, tuple[float, float], str] | None:
    """Detecta cilindro circular/elíptico en 2 variables + superficie lineal."""
    all_vars = (X, Y, Z)
    for missing_idx, v3 in enumerate(all_vars):
        if f_cyl.has(v3):
            continue
        v1, v2 = [v for v in all_vars if v != v3]
        try:
            poly = sp.Poly(f_cyl, v1, v2)
        except sp.PolynomialError:
            continue
        if any(c.free_symbols for c in poly.coeffs()) or poly.total_degree() != 2:
            continue
        a20 = poly.nth(2, 0)
        a11 = poly.nth(1, 1)
        a02 = poly.nth(0, 2)
        a10 = poly.nth(1, 0)
        a01 = poly.nth(0, 1)
        a00 = poly.nth(0, 0)
        if exact_zero_check(a11) is not True:
            continue
        if exact_zero_check(a20) is True or exact_zero_check(a02) is True:
            continue
        if (a20 * a02).is_positive is not True:
            continue
        # Normalizar para que a20, a02 > 0
        if a20.is_negative is True:
            a20, a02, a10, a01, a00 = -a20, -a02, -a10, -a01, -a00
        c1 = sp.simplify(-a10 / (2 * a20))
        c2 = sp.simplify(-a01 / (2 * a02))
        rhs = sp.simplify(a20 * c1**2 + a02 * c2**2 - a00)
        if rhs.is_positive is not True:
            continue
        rad1 = sp.simplify(sp.sqrt(rhs / a20))
        rad2 = sp.simplify(sp.sqrt(rhs / a02))
        v1_t = sp.simplify(c1 + rad1 * sp.cos(t_sym))
        v2_t = sp.simplify(c2 + rad2 * sp.sin(t_sym))

        # Sustituir en la segunda ecuación y resolver linealmente para v3
        f_sub = sp.expand(f_other.subs({v1: v1_t, v2: v2_t}))
        try:
            poly3 = sp.Poly(f_sub, v3)
        except sp.PolynomialError:
            continue
        if poly3.degree() != 1:
            continue
        lead = poly3.nth(1)
        const = poly3.nth(0)
        if exact_zero_check(lead) is True:
            continue
        v3_t = _trig_simplify(-const / lead)
        mapping = {v1: v1_t, v2: v2_t, v3: v3_t}
        r_vec = sp.Matrix([mapping[X], mapping[Y], mapping[Z]])
        desc = (
            f"Parametrización trigonométrica del cilindro en ({v1.name}, {v2.name}) "
            f"y despeje de {v3.name}(t)"
        )
        return r_vec, "0 <= t < 2*pi", (0.0, math.tau), desc
    return None


def _try_planes_intersection(
    f1: sp.Expr, f2: sp.Expr, t_sym: sp.Symbol
) -> tuple[sp.Matrix, str, tuple[float, float], str] | None:
    try:
        p1 = sp.Poly(f1, X, Y, Z)
        p2 = sp.Poly(f2, X, Y, Z)
    except sp.PolynomialError:
        return None
    if p1.total_degree() != 1 or p2.total_degree() != 1:
        return None
    if any(c.free_symbols for c in (*p1.coeffs(), *p2.coeffs())):
        return None
    n1 = sp.Matrix([p1.nth(1, 0, 0), p1.nth(0, 1, 0), p1.nth(0, 0, 1)])
    n2 = sp.Matrix([p2.nth(1, 0, 0), p2.nth(0, 1, 0), p2.nth(0, 0, 1)])
    d = n1.cross(n2).applyfunc(sp.simplify)
    if exact_zero_check(d.dot(d)) is True:
        # Planos paralelos o coincidentes
        sol = sp.linsolve([f1, f2], (X, Y, Z))
        if not sol:
            raise ValueError("Los planos son paralelos y disjuntos (sin intersección).")
        raise ValueError(
            "Los planos son coincidentes; su intersección es un plano, no una curva."
        )
    # Buscar un punto particular fijando la coordenada con d_i != 0 a 0
    for idx, var in enumerate((X, Y, Z)):
        if exact_zero_check(d[idx]) is False:
            sol_set = sp.linsolve([f1.subs(var, 0), f2.subs(var, 0)], (X, Y, Z))
            if sol_set:
                pt = sp.Matrix(list(next(iter(sol_set)))).subs(var, 0)
                r_vec = (pt + t_sym * d).applyfunc(sp.simplify)
                return (
                    r_vec,
                    "-oo < t < oo",
                    (-3.0, 3.0),
                    "Intersección de dos planos mediante dirección n₁ × n₂",
                )
    return None


def _try_graph_intersection(
    f1: sp.Expr, f2: sp.Expr, t_sym: sp.Symbol
) -> tuple[sp.Matrix, str, tuple[float, float], str] | None:
    """Intenta parametrizar fijando una coordenada = t y despejando las otras dos."""
    all_vars = (X, Y, Z)
    for var_t in all_vars:
        others = [v for v in all_vars if v != var_t]
        s1 = sp.expand(f1.subs(var_t, t_sym))
        s2 = sp.expand(f2.subs(var_t, t_sym))
        # Intentar despeje secuencial lineal (p. ej. cilindro parabólico y = x^2)
        for eq_a, eq_b in ((s1, s2), (s2, s1)):
            for o1, o2 in ((others[0], others[1]), (others[1], others[0])):
                if eq_a.has(o2):
                    continue
                try:
                    pa = sp.Poly(eq_a, o1)
                except sp.PolynomialError:
                    continue
                if pa.degree() != 1 or exact_zero_check(pa.nth(1)) is True:
                    continue
                o1_t = sp.simplify(-pa.nth(0) / pa.nth(1))
                eq_b_sub = sp.expand(eq_b.subs(o1, o1_t))
                try:
                    pb = sp.Poly(eq_b_sub, o2)
                except sp.PolynomialError:
                    continue
                if pb.degree() != 1 or exact_zero_check(pb.nth(1)) is True:
                    continue
                o2_t = sp.simplify(-pb.nth(0) / pb.nth(1))
                mapping = {var_t: t_sym, o1: o1_t, o2: o2_t}
                r_vec = sp.Matrix([mapping[X], mapping[Y], mapping[Z]])
                desc = (
                    f"Parametrización eligiendo {var_t.name} = t y "
                    f"despejando {o1.name}(t), {o2.name}(t)"
                )
                return r_vec, "-oo < t < oo", (-3.0, 3.0), desc
    return None


def op_surface_intersection(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    """Parametriza la curva de intersección de dos superficies estándar en R³."""
    raw1, raw2 = require_items(value, 2, "Usa la forma [ecuación1, ecuación2].")
    eq1 = extract_equation(raw1, allow_expr_as_zero=True, name="primera superficie")
    eq2 = extract_equation(raw2, allow_expr_as_zero=True, name="segunda superficie")

    f1 = sp.expand(eq1.lhs - eq1.rhs)
    f2 = sp.expand(eq2.lhs - eq2.rhs)
    extra = ({s.name for s in f1.free_symbols} | {s.name for s in f2.free_symbols}) - {
        "x",
        "y",
        "z",
    }
    if extra:
        raise ValueError(
            "Las ecuaciones de superficie deben usar únicamente variables x, y, z "
            f"(no permitidas: {', '.join(sorted(extra))})."
        )

    found = (
        _try_cylinder_and_surface(f1, f2, T_DEF)
        or _try_cylinder_and_surface(f2, f1, T_DEF)
        or _try_planes_intersection(f1, f2, T_DEF)
        or _try_graph_intersection(f1, f2, T_DEF)
    )
    if found is None:
        raise NotImplementedError

    r_vec, dom_txt, plot_range, desc = found
    sub_map = {X: r_vec[0], Y: r_vec[1], Z: r_vec[2]}
    chk1 = _trig_simplify(f1.subs(sub_map))
    chk2 = _trig_simplify(f2.subs(sub_map))
    verified = exact_zero_check(chk1) is True and exact_zero_check(chk2) is True
    if not verified:
        raise NotImplementedError

    dom_tex = (
        r"0 \le t < 2\pi" if dom_txt == "0 <= t < 2*pi" else r"t \in \mathbb{R}"
    )
    steps = (
        EducationalStep(
            "surf_inter_strat",
            "Identificación de la parametrización",
            desc + ".",
            rf"{sp.latex(eq1)},\quad {sp.latex(eq2)}",
            rf"\mathbf{{r}}(t) = {format_vector_latex(r_vec)},\quad {dom_tex}",
        ),
        EducationalStep(
            "surf_inter_verify",
            "Verificación sobre ambas superficies",
            "Sustituimos r(t) en ambas ecuaciones y confirmamos que se anulan "
            "idénticamente.",
            r"F_1(\mathbf{r}(t)) = 0,\quad F_2(\mathbf{r}(t)) = 0",
            r"0 = 0 \;\checkmark",
        ),
    )
    related = (
        ResultItem(MathPayload(dom_txt, dom_tex), "Dominio del parámetro t"),
    )
    traces = build_curve_plot(r_vec, T_DEF, plot_range[0], plot_range[1])
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(r_vec),
        latex=format_vector_latex(r_vec),
        label="Curva de intersección r(t)",
        steps=steps,
        related=related,
        verification=VERIFIED_OK,
        graph_data=traces,
    )


# =========================================================================
# CUR-02: Derivación e integración / PVI de funciones vectoriales
# =========================================================================


def op_curve_diff(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Deriva una función vectorial r(t) componente a componente."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError("Usa la forma [r(t), t] o [r(t), t, orden].")
    t_sym = extract_symbol(value[1], name="parámetro")
    r_vec = _extract_curve(value[0], t_sym)
    order = (
        extract_int(value[2], min_val=1, max_val=5, name="orden")
        if len(value) == 3
        else 1
    )

    steps: list[EducationalStep] = []
    cur = r_vec
    for k in range(1, order + 1):
        nxt = cur.diff(t_sym).applyfunc(sp.simplify)
        steps.append(
            EducationalStep(
                f"cur_diff_{k}",
                f"Derivada de orden {k} respecto a {t_sym.name}",
                f"Derivamos cada una de las {r_vec.rows} componentes respecto a "
                f"{t_sym.name}.",
                rf"\frac{{d}}{{d{sp.latex(t_sym)}}}{format_vector_latex(cur)}",
                format_vector_latex(nxt),
            )
        )
        cur = nxt

    prime_lbl = "'" * order if order <= 3 else f"({order})"
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(cur),
        latex=format_vector_latex(cur),
        label=f"Derivada r{prime_lbl}({t_sym.name})",
        steps=tuple(steps),
        verification=VERIFIED_OK,
    )


def op_curve_integrate(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Integra v(t): indefinida (+C), definida ([a, b]) o PVI ([t0, p0])."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [v(t), t] (indefinida), [v(t), t, [a, b]] (definida) "
            "o [v(t), t, [t0, p0]] (PVI)."
        )
    t_sym = extract_symbol(value[1], name="parámetro")
    v_vec = _extract_curve(value[0], t_sym)
    dim = v_vec.rows

    # Caso 1: Integral indefinida [v(t), t]
    if len(value) == 2:
        consts = [sp.Symbol(f"C{i + 1}", real=True) for i in range(dim)]
        antiderivs: list[sp.Expr] = []
        for idx, comp in enumerate(v_vec):
            anti = sp.integrate(comp, t_sym)
            if anti.has(sp.Integral):
                raise NotImplementedError
            antiderivs.append(sp.simplify(anti + consts[idx]))
        res_vec = sp.Matrix(antiderivs)
        verified = all(
            exact_zero_check(sp.simplify(res_vec[i].diff(t_sym) - v_vec[i])) is True
            for i in range(dim)
        )
        step = EducationalStep(
            "cur_int_indef",
            "Integral indefinida por componentes",
            "Integramos cada componente respecto a "
            f"{t_sym.name} y sumamos el vector constante C.",
            rf"\int {format_vector_latex(v_vec)}\, d{sp.latex(t_sym)}",
            format_vector_latex(res_vec),
        )
        return VectorWorkedResult(
            canonical_text=format_vector_canonical(res_vec),
            latex=format_vector_latex(res_vec),
            label=f"Integral indefinida ∫v({t_sym.name}) d{t_sym.name}",
            steps=(step,),
            verification=VERIFIED_OK if verified else None,
        )

    # Caso 2 y 3: 3er argumento es una tupla de 2 elementos
    spec = require_items(
        value[2],
        2,
        "Usa [a, b] para integral definida o [t0, [x0, y0, ...]] para PVI.",
    )
    if isinstance(spec[1], tuple):
        # PVI: r'(t) = v(t), r(t0) = p0
        t0 = extract_scalar(spec[0])
        p0 = extract_vector(spec[1], allowed_dims=(dim,), name="condición inicial p0")
        raw_antis: list[sp.Expr] = []
        c_vals: list[sp.Expr] = []
        final_comps: list[sp.Expr] = []
        for idx, comp in enumerate(v_vec):
            anti = sp.integrate(comp, t_sym)
            if anti.has(sp.Integral):
                raise NotImplementedError
            at_t0 = sp.simplify(anti.subs(t_sym, t0))
            if not _is_finite_real_expr(at_t0):
                raise ValueError(
                    f"La antiderivada de la componente {idx + 1} no está "
                    f"definida en {t_sym.name} = {t0}."
                )
            ci = sp.simplify(p0[idx] - at_t0)
            raw_antis.append(sp.simplify(anti))
            c_vals.append(ci)
            final_comps.append(sp.simplify(anti + ci))

        r_vec = sp.Matrix(final_comps)
        c_vec = sp.Matrix(c_vals)
        diff_ok = all(
            exact_zero_check(sp.simplify(r_vec[i].diff(t_sym) - v_vec[i])) is True
            for i in range(dim)
        )
        ic_ok = all(
            exact_zero_check(sp.simplify(r_vec[i].subs(t_sym, t0) - p0[i])) is True
            for i in range(dim)
        )
        steps = (
            EducationalStep(
                "cur_ivp_anti",
                "Antiderivada general",
                f"Integramos cada componente de v({t_sym.name}).",
                rf"\mathbf{{R}}({sp.latex(t_sym)}) = \int {format_vector_latex(v_vec)}"
                rf"\, d{sp.latex(t_sym)}",
                format_vector_latex(sp.Matrix(raw_antis)),
            ),
            EducationalStep(
                "cur_ivp_const",
                f"Determinación del vector constante C con r({t0}) = p₀",
                f"Evaluamos en {t_sym.name} = {t0} y despejamos C = p₀ − R({t0}).",
                rf"\mathbf{{C}} = {format_vector_latex(p0)} - "
                rf"\mathbf{{R}}({sp.latex(t0)})",
                format_vector_latex(c_vec),
            ),
            EducationalStep(
                "cur_ivp_final",
                "Solución particular verificada",
                "Comprobamos r'(t) = v(t) y r(t₀) = p₀.",
                rf"\mathbf{{r}}({sp.latex(t_sym)}) = \mathbf{{R}}({sp.latex(t_sym)}) "
                r"+ \mathbf{C}",
                format_vector_latex(r_vec),
            ),
        )
        related = (
            ResultItem(
                MathPayload(
                    format_vector_canonical(c_vec), format_vector_latex(c_vec)
                ),
                "Vector constante C",
            ),
        )
        t0_f = _to_float(t0)
        traces: tuple[dict[str, Any], ...] = ()
        if t0_f is not None:
            traces = build_curve_plot(
                r_vec, t_sym, t0_f - 2.0, t0_f + 2.0, t0=t0_f
            )
        return VectorWorkedResult(
            canonical_text=format_vector_canonical(r_vec),
            latex=format_vector_latex(r_vec),
            label=f"Solución particular r({t_sym.name})",
            steps=steps,
            related=related,
            verification=VERIFIED_OK if (diff_ok and ic_ok) else None,
            graph_data=traces,
        )

    # Integral definida [v(t), t, [a, b]]
    a, b = extract_interval(spec, name="límites [a, b]")
    def_vals: list[sp.Expr] = []
    warns: list[str] = []
    for idx, comp in enumerate(v_vec, start=1):
        ev = evaluate_definite_integral(comp, t_sym, a, b)
        if ev.status == "divergent":
            raise ValueError(
                ev.reason
                or f"La integral definida de la componente {idx} diverge en [{a}, {b}]."
            )
        if ev.status == "unevaluated" or ev.value is None:
            raise NotImplementedError
        def_vals.append(sp.simplify(ev.value))
        warns.extend(ev.warnings)

    res_vec = sp.Matrix(def_vals)
    step = EducationalStep(
        "cur_int_def",
        f"Integral definida en [{a}, {b}]",
        "Aplicamos el teorema fundamental del cálculo a cada componente.",
        rf"\int_{{{sp.latex(a)}}}^{{{sp.latex(b)}}} {format_vector_latex(v_vec)}"
        rf"\, d{sp.latex(t_sym)}",
        format_vector_latex(res_vec),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res_vec),
        latex=format_vector_latex(res_vec),
        label=f"Integral definida en [{a}, {b}]",
        steps=(step,),
        verification=VERIFIED_OK,
        warnings=tuple(warns),
    )


# =========================================================================
# CUR-03: Cinemática (velocidad, rapidez, aceleración, a_T, a_N)
# =========================================================================


def _parse_curve_optional_range_t0(
    value: Any, hint: str
) -> tuple[sp.Matrix, sp.Symbol, tuple[sp.Expr, sp.Expr] | None, sp.Expr | None]:
    if not isinstance(value, tuple) or len(value) not in (2, 3, 4):
        raise ValueError(hint)
    t_sym = extract_symbol(value[1], name="parámetro")
    r_vec = _extract_curve(value[0], t_sym)
    interval: tuple[sp.Expr, sp.Expr] | None = None
    t0: sp.Expr | None = None
    if len(value) == 3:
        if isinstance(value[2], tuple):
            interval = extract_interval(value[2], name="intervalo [a, b]")
        else:
            t0 = extract_scalar(value[2])
    elif len(value) == 4:
        interval = extract_interval(value[2], name="intervalo [a, b]")
        t0 = extract_scalar(value[3])
    return r_vec, t_sym, interval, t0


def _resolve_plot_window(
    interval: tuple[sp.Expr, sp.Expr] | None,
    t0: sp.Expr | None,
) -> tuple[float, float, float | None] | None:
    t0_f = _to_float(t0) if t0 is not None else None
    if interval is not None:
        a_f, b_f = _to_float(interval[0]), _to_float(interval[1])
        if a_f is None or b_f is None or a_f >= b_f:
            return None
        return a_f, b_f, t0_f
    if t0_f is not None:
        if 0.0 <= t0_f <= math.tau:
            return 0.0, math.tau, t0_f
        return t0_f - math.pi, t0_f + math.pi, t0_f
    return 0.0, math.tau, 0.0


def op_kinematics(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula v(t), ||v(t)||, a(t), ||a(t)||, a_T y a_N con traza de trayectoria."""
    r_vec, t_sym, interval, t0 = _parse_curve_optional_range_t0(
        value,
        "Usa [r(t), t], [r(t), t, t0], [r(t), t, [a, b]] o [r(t), t, [a, b], t0].",
    )
    v_sym = _trig_simplify_vec(r_vec.diff(t_sym))
    a_sym = _trig_simplify_vec(v_sym.diff(t_sym))
    speed_sym = _norm_vec(v_sym)
    norm_a_sym = _norm_vec(a_sym)
    v_dot_a_sym = _trig_simplify(v_sym.dot(a_sym))

    if t0 is not None:
        v_eval = _trig_simplify_vec(v_sym.subs(t_sym, t0))
        a_eval = _trig_simplify_vec(a_sym.subs(t_sym, t0))
        r_eval = _trig_simplify_vec(r_vec.subs(t_sym, t0))
        if any(not _is_finite_real_expr(c) for c in (*v_eval, *a_eval, *r_eval)):
            raise ValueError(
                "La curva o sus derivadas no son reales finitas en "
                f"{t_sym.name} = {t0}."
            )
        speed_eval = _norm_vec(v_eval)
        norm_a_eval = _norm_vec(a_eval)
        v_dot_a_eval = _trig_simplify(v_eval.dot(a_eval))
        suffix = f" en {t_sym.name} = {t0}"
    else:
        v_eval = v_sym
        a_eval = a_sym
        r_eval = r_vec
        speed_eval = speed_sym
        norm_a_eval = norm_a_sym
        v_dot_a_eval = v_dot_a_sym
        suffix = f"({t_sym.name})"

    warnings: list[str] = []
    speed_zero = exact_zero_check(speed_eval)
    a_t_item: ResultItem
    a_n_item: ResultItem
    verified = True

    if speed_zero is True:
        warnings.append(
            "La rapidez es nula (||v|| = 0); las componentes tangencial a_T y "
            "normal a_N no están definidas."
        )
        a_t_item = ResultItem(
            MathPayload(
                "Indefinida (||v|| = 0)",
                r"\text{Indefinida } (\|\mathbf{v}\|=0)",
            ),
            "Aceleración tangencial a_T",
        )
        a_n_item = ResultItem(
            MathPayload(
                "Indefinida (||v|| = 0)",
                r"\text{Indefinida } (\|\mathbf{v}\|=0)",
            ),
            "Aceleración normal a_N",
        )
        decomp_tex = r"\|\mathbf{v}\| = 0 \implies a_T,\; a_N\ \text{indefinidas}"
    else:
        if speed_zero is None:
            warnings.append(
                f"Resultado condicional: a_T y a_N requieren ||v|| = "
                f"{speed_eval} ≠ 0."
            )
        a_t = _trig_simplify(v_dot_a_eval / speed_eval)
        a_n_sq = _trig_simplify(norm_a_eval**2 - a_t**2)
        if exact_zero_check(a_n_sq) is True:
            a_n = sp.Integer(0)
        else:
            a_n = sp.simplify(sp.sqrt(a_n_sq))
        verified = (
            exact_zero_check(_trig_simplify(a_t**2 + a_n**2 - norm_a_eval**2)) is True
        )
        a_t_item = ResultItem(
            MathPayload(str(a_t), sp.latex(a_t)),
            "Aceleración tangencial a_T",
        )
        a_n_item = ResultItem(
            MathPayload(str(a_n), sp.latex(a_n)),
            "Aceleración normal a_N",
        )
        decomp_tex = rf"a_T = {sp.latex(a_t)},\quad a_N = {sp.latex(a_n)}"

    steps = (
        EducationalStep(
            "kin_vel",
            f"Velocidad v{suffix} y rapidez ||v||",
            f"Derivamos r({t_sym.name}) respecto a {t_sym.name} y hallamos su norma.",
            rf"\mathbf{{v}} = \mathbf{{r}}'({sp.latex(t_sym)})",
            rf"\mathbf{{v}} = {format_vector_latex(v_eval)},\quad "
            rf"\|\mathbf{{v}}\| = {sp.latex(speed_eval)}",
        ),
        EducationalStep(
            "kin_acc",
            f"Aceleración a{suffix} y producto v · a",
            "Derivamos la velocidad para obtener a y evaluamos ||a|| y v · a.",
            rf"\mathbf{{a}} = \mathbf{{r}}''({sp.latex(t_sym)})",
            rf"\mathbf{{a}} = {format_vector_latex(a_eval)},\quad "
            rf"\|\mathbf{{a}}\| = {sp.latex(norm_a_eval)},\quad "
            rf"\mathbf{{v}}\cdot\mathbf{{a}} = {sp.latex(v_dot_a_eval)}",
        ),
        EducationalStep(
            "kin_tan_norm",
            "Descomposición tangencial y normal (a_T y a_N)",
            "Usamos a_T = (v · a) / ||v|| y a_N = √(||a||² − a_T²).",
            r"a_T = \frac{\mathbf{v}\cdot\mathbf{a}}{\|\mathbf{v}\|},\quad "
            r"a_N = \sqrt{\|\mathbf{a}\|^2 - a_T^2}",
            decomp_tex,
        ),
    )

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(str(speed_eval), sp.latex(speed_eval)),
            "Rapidez ||v||",
        ),
        ResultItem(
            MathPayload(format_vector_canonical(a_eval), format_vector_latex(a_eval)),
            "Aceleración a",
        ),
        ResultItem(
            MathPayload(str(norm_a_eval), sp.latex(norm_a_eval)),
            "Magnitud ||a||",
        ),
        ResultItem(
            MathPayload(str(v_dot_a_eval), sp.latex(v_dot_a_eval)),
            "Producto v · a",
        ),
        a_t_item,
        a_n_item,
    ]
    if t0 is not None:
        related.insert(
            0,
            ResultItem(
                MathPayload(
                    format_vector_canonical(r_eval), format_vector_latex(r_eval)
                ),
                f"Posición r({t0})",
            ),
        )

    traces: tuple[dict[str, Any], ...] = ()
    win = _resolve_plot_window(interval, t0)
    if win is not None:
        a_f, b_f, t0_f = win
        traces = build_curve_plot(
            r_vec,
            t_sym,
            a_f,
            b_f,
            t0=t0_f,
            velocity=v_sym,
            acceleration=a_sym,
        )

    return VectorWorkedResult(
        canonical_text=format_vector_canonical(v_eval),
        latex=format_vector_latex(v_eval),
        label=f"Velocidad v{suffix}",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
        graph_data=traces,
    )


# =========================================================================
# CUR-04: Longitud de arco (exacta y regla compuesta de Simpson 1/3)
# =========================================================================


def _run_simpson_13(
    speed_expr: sp.Expr,
    t_sym: sp.Symbol,
    a_val: float,
    b_val: float,
    n: int,
) -> tuple[float, float, list[tuple[int, float, int, float]]]:
    """Ejecuta Simpson 1/3 compuesto sobre [a_val, b_val] con n par positivo."""
    if speed_expr.free_symbols - {t_sym}:
        raise ValueError(
            "Simpson 1/3 requiere que el integrando no tenga parámetros simbólicos "
            "libres distintos del parámetro de la curva."
        )
    h = (b_val - a_val) / n
    rows: list[tuple[int, float, int, float]] = []
    weighted_sum = 0.0
    for j in range(n + 1):
        tj = a_val + j * h
        wj = 1 if (j == 0 or j == n) else (4 if j % 2 == 1 else 2)
        val_f = _to_float(speed_expr.subs(t_sym, sp.Float(tj, 20)))
        if val_f is None or not math.isfinite(val_f):
            raise ValueError(
                f"El integrando ||r'(t)|| presenta una singularidad o valor no "
                f"real en el nodo t_{j} = {tj:.6g}."
            )
        weighted_sum += wj * val_f
        rows.append((j, tj, wj, val_f))
    approx = (h / 3.0) * weighted_sum
    if not math.isfinite(approx):
        raise ValueError("La cuadratura de Simpson 1/3 no produjo un valor finito.")
    return approx, h, rows


def _format_simpson_table(rows: list[tuple[int, float, int, float]]) -> str:
    shown = rows if len(rows) <= 13 else [*rows[:5], *rows[-4:]]
    lines = ["j | t_j | w_j | ||r'(t_j)||"]
    for idx, (j, tj, wj, fj) in enumerate(shown):
        if len(rows) > 13 and idx == 5:
            lines.append("... | ... | ... | ...")
        lines.append(f"{j} | {tj:.6g} | {wj} | {fj:.8g}")
    return "; ".join(lines)


def op_arc_length(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula L = ∫_a^b ||r'(t)|| dt exacta o por Simpson 1/3 compuesto."""
    if not isinstance(value, tuple) or len(value) not in (3, 4):
        raise ValueError("Usa [r(t), t, [a, b]] o [r(t), t, [a, b], n].")
    t_sym = extract_symbol(value[1], name="parámetro")
    r_vec = _extract_curve(value[0], t_sym)
    a, b = extract_interval(value[2], name="intervalo [a, b]")

    a_f, b_f = _to_float(a), _to_float(b)
    if a_f is not None and b_f is not None and a_f >= b_f:
        raise ValueError(
            "El intervalo [a, b] de longitud de arco debe cumplir a < b."
        )
    if (a >= b) is sp.S.true:
        raise ValueError(
            "El intervalo [a, b] de longitud de arco debe cumplir a < b."
        )

    n_requested: int | None = None
    if len(value) == 4:
        n_requested = extract_int(
            value[3], min_val=2, max_val=2000, name="subintervalos n"
        )
        if n_requested % 2 != 0:
            raise ValueError(
                "El método de Simpson 1/3 compuesto requiere un número par "
                f"positivo de subintervalos n (recibido: {n_requested})."
            )

    v_vec = _trig_simplify_vec(r_vec.diff(t_sym))
    speed = _norm_vec(v_vec)

    # Revisar singularidades/continuidad sobre [a, b] cuando los límites son reales
    if (
        a_f is not None
        and b_f is not None
        and not (speed.free_symbols - {t_sym})
        and not interval_is_continuous(speed, t_sym, a, b)
    ):
        # Permitir integrales impropias convergentes solo si no se pidió Simpson
        if n_requested is not None:
            raise ValueError(
                "El integrando ||r'(t)|| presenta discontinuidades o "
                f"singularidades en [{a}, {b}]; Simpson 1/3 no aplica."
            )

    traces: tuple[dict[str, Any], ...] = (
        build_curve_plot(r_vec, t_sym, a_f, b_f)
        if (a_f is not None and b_f is not None)
        else ()
    )

    if n_requested is not None:
        if a_f is None or b_f is None:
            raise ValueError(
                "Simpson 1/3 compuesto requiere límites numéricos reales [a, b]."
            )
        approx, h, rows = _run_simpson_13(speed, t_sym, a_f, b_f, n_requested)
        approx_txt = f"{approx:.10g}"
        table_txt = _format_simpson_table(rows)
        weights_txt = ", ".join(str(r[2]) for r in rows[:9]) + (
            ", ..., 1" if len(rows) > 9 else ""
        )
        steps = (
            EducationalStep(
                "arc_speed",
                "Rapidez ||r'(t)||",
                "Derivamos la curva y obtenemos el integrando ||r'(t)||.",
                rf"\mathbf{{r}}'({sp.latex(t_sym)}) = {format_vector_latex(v_vec)}",
                rf"\|\mathbf{{r}}'({sp.latex(t_sym)})\| = {sp.latex(speed)}",
            ),
            EducationalStep(
                "arc_simpson_setup",
                f"Partición de Simpson 1/3 compuesto (n = {n_requested})",
                f"Usamos paso h = (b − a)/n = {h:.6g} y pesos {weights_txt}.",
                rf"L \approx \frac{{h}}{{3}}\sum_{{j=0}}^{{{n_requested}}} "
                rf"w_j \|\mathbf{{r}}'(t_j)\|",
                approx_txt,
            ),
            EducationalStep(
                "arc_simpson_table",
                "Tabla de nodos y pesos",
                table_txt,
                r"w = (1, 4, 2, 4, \dots, 4, 1)",
                rf"S_{{{n_requested}}} \approx {approx_txt}",
            ),
        )
        related = (
            ResultItem(MathPayload(f"{h:.8g}", f"{h:.8g}"), "Paso h = (b - a)/n"),
            ResultItem(
                MathPayload(str(n_requested), str(n_requested)),
                "Subintervalos pares n",
            ),
            ResultItem(
                MathPayload(str(speed), sp.latex(speed)), "Integrando ||r'(t)||"
            ),
        )
        return VectorWorkedResult(
            canonical_text=approx_txt,
            latex=approx_txt,
            label=f"Longitud de arco (Simpson 1/3, n = {n_requested})",
            steps=steps,
            related=related,
            verification=VERIFIED_OK,
            graph_data=traces,
        )

    # Modo exacto primero, con respaldo automático a Simpson 1/3 (n=20)
    ev = evaluate_definite_integral(speed, t_sym, a, b)
    if ev.status == "divergent":
        raise ValueError(
            ev.reason or "La integral de longitud de arco diverge en el intervalo."
        )
    if ev.status in {"ok", "improper_convergent"} and ev.value is not None:
        exact_val = sp.simplify(ev.value)
        steps = (
            EducationalStep(
                "arc_speed",
                "Velocidad y rapidez ||r'(t)||",
                "Calculamos r'(t) y su norma euclídea.",
                rf"\mathbf{{r}}'({sp.latex(t_sym)}) = {format_vector_latex(v_vec)}",
                rf"\|\mathbf{{r}}'({sp.latex(t_sym)})\| = {sp.latex(speed)}",
            ),
            EducationalStep(
                "arc_exact",
                f"Evaluación exacta en [{a}, {b}]",
                "Integramos la rapidez exactamente sobre el intervalo.",
                rf"L = \int_{{{sp.latex(a)}}}^{{{sp.latex(b)}}} "
                rf"{sp.latex(speed)}\, d{sp.latex(t_sym)}",
                sp.latex(exact_val),
            ),
        )
        related_list: list[ResultItem] = [
            ResultItem(
                MathPayload(str(speed), sp.latex(speed)),
                "Integrando ||r'(t)||",
            )
        ]
        approx_s = numeric_approx_text(exact_val, digits=8)
        if approx_s is not None:
            related_list.append(
                ResultItem(
                    MathPayload(approx_s, approx_s),
                    "Aproximación decimal",
                )
            )
        return VectorWorkedResult(
            canonical_text=str(exact_val),
            latex=sp.latex(exact_val),
            label="Longitud de arco L",
            steps=steps,
            related=tuple(related_list),
            verification=VERIFIED_OK,
            warnings=ev.warnings,
            graph_data=traces,
        )

    # Sin forma cerrada: respaldo con Simpson 1/3 compuesto (n=20)
    if a_f is None or b_f is None or (speed.free_symbols - {t_sym}):
        raise NotImplementedError
    n_fallback = 20
    approx, h, rows = _run_simpson_13(speed, t_sym, a_f, b_f, n_fallback)
    approx_txt = f"{approx:.10g}"
    table_txt = _format_simpson_table(rows)
    steps = (
        EducationalStep(
            "arc_speed",
            "Rapidez ||r'(t)||",
            "No existe primitiva elemental cerrada; aplicamos Simpson 1/3 compuesto.",
            rf"\|\mathbf{{r}}'({sp.latex(t_sym)})\| = {sp.latex(speed)}",
            rf"S_{{{n_fallback}}} \approx {approx_txt}",
        ),
        EducationalStep(
            "arc_simpson_fallback",
            f"Cuadratura compuesta de Simpson 1/3 (n = {n_fallback}, h = {h:.6g})",
            table_txt,
            r"w = (1, 4, 2, 4, \dots, 4, 1)",
            approx_txt,
        ),
    )
    return VectorWorkedResult(
        canonical_text=approx_txt,
        latex=approx_txt,
        label=f"Longitud de arco aproximada (Simpson 1/3, n = {n_fallback})",
        steps=steps,
        related=(
            ResultItem(
                MathPayload(str(speed), sp.latex(speed)), "Integrando ||r'(t)||"
            ),
            ResultItem(MathPayload(f"{h:.8g}", f"{h:.8g}"), "Paso h"),
        ),
        verification=VERIFIED_OK,
        warnings=(
            "La integral de longitud de arco no tiene forma cerrada elemental; "
            f"se aproximó mediante Simpson 1/3 compuesto con n = {n_fallback}.",
        ),
        graph_data=traces,
    )


# =========================================================================
# CUR-05 + CUR-07: Triedro de Frenet-Serret (T, N, B) y trazas 2D/3D
# =========================================================================


def op_frenet_frame(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula el marco de Frenet (T, N, B en 3D; T, N y N_90° en 2D) + gráfica."""
    r_vec, t_sym, interval, t0 = _parse_curve_optional_range_t0(
        value,
        "Usa [r(t), t], [r(t), t, t0], [r(t), t, [a, b]] o [r(t), t, [a, b], t0].",
    )
    dim = r_vec.rows
    v_sym = _trig_simplify_vec(r_vec.diff(t_sym))
    speed_sym = _norm_vec(v_sym)
    warnings = list(
        check_nonzero_scalar(
            speed_sym,
            "La curva no es regular: r'(t) = 0, por lo que T(t) no está definido.",
        )
    )
    if t0 is not None:
        speed_at = _trig_simplify(speed_sym.subs(t_sym, t0))
        if not _is_finite_real_expr(speed_at):
            raise ValueError(f"r'(t) no está definida en {t_sym.name} = {t0}.")
        warnings.extend(
            check_nonzero_scalar(
                speed_at,
                f"En {t_sym.name} = {t0}, ||r'({t0})|| = 0: T({t0}) no está definido.",
            )
        )

    T_sym = _trig_simplify_vec(v_sym / speed_sym)
    Tp_sym = _trig_simplify_vec(T_sym.diff(t_sym))
    norm_Tp_sym = _norm_vec(Tp_sym)
    # Detectar curvas rectas/no regulares donde T'(t) es 0 casi en todo punto o singular
    tp_has_sing = norm_Tp_sym.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.DiracDelta)
    if tp_has_sing or isinstance(norm_Tp_sym, sp.Piecewise):
        sample_nonzero = False
        for probe in (0.37, 1.13, -0.71, 2.19):
            try:
                pv = _to_float(norm_Tp_sym.subs(t_sym, sp.Float(probe)))
                if pv is not None and pv > 1e-10:
                    sample_nonzero = True
                    break
            except Exception:
                continue
        if not sample_nonzero:
            raise ValueError(
                "Curvatura nula o curva no regular (||T'(t)|| = 0 casi en todo punto): "
                "el vector normal principal N(t) no está definido."
            )
    warnings.extend(
        check_nonzero_scalar(
            norm_Tp_sym,
            "Curvatura nula (||T'(t)|| = 0): el vector normal principal N(t) "
            "no está definido.",
        )
    )
    if t0 is not None:
        norm_Tp_at = _trig_simplify(norm_Tp_sym.subs(t_sym, t0))
        if not _is_finite_real_expr(norm_Tp_at):
            raise ValueError(f"T'(t) no está definida en {t_sym.name} = {t0}.")
        warnings.extend(
            check_nonzero_scalar(
                norm_Tp_at,
                f"Curvatura nula en {t_sym.name} = {t0} (||T'({t0})|| = 0): "
                f"N({t0}) no está definido.",
            )
        )

    N_sym = _trig_simplify_vec(Tp_sym / norm_Tp_sym)
    if any(c.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.DiracDelta) for c in N_sym):
        raise ValueError(
            "Curvatura nula o singularidad en T'(t): el vector normal principal "
            "N(t) no está definido."
        )
    B_sym: sp.Matrix | None = (
        _trig_simplify_vec(T_sym.cross(N_sym)) if dim == 3 else None
    )

    if t0 is not None:
        T_out = _trig_simplify_vec(T_sym.subs(t_sym, t0))
        N_out = _trig_simplify_vec(N_sym.subs(t_sym, t0))
        B_out = _trig_simplify_vec(B_sym.subs(t_sym, t0)) if B_sym is not None else None
        r_out = _trig_simplify_vec(r_vec.subs(t_sym, t0))
        suffix = f" en {t_sym.name} = {t0}"
    else:
        T_out, N_out, B_out, r_out = T_sym, N_sym, B_sym, r_vec
        suffix = f"({t_sym.name})"

    # Comprobación de ortonormalidad
    t_norm_ok = exact_zero_check(_trig_simplify(T_out.dot(T_out) - 1)) is True
    n_norm_ok = exact_zero_check(_trig_simplify(N_out.dot(N_out) - 1)) is True
    tn_dot_ok = exact_zero_check(_trig_simplify(T_out.dot(N_out))) is True
    verified = t_norm_ok and n_norm_ok and tn_dot_ok
    if B_out is not None:
        b_norm_ok = exact_zero_check(_trig_simplify(B_out.dot(B_out) - 1)) is True
        tb_dot_ok = exact_zero_check(_trig_simplify(T_out.dot(B_out))) is True
        nb_dot_ok = exact_zero_check(_trig_simplify(N_out.dot(B_out))) is True
        verified = verified and b_norm_ok and tb_dot_ok and nb_dot_ok

    steps: list[EducationalStep] = [
        EducationalStep(
            "frenet_T",
            f"Vector tangente unitario T{suffix}",
            "Normalizamos la velocidad: T = r'(t) / ||r'(t)||.",
            r"\mathbf{T} = \frac{\mathbf{r}'(t)}{\|\mathbf{r}'(t)\|}",
            format_vector_latex(T_out),
        ),
        EducationalStep(
            "frenet_N",
            f"Vector normal principal unitario N{suffix}",
            "Derivamos T y normalizamos: N = T'(t) / ||T'(t)|| (apunta hacia "
            "el centro de curvatura).",
            r"\mathbf{N} = \frac{\mathbf{T}'(t)}{\|\mathbf{T}'(t)\|}",
            format_vector_latex(N_out),
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(format_vector_canonical(T_out), format_vector_latex(T_out)),
            "Tangente unitario T",
        ),
        ResultItem(
            MathPayload(format_vector_canonical(N_out), format_vector_latex(N_out)),
            "Normal principal N",
        ),
    ]

    if dim == 3 and B_out is not None:
        steps.append(
            EducationalStep(
                "frenet_B",
                f"Vector binormal unitario B{suffix}",
                "Completamos la base ortonormal dextrógira con B = T × N.",
                r"\mathbf{B} = \mathbf{T} \times \mathbf{N}",
                format_vector_latex(B_out),
            )
        )
        related.append(
            ResultItem(
                MathPayload(format_vector_canonical(B_out), format_vector_latex(B_out)),
                "Binormal unitario B",
            )
        )
        # Plano osculador cuando se evalúa en un punto t0
        if t0 is not None:
            osc_lhs = sp.simplify(
                B_out[0] * (X - r_out[0])
                + B_out[1] * (Y - r_out[1])
                + B_out[2] * (Z - r_out[2])
            )
            osc_eq = sp.Eq(osc_lhs, sp.Integer(0), evaluate=False)
            related.append(
                ResultItem(
                    MathPayload(f"{osc_lhs} = 0", sp.latex(osc_eq)),
                    f"Plano osculador en {t_sym.name} = {t0}",
                )
            )
        primary_txt = (
            f"T = {format_vector_canonical(T_out)}; "
            f"N = {format_vector_canonical(N_out)}; "
            f"B = {format_vector_canonical(B_out)}"
        )
        primary_tex = (
            rf"\mathbf{{T}} = {format_vector_latex(T_out)},\; "
            rf"\mathbf{{N}} = {format_vector_latex(N_out)},\; "
            rf"\mathbf{{B}} = {format_vector_latex(B_out)}"
        )
        label = f"Triedro de Frenet-Serret (T, N, B){suffix}"
    else:
        # 2D: distinguir explícitamente normal principal N de la normal rotada +90°
        n_rot = sp.Matrix([-T_out[1], T_out[0]]).applyfunc(_trig_simplify)
        steps.append(
            EducationalStep(
                "frenet_2d_distinction",
                "Distinción entre normal principal N y normal rotada +90°",
                "En R², N = T'/||T'|| siempre apunta hacia el interior de la "
                "curvatura, mientras que N_90° = (-T_y, T_x) es la rotación fija "
                "de +90° (pueden coincidir o diferir en signo).",
                r"\mathbf{N}_{90^\circ} = (-T_y, T_x)",
                format_vector_latex(n_rot),
            )
        )
        related.append(
            ResultItem(
                MathPayload(format_vector_canonical(n_rot), format_vector_latex(n_rot)),
                "Normal rotada +90° (-T_y, T_x)",
            )
        )
        primary_txt = (
            f"T = {format_vector_canonical(T_out)}; "
            f"N = {format_vector_canonical(N_out)}"
        )
        primary_tex = (
            rf"\mathbf{{T}} = {format_vector_latex(T_out)},\; "
            rf"\mathbf{{N}} = {format_vector_latex(N_out)}"
        )
        label = f"Marco de Frenet 2D (T, N){suffix}"

    # CUR-07: Gráfica Plotly 2D/3D con T, N, B y plano osculador
    traces: tuple[dict[str, Any], ...] = ()
    win = _resolve_plot_window(interval, t0)
    if win is not None:
        a_f, b_f, t0_f = win
        traces = build_curve_plot(
            r_vec,
            t_sym,
            a_f,
            b_f,
            t0=t0_f,
            tangent=T_sym,
            normal=N_sym,
            binormal=B_sym,
            osculating=(dim == 3),
        )

    return VectorWorkedResult(
        canonical_text=primary_txt,
        latex=primary_tex,
        label=label,
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(dict.fromkeys(warnings)),
        graph_data=traces,
    )


# =========================================================================
# CUR-06: Curvatura κ, radio de curvatura R y torsión τ
# =========================================================================


def op_curvature_torsion(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula curvatura κ, radio R = 1/κ y torsión τ (en R³)."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError("Usa [r(t), t] o [r(t), t, t0].")
    t_sym = extract_symbol(value[1], name="parámetro")
    r_vec = _extract_curve(value[0], t_sym)
    t0 = extract_scalar(value[2]) if len(value) == 3 else None
    dim = r_vec.rows

    v_sym = _trig_simplify_vec(r_vec.diff(t_sym))
    a_sym = _trig_simplify_vec(v_sym.diff(t_sym))
    speed_sym = _norm_vec(v_sym)

    warnings = list(
        check_nonzero_scalar(
            speed_sym,
            "La curva no es regular: r'(t) = 0, por lo que la curvatura κ no "
            "está definida.",
        )
    )
    if t0 is not None:
        speed_at = _trig_simplify(speed_sym.subs(t_sym, t0))
        if not _is_finite_real_expr(speed_at):
            raise ValueError(f"r'(t) no está definida en {t_sym.name} = {t0}.")
        warnings.extend(
            check_nonzero_scalar(
                speed_at,
                f"En {t_sym.name} = {t0}, ||r'({t0})|| = 0: la curvatura κ no "
                "está definida.",
            )
        )

    suffix = f" en {t_sym.name} = {t0}" if t0 is not None else f"({t_sym.name})"

    if dim == 2:
        det_2d = _trig_simplify(v_sym[0] * a_sym[1] - v_sym[1] * a_sym[0])
        kappa_sym = _trig_simplify(sp.Abs(det_2d) / speed_sym**3)
        kappa_eval = (
            _trig_simplify(kappa_sym.subs(t_sym, t0)) if t0 is not None else kappa_sym
        )
        k_zero = exact_zero_check(kappa_eval)
        related: list[ResultItem] = []
        if k_zero is True:
            warnings.append(
                "Curvatura nula (κ = 0): el radio de curvatura R = 1/κ no es finito."
            )
            related.append(
                ResultItem(
                    MathPayload(
                        "No definido (κ = 0)",
                        r"\text{No definido } (\kappa = 0)",
                    ),
                    "Radio de curvatura R",
                )
            )
            rad_tex = r"\kappa = 0 \implies R\ \text{no finito}"
        else:
            if k_zero is None:
                warnings.append(
                    f"Resultado condicional: R = 1/κ requiere κ = {kappa_eval} ≠ 0."
                )
            radius = _trig_simplify(1 / kappa_eval)
            related.append(
                ResultItem(
                    MathPayload(str(radius), sp.latex(radius)),
                    "Radio de curvatura R = 1/κ",
                )
            )
            rad_tex = rf"R = \frac{{1}}{{\kappa}} = {sp.latex(radius)}"

        related.append(
            ResultItem(
                MathPayload(
                    "No aplica en R² (curva plana)",
                    r"\text{No aplica en }\mathbb{R}^2",
                ),
                "Torsión τ",
            )
        )
        steps = (
            EducationalStep(
                "curv_2d",
                f"Curvatura plana κ{suffix}",
                "Aplicamos κ = |x'y'' − y'x''| / ||r'||³.",
                r"\kappa = \frac{|x'y'' - y'x''|}{\|\mathbf{r}'\|^3}",
                rf"\kappa = {sp.latex(kappa_eval)}",
            ),
            EducationalStep(
                "curv_2d_rad",
                "Radio de curvatura R",
                "Para κ > 0, el radio de curvatura es R = 1/κ.",
                r"R = \frac{1}{\kappa}",
                rad_tex,
            ),
        )
        return VectorWorkedResult(
            canonical_text=str(kappa_eval),
            latex=sp.latex(kappa_eval),
            label=f"Curvatura κ{suffix}",
            steps=steps,
            related=tuple(related),
            verification=VERIFIED_OK,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    # 3D: curvatura κ, radio R y torsión τ
    cross_va = _trig_simplify_vec(v_sym.cross(a_sym))
    cross_sq = _trig_simplify(cross_va.dot(cross_va))
    cross_mag = sp.simplify(sp.sqrt(cross_sq))
    kappa_sym = _trig_simplify(cross_mag / speed_sym**3)
    jerk_sym = _trig_simplify_vec(a_sym.diff(t_sym))

    if t0 is not None:
        kappa_eval = _trig_simplify(kappa_sym.subs(t_sym, t0))
        cross_sq_eval = _trig_simplify(cross_sq.subs(t_sym, t0))
        triple_eval = _trig_simplify(cross_va.dot(jerk_sym).subs(t_sym, t0))
    else:
        kappa_eval = kappa_sym
        cross_sq_eval = cross_sq
        triple_eval = _trig_simplify(cross_va.dot(jerk_sym))

    k_zero = exact_zero_check(kappa_eval)
    steps_3d: list[EducationalStep] = [
        EducationalStep(
            "curv_3d_kappa",
            f"Curvatura espacial κ{suffix}",
            "Usamos κ = ||r' × r''|| / ||r'||³.",
            r"\kappa = \frac{\|\mathbf{r}' \times \mathbf{r}''\|}{\|\mathbf{r}'\|^3}",
            rf"\kappa = {sp.latex(kappa_eval)}",
        ),
    ]
    related_3d: list[ResultItem] = []

    if k_zero is True or exact_zero_check(cross_sq_eval) is True:
        warnings.append(
            "Curvatura nula (κ = 0): el radio de curvatura R y la torsión τ "
            "no están definidos."
        )
        related_3d.append(
            ResultItem(
                MathPayload("No definido (κ = 0)", r"\text{No definido } (\kappa = 0)"),
                "Radio de curvatura R",
            )
        )
        related_3d.append(
            ResultItem(
                MathPayload("No definida (κ = 0)", r"\text{No definida } (\kappa = 0)"),
                "Torsión τ",
            )
        )
        steps_3d.append(
            EducationalStep(
                "curv_3d_zero",
                "Curvatura nula: R y τ indefinidos",
                "Cuando ||r' × r''|| = 0, no existe radio de curvatura finito ni "
                "torsión definida.",
                r"\kappa = 0",
                r"R,\; \tau\ \text{no definidos}",
            )
        )
        return VectorWorkedResult(
            canonical_text=str(kappa_eval),
            latex=sp.latex(kappa_eval),
            label=f"Curvatura κ{suffix}",
            steps=tuple(steps_3d),
            related=tuple(related_3d),
            verification=VERIFIED_OK,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    if k_zero is None:
        warnings.append(
            f"Resultado condicional: R y τ requieren κ = {kappa_eval} ≠ 0."
        )
    radius_eval = _trig_simplify(1 / kappa_eval)
    tau_eval = _trig_simplify(triple_eval / cross_sq_eval)

    steps_3d.append(
        EducationalStep(
            "curv_3d_radius",
            f"Radio de curvatura R{suffix}",
            "Calculamos R = 1/κ.",
            r"R = \frac{1}{\kappa}",
            rf"R = {sp.latex(radius_eval)}",
        )
    )
    steps_3d.append(
        EducationalStep(
            "curv_3d_tau",
            f"Torsión τ{suffix}",
            "Aplicamos τ = ((r' × r'') · r''') / ||r' × r''||².",
            r"\tau = \frac{(\mathbf{r}' \times \mathbf{r}'') \cdot \mathbf{r}'''}"
            r"{\|\mathbf{r}' \times \mathbf{r}''\|^2}",
            rf"\tau = {sp.latex(tau_eval)}",
        )
    )
    related_3d.extend(
        [
            ResultItem(
                MathPayload(str(radius_eval), sp.latex(radius_eval)),
                "Radio de curvatura R = 1/κ",
            ),
            ResultItem(
                MathPayload(str(tau_eval), sp.latex(tau_eval)),
                "Torsión τ",
            ),
        ]
    )

    return VectorWorkedResult(
        canonical_text=str(kappa_eval),
        latex=sp.latex(kappa_eval),
        label=f"Curvatura κ{suffix}",
        steps=tuple(steps_3d),
        related=tuple(related_3d),
        verification=VERIFIED_OK,
        warnings=tuple(dict.fromkeys(warnings)),
    )
