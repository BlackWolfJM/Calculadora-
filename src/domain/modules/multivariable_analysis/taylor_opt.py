"""Polinomios de Taylor, matriz hessiana, extremos locales/absolutos y Lagrange.

Implementa las operaciones DIF-06 a DIF-09 con verificación de derivadas parciales,
análisis de hessiana degenerada, detección de extremos en frontera completa y puntos
degenerados de restricciones (∇g = 0).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_equation,
    extract_int,
    extract_interval,
    extract_point_dict,
    extract_scalar,
    format_vector_canonical,
    format_vector_latex,
    require_items,
)
from src.domain.modules.multivariable_analysis.limits_diff import (
    VERIFIED_OK,
    eval_real_float,
    extract_variables,
    format_point_canonical,
    format_point_latex,
    sign_of_expr,
)
from src.domain.responses import MathPayload, ResultItem
from src.domain.steps import EducationalStep

# === Helpers de resolución real y deduplicación ===


def _fresh_symbol(base: str, forbidden: set[str]) -> sp.Symbol:
    name = base
    idx = 1
    while name in forbidden:
        name = f"{base}_{idx}"
        idx += 1
    forbidden.add(name)
    return sp.Symbol(name, real=True)


def _is_real_finite_number(expr: sp.Expr) -> bool:
    if expr.free_symbols:
        return False
    if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return False
    return eval_real_float(expr) is not None


def _points_close(p1: tuple[sp.Expr, ...], p2: tuple[sp.Expr, ...]) -> bool:
    if len(p1) != len(p2):
        return False
    for a, b in zip(p1, p2, strict=True):
        if exact_zero_check(a - b) is True:
            continue
        fa, fb = eval_real_float(a), eval_real_float(b)
        if fa is None or fb is None or abs(fa - fb) > 1e-8:
            return False
    return True


def _verify_equations(
    equations: list[sp.Expr], sub_map: dict[sp.Symbol, sp.Expr]
) -> bool:
    for eq in equations:
        try:
            res = sp.simplify(eq.subs(sub_map))
        except Exception:
            return False
        if exact_zero_check(res) is True:
            continue
        val = eval_real_float(res)
        if val is None or abs(val) > 1e-7:
            return False
    return True


def _solve_real_system(
    equations: list[sp.Expr],
    solve_vars: tuple[sp.Symbol, ...],
) -> tuple[list[dict[sp.Symbol, sp.Expr]], bool]:
    """Resuelve un sistema de ecuaciones en los reales y verifica cada candidato.

    Retorna `(soluciones_reales_verificadas, tiene_familia_infinita)`.
    """
    solutions: list[dict[sp.Symbol, sp.Expr]] = []
    has_infinite = False

    try:
        raw_sols = sp.solve(equations, list(solve_vars), dict=True)
    except Exception:
        raw_sols = []

    if isinstance(raw_sols, dict):
        raw_sols = [raw_sols]

    for sol in raw_sols:
        if not isinstance(sol, dict):
            continue
        if len(sol) < len(solve_vars):
            has_infinite = True
            continue
        complete: dict[sp.Symbol, sp.Expr] = {}
        parametric = False
        valid = True
        for v in solve_vars:
            if v not in sol:
                parametric = True
                break
            val = sp.simplify(sol[v])
            if val.free_symbols:
                parametric = True
                break
            if not _is_real_finite_number(val):
                valid = False
                break
            complete[v] = val
        if parametric:
            has_infinite = True
            continue
        if not valid:
            continue
        if not _verify_equations(equations, complete):
            continue
        coords = tuple(complete[v] for v in solve_vars)
        if not any(
            _points_close(coords, tuple(prev[v] for v in solve_vars))
            for prev in solutions
        ):
            solutions.append(complete)

    # Respaldo unidimensional si el sistema tiene 1 variable
    if not solutions and len(solve_vars) == 1 and len(equations) == 1:
        v = solve_vars[0]
        try:
            sset = sp.solveset(equations[0], v, domain=sp.S.Reals)
            if isinstance(sset, sp.FiniteSet):
                for item in sset:
                    val = sp.simplify(item)
                    if _is_real_finite_number(val) and _verify_equations(
                        equations, {v: val}
                    ):
                        solutions.append({v: val})
            elif sset is not sp.S.EmptySet and not isinstance(sset, sp.ConditionSet):
                has_infinite = True
        except Exception:
            pass

    return solutions, has_infinite


def _solve_1d_roots_in_interval(
    expr: sp.Expr,
    var: sp.Symbol,
    lo: sp.Expr,
    hi: sp.Expr,
    *,
    strict_interior: bool = False,
) -> list[sp.Expr]:
    """Encuentra raíces reales de `expr = 0` dentro de `[lo, hi]` (o `(lo, hi)`)."""
    lo_f = eval_real_float(lo)
    hi_f = eval_real_float(hi)
    if lo_f is None or hi_f is None:
        return []
    tol = 1e-9
    roots: list[sp.Expr] = []

    candidates: list[sp.Expr] = []
    try:
        sset = sp.solveset(expr, var, domain=sp.Interval(lo, hi))
        if isinstance(sset, sp.FiniteSet):
            candidates.extend(list(sset))
    except Exception:
        pass
    try:
        for item in sp.solve(expr, var):
            candidates.append(item)
    except Exception:
        pass

    for item in candidates:
        val = sp.simplify(item)
        fv = eval_real_float(val)
        if fv is None:
            continue
        if strict_interior:
            if not (lo_f + tol < fv < hi_f - tol):
                continue
        else:
            if not (lo_f - tol <= fv <= hi_f + tol):
                continue
        if not _verify_equations([expr], {var: val}):
            continue
        if not any(_points_close((val,), (prev,)) for prev in roots):
            roots.append(val)
    return roots


def _eval_expr_real(
    expr: sp.Expr, sub_map: dict[sp.Symbol, sp.Expr]
) -> sp.Expr | None:
    try:
        val = sp.simplify(expr.subs(sub_map))
    except Exception:
        return None
    if val.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        return None
    if not val.free_symbols and eval_real_float(val) is None:
        return None
    return val


def _multi_indices(dim: int, total_degree: int) -> list[tuple[int, ...]]:
    """Genera todos los multi-índices α ∈ ℕ^dim con |α| = total_degree."""
    if dim == 1:
        return [(total_degree,)]
    result: list[tuple[int, ...]] = []
    for first in range(total_degree + 1):
        for rest in _multi_indices(dim - 1, total_degree - first):
            result.append((first, *rest))
    return result


# === DIF-06: Polinomio de Taylor y matriz hessiana ===


def op_taylor_hessian(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-06: Gradiente, matriz hessiana H_f(P) y polinomio de Taylor T_k."""
    if not isinstance(value, tuple) or len(value) not in (3, 4):
        raise ValueError(
            "Usa [f, [x, y], [a, b]] o [f, [x, y], [a, b], orden] (orden entre 1 y 4)."
        )
    f = extract_scalar(value[0])
    variables = extract_variables(value[1], allowed_dims=(2, 3), name="variables")
    point = extract_point_dict(value[2], variables)
    order = (
        extract_int(value[3], min_val=1, max_val=4, name="orden de Taylor")
        if len(value) == 4
        else 2
    )

    coords = tuple(point[v] for v in variables)
    pt_str = format_point_canonical(coords)
    pt_ltx = format_point_latex(coords)

    f_p = _eval_expr_real(f, point)
    if f_p is None:
        raise ValueError(f"La función f no está definida en {pt_str}.")

    grad_sym = sp.Matrix([sp.simplify(sp.diff(f, v)) for v in variables])
    grad_vals = [_eval_expr_real(g, point) for g in grad_sym]
    if any(g is None for g in grad_vals):
        raise ValueError(f"El gradiente ∇f no está definido en {pt_str}.")
    grad_p = sp.Matrix(grad_vals)

    hess_sym = sp.hessian(f, variables)
    hess_p = hess_sym.subs(point).applyfunc(sp.simplify)
    if any(
        entry.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I) for entry in hess_p
    ):
        raise ValueError(f"La matriz hessiana H_f no está definida en {pt_str}.")
    det_h = sp.simplify(hess_p.det())

    # Expansión exacta de Taylor multi-índice hasta orden `order`
    taylor_terms: list[sp.Expr] = []
    deriv_cache: dict[tuple[int, ...], sp.Expr] = {}
    for deg in range(order + 1):
        for alpha in _multi_indices(len(variables), deg):
            diff_args: list[Any] = []
            denom = 1
            monomial = sp.Integer(1)
            for v, p_coord, a_k in zip(variables, coords, alpha, strict=True):
                if a_k > 0:
                    diff_args.extend([v, a_k])
                    denom *= math.factorial(a_k)
                    monomial *= (v - p_coord) ** a_k
            deriv_expr = sp.diff(f, *diff_args) if diff_args else f
            deriv_val = _eval_expr_real(deriv_expr, point)
            if deriv_val is None:
                raise ValueError(
                    f"Una derivada parcial de orden {deg} no está definida en {pt_str}."
                )
            deriv_cache[alpha] = deriv_val
            if exact_zero_check(deriv_val) is not True:
                taylor_terms.append(sp.Rational(1, denom) * deriv_val * monomial)

    taylor_poly = sp.expand(sum(taylor_terms, sp.Integer(0)))

    # Verificación exacta: todas las parciales de T_k en P coinciden con las de f
    verified = True
    for alpha, expected_val in deriv_cache.items():
        diff_args = []
        for v, a_k in zip(variables, alpha, strict=True):
            if a_k > 0:
                diff_args.extend([v, a_k])
        t_deriv = sp.diff(taylor_poly, *diff_args) if diff_args else taylor_poly
        t_val = sp.simplify(t_deriv.subs(point))
        if exact_zero_check(t_val - expected_val) is not True:
            verified = False
            break

    hess_ltx = sp.latex(hess_p, mat_delim="[", mat_str="matrix")
    vars_txt = ", ".join(v.name for v in variables)
    vars_ltx = ", ".join(sp.latex(v) for v in variables)

    steps = (
        EducationalStep(
            "tay_grad",
            "Valor y gradiente en el punto",
            f"Evaluamos f y ∇f en {pt_str} para los términos de orden 0 y 1.",
            rf"P = {pt_ltx}",
            rf"f(P) = {sp.latex(f_p)},\quad "
            rf"\nabla f(P) = {format_vector_latex(grad_p)}",
        ),
        EducationalStep(
            "tay_hess",
            "Matriz hessiana H_f(P)",
            "Calculamos todas las derivadas parciales segundas en el punto.",
            rf"H_f({vars_ltx}) = \left[\frac{{\partial^2 f}}"
            rf"{{\partial x_i \partial x_j}}\right]",
            rf"H_f{pt_ltx} = {hess_ltx}",
        ),
        EducationalStep(
            "tay_poly",
            f"Polinomio de Taylor de orden {order}",
            "Sumamos ∑ (D^α f(P) / α!) (X − P)^α para todo multi-índice "
            f"|α| ≤ {order}.",
            rf"T_{order}({vars_ltx}) = \sum_{{|\alpha|\le {order}}} "
            r"\frac{D^\alpha f(P)}{\alpha!}(X - P)^\alpha",
            rf"T_{order}({vars_ltx}) = {sp.latex(taylor_poly)}",
        ),
    )

    related = (
        ResultItem(MathPayload(str(f_p), sp.latex(f_p)), f"Valor f{pt_str}"),
        ResultItem(
            MathPayload(format_vector_canonical(grad_p), format_vector_latex(grad_p)),
            f"Gradiente ∇f{pt_str}",
        ),
        ResultItem(
            MathPayload(str(hess_p.tolist()), hess_ltx),
            f"Matriz hessiana H_f{pt_str}",
        ),
        ResultItem(
            MathPayload(str(det_h), sp.latex(det_h)),
            f"Determinante hessiano det(H_f{pt_str})",
        ),
    )

    return VectorWorkedResult(
        canonical_text=str(taylor_poly),
        latex=sp.latex(taylor_poly),
        label=f"Polinomio de Taylor T_{order}({vars_txt}) en {pt_str}",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
    )


# === DIF-07: Extremos locales sin restricciones ===


def _prove_even_power_definiteness(
    g_expr: sp.Expr, u_vars: tuple[sp.Symbol, ...]
) -> int | None:
    """Demuestra signo estricto (+1 mín, -1 máx) si g(u) es suma de potencias pares."""
    # Estrategia 1: forma polinomial expandida (ej. x^4 + y^4 o -(x^4 + x^2*y^2 + y^4))
    try:
        poly = sp.Poly(sp.expand(g_expr), *u_vars)
        terms = poly.terms()
        if terms:
            signs: set[int] = set()
            all_even = True
            pure_vars: set[int] = set()
            for monom, coeff in terms:
                if sum(monom) == 0:
                    if sign_of_expr(coeff) != 0:
                        all_even = False
                        break
                    continue
                if any(e % 2 != 0 for e in monom):
                    all_even = False
                    break
                s = sign_of_expr(coeff)
                if s not in (1, -1):
                    all_even = False
                    break
                signs.add(s)
                nonzero_idx = [i for i, e in enumerate(monom) if e > 0]
                if len(nonzero_idx) == 1:
                    pure_vars.add(nonzero_idx[0])
            if all_even and len(signs) == 1 and len(pure_vars) == len(u_vars):
                return next(iter(signs))
    except Exception:
        pass

    # Estrategia 2: suma explícita de potencias pares c_k * (h_k(u))^(2*m_k)
    add_terms = sp.Add.make_args(g_expr)
    if len(add_terms) >= len(u_vars):
        term_signs: set[int] = set()
        bases: list[sp.Expr] = []
        valid_sum = True
        for term in add_terms:
            coeff, rest = term.as_coeff_Mul()
            s = sign_of_expr(coeff)
            if s not in (1, -1):
                valid_sum = False
                break
            if isinstance(rest, sp.Pow):
                base, exp = rest.args
                if exp.is_Integer and exp.is_positive and int(exp) % 2 == 0:
                    term_signs.add(s)
                    bases.append(base)
                    continue
            valid_sum = False
            break
        if valid_sum and len(term_signs) == 1:
            zeros, has_inf = _solve_real_system(bases, u_vars)
            origin = tuple(sp.Integer(0) for _ in u_vars)
            if (
                not has_inf
                and len(zeros) == 1
                and _points_close(tuple(zeros[0][u] for u in u_vars), origin)
            ):
                return next(iter(term_signs))
    return None


def _classify_degenerate_critical_point(
    f: sp.Expr,
    variables: tuple[sp.Symbol, ...],
    point: dict[sp.Symbol, sp.Expr],
    f_val: sp.Expr,
) -> tuple[str, str]:
    """Analiza un punto crítico con hessiana degenerada (D = 0 o autovalor 0)."""
    u_vars = tuple(sp.Symbol(f"_u{i}", real=True) for i in range(len(variables)))
    shift = {v: point[v] + u for v, u in zip(variables, u_vars, strict=True)}
    g = sp.simplify(f.subs(shift) - f_val)

    # 1. Prueba de cambio de signo a lo largo de direcciones principales
    t = sp.Symbol("_t", real=True)
    directions: list[tuple[int, ...]] = []
    dim = len(variables)
    for i in range(dim):
        d = [0] * dim
        d[i] = 1
        directions.append(tuple(d))
    directions.append(tuple(1 for _ in range(dim)))
    if dim == 2:
        directions.append((1, -1))
    else:
        directions.extend([(1, -1, 0), (1, 0, -1), (0, 1, -1), (1, -1, 1)])

    seen_signs: set[int] = set()
    for d in directions:
        line_expr = g.subs({u: d_i * t for u, d_i in zip(u_vars, d, strict=True)})
        try:
            series = sp.series(line_expr, t, 0, 8).removeO()
            poly_t = sp.Poly(sp.expand(series), t)
            terms_t = sorted(poly_t.terms(), key=lambda item: item[0][0])
            for (deg,), coeff in terms_t:
                if deg == 0:
                    continue
                s = sign_of_expr(coeff)
                if s in (1, -1):
                    if deg % 2 == 1:
                        return (
                            "Punto de silla",
                            "Cambio de signo detectado por término dominante impar "
                            f"(orden {deg}) al perturbar el punto crítico.",
                        )
                    seen_signs.add(s)
                    break
        except Exception:
            continue

    if 1 in seen_signs and -1 in seen_signs:
        return (
            "Punto de silla",
            "f(P + Δ) − f(P) toma valores positivos y negativos en distintas "
            "direcciones cercanas al punto crítico.",
        )

    # 2. Prueba de definitud estricta por suma de potencias pares
    definite_sign = _prove_even_power_definiteness(g, u_vars)
    if definite_sign == 1:
        return (
            "Mínimo local",
            "Aunque la hessiana es degenerada, f(P + Δ) − f(P) es estrictamente "
            "positiva (suma de potencias pares) para todo Δ ≠ 0.",
        )
    if definite_sign == -1:
        return (
            "Máximo local",
            "Aunque la hessiana es degenerada, f(P + Δ) − f(P) es estrictamente "
            "negativa (suma de potencias pares negativas) para todo Δ ≠ 0.",
        )

    return (
        "Inconcluso (hessiana degenerada)",
        "El criterio de la segunda derivada es inconcluso (D = 0) y no se "
        "pudo demostrar definitud local estricta.",
    )


def _classify_critical_point(
    f: sp.Expr,
    variables: tuple[sp.Symbol, ...],
    hess_sym: sp.Matrix,
    point: dict[sp.Symbol, sp.Expr],
    f_val: sp.Expr,
) -> tuple[str, str, sp.Expr]:
    """Clasifica un punto crítico y devuelve `(etiqueta, detalle, det_H)`."""
    hess_p = hess_sym.subs(point).applyfunc(sp.simplify)
    det_h = sp.simplify(hess_p.det())

    if len(variables) == 2:
        f_xx = sp.simplify(hess_p[0, 0])
        s_d = sign_of_expr(det_h)
        s_xx = sign_of_expr(f_xx)
        if s_d == 1 and s_xx == 1:
            return "Mínimo local", f"D = {det_h} > 0 y f_xx = {f_xx} > 0.", det_h
        if s_d == 1 and s_xx == -1:
            return "Máximo local", f"D = {det_h} > 0 y f_xx = {f_xx} < 0.", det_h
        if s_d == -1:
            return "Punto de silla", f"D = {det_h} < 0.", det_h
        if s_d == 0:
            cls, detail = _classify_degenerate_critical_point(
                f, variables, point, f_val
            )
            return cls, detail, det_h
        return (
            "Inconcluso (parámetros simbólicos)",
            f"No es posible determinar el signo de D = {det_h}.",
            det_h,
        )

    # Caso 3D: menores principales de Sylvester + autovalores
    m1 = sp.simplify(hess_p[0, 0])
    m2 = sp.simplify(hess_p[:2, :2].det())
    m3 = det_h
    s1, s2, s3 = sign_of_expr(m1), sign_of_expr(m2), sign_of_expr(m3)
    if s1 == 1 and s2 == 1 and s3 == 1:
        return (
            "Mínimo local",
            f"Hessiana definida positiva (Δ₁={m1}>0, Δ₂={m2}>0, Δ₃={m3}>0).",
            det_h,
        )
    if s1 == -1 and s2 == 1 and s3 == -1:
        return (
            "Máximo local",
            f"Hessiana definida negativa (Δ₁={m1}<0, Δ₂={m2}>0, Δ₃={m3}<0).",
            det_h,
        )

    # Revisar autovalores para distinguir punto de silla vs degenerado
    try:
        eigs_raw = hess_p.eigenvals()
        eig_signs: list[int | None] = []
        for eig_val, mult in eigs_raw.items():
            eig_signs.extend([sign_of_expr(eig_val)] * int(mult))
        if any(s == 1 for s in eig_signs) and any(s == -1 for s in eig_signs):
            return (
                "Punto de silla",
                "La matriz hessiana es indefinida (autovalores positivos y negativos).",
                det_h,
            )
        if all(s == 1 for s in eig_signs):
            return "Mínimo local", "Todos los autovalores de H_f(P) son > 0.", det_h
        if all(s == -1 for s in eig_signs):
            return "Máximo local", "Todos los autovalores de H_f(P) son < 0.", det_h
        if any(s == 0 for s in eig_signs):
            cls, detail = _classify_degenerate_critical_point(
                f, variables, point, f_val
            )
            return cls, detail, det_h
    except Exception:
        pass

    return (
        "Inconcluso (hessiana degenerada)",
        "No se pudo clasificar por el criterio de la hessiana.",
        det_h,
    )


def op_local_extrema(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-07: Puntos críticos y clasificación de extremos locales (2D y 3D)."""
    raw_f, raw_vars = require_items(
        value, 2, "Usa [f, [x, y]] o [f, [x, y, z]]."
    )
    f = extract_scalar(raw_f)
    variables = extract_variables(raw_vars, allowed_dims=(2, 3), name="variables")

    grad = [sp.simplify(sp.diff(f, v)) for v in variables]
    hess_sym = sp.hessian(f, variables)
    sols, has_infinite = _solve_real_system(grad, variables)

    warnings: list[str] = []
    if has_infinite:
        warnings.append(
            "El sistema ∇f = 0 admite familias infinitas (continuas) de puntos "
            "estacionarios además de los puntos aislados reportados."
        )

    classified: list[tuple[tuple[sp.Expr, ...], sp.Expr, str, str, sp.Expr]] = []
    for sol in sols:
        f_val = _eval_expr_real(f, sol)
        if f_val is None:
            continue
        coords = tuple(sol[v] for v in variables)
        cls, detail, det_h = _classify_critical_point(
            f, variables, hess_sym, sol, f_val
        )
        classified.append((coords, f_val, cls, detail, det_h))
        if cls.startswith("Inconcluso"):
            warnings.append(
                f"En {format_point_canonical(coords)} el criterio de segunda "
                f"derivada resultó inconcluso: {detail}"
            )

    steps: list[EducationalStep] = [
        EducationalStep(
            "ext_grad",
            "Sistema de puntos críticos ∇f = 0",
            "Igualamos a cero todas las derivadas parciales primeras y buscamos "
            "soluciones reales.",
            r"\nabla f = \mathbf{0}",
            r",\quad ".join(
                rf"\frac{{\partial f}}{{\partial {sp.latex(v)}}} = {sp.latex(g)} = 0"
                for v, g in zip(variables, grad, strict=True)
            ),
        ),
        EducationalStep(
            "ext_hess",
            "Matriz hessiana y criterio de clasificación",
            "Evaluamos la matriz hessiana H_f en cada punto crítico real y "
            "aplicamos el criterio de segunda derivada (con análisis de orden "
            "superior cuando la hessiana es degenerada).",
            r"H_f = " + sp.latex(hess_sym, mat_delim="[", mat_str="matrix"),
            r"\text{Sin puntos críticos reales}"
            if not classified
            else r";\quad ".join(
                rf"{format_point_latex(c)}: \text{{{cls}}}"
                for c, _, cls, _, _ in classified
            ),
        ),
    ]

    if not classified:
        return VectorWorkedResult(
            canonical_text="Sin puntos críticos reales",
            latex=r"\text{Sin puntos críticos reales}",
            label="Extremos locales",
            steps=tuple(steps),
            warnings=tuple(warnings),
            verification=VERIFIED_OK if not has_infinite else None,
        )

    summary_parts = [
        f"{cls} en {format_point_canonical(coords)} (f = {f_val})"
        for coords, f_val, cls, _, _ in classified
    ]
    latex_parts = [
        rf"\text{{{cls} en }}{format_point_latex(coords)}\;(f = {sp.latex(f_val)})"
        for coords, f_val, cls, _, _ in classified
    ]

    related = tuple(
        ResultItem(
            MathPayload(
                f"{cls} en {format_point_canonical(coords)}; f = {f_val}; "
                f"det(H) = {det_h} ({detail})",
                rf"\text{{{cls} en }}{format_point_latex(coords)},\; "
                rf"f = {sp.latex(f_val)},\; \det(H) = {sp.latex(det_h)}",
            ),
            f"Punto crítico {format_point_canonical(coords)}",
        )
        for coords, f_val, cls, detail, det_h in classified
    )

    return VectorWorkedResult(
        canonical_text="; ".join(summary_parts),
        latex=r";\quad ".join(latex_parts),
        label="Clasificación de extremos locales",
        steps=tuple(steps),
        related=related,
        verification=VERIFIED_OK,
        warnings=tuple(warnings),
    )


# === DIF-08: Extremos absolutos en regiones compactas (rectángulo o disco) ===


@dataclass(frozen=True)
class _ExtremumCandidate:
    location_text: str
    location_latex: str
    value: sp.Expr
    source: str
    is_locus: bool = False
    coords: tuple[sp.Expr, sp.Expr] | None = None


def _compare_extrema_candidates(
    candidates: list[_ExtremumCandidate],
) -> tuple[sp.Expr, list[_ExtremumCandidate], sp.Expr, list[_ExtremumCandidate]]:
    """Identifica el mínimo y máximo globales junto con todos sus lugares."""
    scored: list[tuple[float, _ExtremumCandidate]] = []
    for cand in candidates:
        fv = eval_real_float(cand.value)
        if fv is None:
            raise ValueError(
                "No se pueden ordenar extremos absolutos con parámetros simbólicos."
            )
        scored.append((fv, cand))

    if not scored:
        raise ValueError("No se encontraron candidatos evaluables en la región.")

    min_num = min(s[0] for s in scored)
    max_num = max(s[0] for s in scored)

    min_cands = [c for fv, c in scored if abs(fv - min_num) <= 1e-8]
    max_cands = [c for fv, c in scored if abs(fv - max_num) <= 1e-8]

    def _dedup_and_prefer_locus(
        items: list[_ExtremumCandidate],
    ) -> list[_ExtremumCandidate]:
        loci = [it for it in items if it.is_locus]
        pts = [it for it in items if not it.is_locus]
        out: list[_ExtremumCandidate] = []
        seen_txt: set[str] = set()
        for loc in loci:
            if loc.location_text not in seen_txt:
                seen_txt.add(loc.location_text)
                out.append(loc)
        for pt in pts:
            # Si ya existe un lugar de frontera completa (disco), no duplicar un punto
            if pt.source == "frontera" and any(
                "toda la frontera" in loc.location_text for loc in loci
            ):
                continue
            if pt.coords is not None and any(
                prev.coords is not None and _points_close(pt.coords, prev.coords)
                for prev in out
            ):
                continue
            if pt.location_text not in seen_txt:
                seen_txt.add(pt.location_text)
                out.append(pt)
        return out

    min_clean = _dedup_and_prefer_locus(min_cands)
    max_clean = _dedup_and_prefer_locus(max_cands)
    return min_clean[0].value, min_clean, max_clean[0].value, max_clean


def _format_circle_equation(
    x0: sp.Expr, y0: sp.Expr, radius: sp.Expr
) -> tuple[str, str]:
    x, y = sp.symbols("x y", real=True)
    lhs = (x - x0) ** 2 + (y - y0) ** 2
    r2 = sp.simplify(radius**2)
    return f"{lhs} = {r2}", rf"{sp.latex(lhs)} = {sp.latex(r2)}"


def _check_compact_continuity(
    f: sp.Expr,
    x_v: sp.Symbol,
    y_v: sp.Symbol,
    region_kind: str,
    region_params: tuple[float, ...],
) -> None:
    """Rechaza singularidades/polos de f dentro o sobre el compacto (Weierstrass)."""
    _, denom = sp.fraction(sp.together(f))
    has_denom = denom != 1 and bool(denom.free_symbols & {x_v, y_v})
    logs = [n.args[0] for n in f.atoms(sp.log) if n.args[0].free_symbols & {x_v, y_v}]
    sqrts = [
        p.base
        for p in f.atoms(sp.Pow)
        if p.exp.is_Rational
        and p.exp.q % 2 == 0
        and (p.base.free_symbols & {x_v, y_v})
    ]
    if not (has_denom or logs or sqrts):
        return

    def _in_region(px: float, py: float) -> bool:
        if region_kind == "rect":
            x0, x1, y0, y1 = region_params
            return (x0 - 1e-9) <= px <= (x1 + 1e-9) and (y0 - 1e-9) <= py <= (
                y1 + 1e-9
            )
        cx, cy, r_val = region_params
        return (px - cx) ** 2 + (py - cy) ** 2 <= (r_val + 1e-9) ** 2

    # 1. Comprobar ceros del denominador (puntos críticos de denom o origen/centro)
    if has_denom:
        check_pts: list[tuple[float, float]] = []
        if region_kind == "rect":
            x0, x1, y0, y1 = region_params
            check_pts.extend(
                [
                    (0.0, 0.0),
                    ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                    (x0, y0),
                    (x1, y1),
                ]
            )
        else:
            cx, cy, _ = region_params
            check_pts.extend([(0.0, 0.0), (cx, cy)])
        try:
            grad_d = [sp.diff(denom, x_v), sp.diff(denom, y_v)]
            crit_d, _ = _solve_real_system(grad_d, (x_v, y_v))
            for pt in crit_d:
                px = eval_real_float(pt[0])
                py = eval_real_float(pt[1])
                if px is not None and py is not None:
                    check_pts.append((px, py))
        except Exception:
            pass
        for px, py in check_pts:
            if not _in_region(px, py):
                continue
            dval = eval_real_float(denom.subs({x_v: px, y_v: py}))
            if dval is not None and abs(dval) < 1e-9:
                raise ValueError(
                    f"La función presenta una singularidad (denominador nulo en "
                    f"({px:g}, {py:g})) dentro del dominio compacto; "
                    "el teorema de Weierstrass no aplica."
                )

    # 2. Muestreo acotado de malla 7×7 para detectar polos/restricciones de dominio
    if region_kind == "rect":
        x0, x1, y0, y1 = region_params
        xs = [x0 + (x1 - x0) * i / 6.0 for i in range(7)]
        ys = [y0 + (y1 - y0) * j / 6.0 for j in range(7)]
        grid = [(px, py) for px in xs for py in ys]
    else:
        cx, cy, r_val = region_params
        grid = [(cx, cy)]
        for frac in (0.5, 1.0):
            for k in range(8):
                ang = 2.0 * math.pi * k / 8.0
                grid.append(
                    (
                        cx + frac * r_val * math.cos(ang),
                        cy + frac * r_val * math.sin(ang),
                    )
                )
    for px, py in grid:
        if has_denom:
            dval = eval_real_float(denom.subs({x_v: px, y_v: py}))
            if dval is not None and abs(dval) < 1e-9:
                raise ValueError(
                    "La función tiene una singularidad (denominador nulo) en el "
                    "dominio compacto; el teorema de Weierstrass no aplica."
                )
        for lg in logs:
            lval = eval_real_float(lg.subs({x_v: px, y_v: py}))
            if lval is not None and lval <= 1e-9:
                raise ValueError(
                    "La función no está definida en todo el compacto (argumento "
                    "no positivo en logaritmo); Weierstrass no aplica."
                )
        for sq in sqrts:
            sval = eval_real_float(sq.subs({x_v: px, y_v: py}))
            if sval is not None and sval < -1e-9:
                raise ValueError(
                    "La función no es real en todo el compacto (raíz de número "
                    "negativo); Weierstrass no aplica."
                )


def op_absolute_extrema(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-08: Extremos absolutos en rectángulo [[x0,x1],[y0,y1]] o disco [x0,y0,R]."""
    raw_f, raw_vars, raw_region = require_items(
        value,
        3,
        "Usa [f, [x, y], [[x0, x1], [y0, y1]]] o [f, [x, y], [x0, y0, R]].",
    )
    f = extract_scalar(raw_f)
    x_v, y_v = extract_variables(raw_vars, allowed_dims=(2,), name="variables (2D)")

    if not isinstance(raw_region, tuple):
        raise ValueError(
            "La región debe ser un rectángulo [[x0, x1], [y0, y1]] o disco [x0, y0, R]."
        )

    candidates: list[_ExtremumCandidate] = []
    grad = [sp.simplify(sp.diff(f, x_v)), sp.simplify(sp.diff(f, y_v))]
    interior_sols, _ = _solve_real_system(grad, (x_v, y_v))
    steps: list[EducationalStep] = []

    if len(raw_region) == 2 and all(isinstance(r, tuple) for r in raw_region):
        # === REGIÓN RECTANGULAR ===
        x0, x1 = extract_interval(raw_region[0], name="intervalo en x")
        y0, y1 = extract_interval(raw_region[1], name="intervalo en y")
        x0f, x1f = eval_real_float(x0), eval_real_float(x1)
        y0f, y1f = eval_real_float(y0), eval_real_float(y1)
        if (
            x0f is None
            or x1f is None
            or y0f is None
            or y1f is None
            or x0f >= x1f
            or y0f >= y1f
        ):
            raise ValueError(
                "El rectángulo requiere cotas reales numéricas con x0 < x1 e y0 < y1."
            )
        _check_compact_continuity(f, x_v, y_v, "rect", (x0f, x1f, y0f, y1f))
        region_desc = f"[{x0}, {x1}] × [{y0}, {y1}]"
        region_ltx = (
            rf"\left[{sp.latex(x0)}, {sp.latex(x1)}\right] \times "
            rf"\left[{sp.latex(y0)}, {sp.latex(y1)}\right]"
        )

        # 1. Puntos críticos interiores
        interior_found: list[str] = []
        for sol in interior_sols:
            px, py = sol[x_v], sol[y_v]
            pxf, pyf = eval_real_float(px), eval_real_float(py)
            if (
                pxf is not None
                and pyf is not None
                and x0f < pxf < x1f
                and y0f < pyf < y1f
            ):
                val = _eval_expr_real(f, sol)
                if val is not None:
                    pt_txt = format_point_canonical((px, py))
                    interior_found.append(f"{pt_txt} → {val}")
                    candidates.append(
                        _ExtremumCandidate(
                            pt_txt,
                            format_point_latex((px, py)),
                            val,
                            "interior",
                            coords=(px, py),
                        )
                    )

        # 2. Cuatro aristas de la frontera (detectando aristas constantes)
        edges = [
            (y_v, y0, x_v, x0, x1, f"segmento {y_v} = {y0}, {x_v} ∈ [{x0}, {x1}]"),
            (y_v, y1, x_v, x0, x1, f"segmento {y_v} = {y1}, {x_v} ∈ [{x0}, {x1}]"),
            (x_v, x0, y_v, y0, y1, f"segmento {x_v} = {x0}, {y_v} ∈ [{y0}, {y1}]"),
            (x_v, x1, y_v, y0, y1, f"segmento {x_v} = {x1}, {y_v} ∈ [{y0}, {y1}]"),
        ]
        boundary_notes: list[str] = []
        for fix_v, fix_val, free_v, lo, hi, edge_lbl in edges:
            g_edge = sp.simplify(f.subs(fix_v, fix_val))
            if free_v not in g_edge.free_symbols:
                val = _eval_expr_real(g_edge, {})
                if val is not None:
                    boundary_notes.append(f"{edge_lbl} (constante = {val})")
                    candidates.append(
                        _ExtremumCandidate(
                            edge_lbl,
                            rf"\text{{{edge_lbl}}}",
                            val,
                            "frontera",
                            is_locus=True,
                        )
                    )
            else:
                dg = sp.simplify(sp.diff(g_edge, free_v))
                for root in _solve_1d_roots_in_interval(
                    dg, free_v, lo, hi, strict_interior=True
                ):
                    pt_map = {fix_v: fix_val, free_v: root}
                    val = _eval_expr_real(f, pt_map)
                    if val is not None:
                        coords_pt = (pt_map[x_v], pt_map[y_v])
                        pt_txt = format_point_canonical(coords_pt)
                        boundary_notes.append(f"{pt_txt} → {val}")
                        candidates.append(
                            _ExtremumCandidate(
                                pt_txt,
                                format_point_latex(coords_pt),
                                val,
                                "frontera",
                                coords=coords_pt,
                            )
                        )

        # 3. Cuatro vértices
        for vx, vy in itertools.product((x0, x1), (y0, y1)):
            val = _eval_expr_real(f, {x_v: vx, y_v: vy})
            if val is not None:
                pt_txt = format_point_canonical((vx, vy))
                candidates.append(
                    _ExtremumCandidate(
                        pt_txt,
                        format_point_latex((vx, vy)),
                        val,
                        "vértice",
                        coords=(vx, vy),
                    )
                )

        steps.append(
            EducationalStep(
                "abs_rect_int",
                "Puntos críticos interiores del rectángulo",
                f"Buscamos soluciones de ∇f = 0 estrictamente dentro de {region_desc}.",
                rf"\nabla f = \mathbf{{0}} \text{{ en }} {region_ltx}",
                r"\text{Ninguno}"
                if not interior_found
                else r",\quad ".join(interior_found),
            )
        )
        steps.append(
            EducationalStep(
                "abs_rect_bdry",
                "Análisis de las 4 aristas y vértices",
                "Restringimos f a cada lado del rectángulo, detectando aristas "
                "constantes, puntos críticos en frontera y los 4 vértices.",
                rf"\partial\left({region_ltx}\right)",
                r"\text{Vértices y aristas evaluados}"
                if not boundary_notes
                else r";\; ".join(boundary_notes[:4]),
            )
        )

    elif len(raw_region) == 3 and not any(isinstance(r, tuple) for r in raw_region):
        # === REGIÓN DISCO ===
        x0 = extract_scalar(raw_region[0])
        y0 = extract_scalar(raw_region[1])
        radius = extract_scalar(raw_region[2])
        x0f, y0f, rf_val = (
            eval_real_float(x0),
            eval_real_float(y0),
            eval_real_float(radius),
        )
        if x0f is None or y0f is None or rf_val is None or rf_val <= 0:
            raise ValueError(
                "El disco [x0, y0, R] requiere centro real y radio R > 0."
            )
        _check_compact_continuity(f, x_v, y_v, "disk", (x0f, y0f, rf_val))
        circle_txt, circle_ltx = _format_circle_equation(x0, y0, radius)
        region_desc = f"disco centrado en ({x0}, {y0}) de radio {radius}"
        r2_ltx = sp.latex(sp.simplify(radius**2))
        region_ltx = (
            rf"({sp.latex(x_v - x0)})^2 + ({sp.latex(y_v - y0)})^2 \le {r2_ltx}"
        )

        # 1. Puntos críticos interiores
        interior_found = []
        for sol in interior_sols:
            px, py = sol[x_v], sol[y_v]
            pxf, pyf = eval_real_float(px), eval_real_float(py)
            if (
                pxf is not None
                and pyf is not None
                and (pxf - x0f) ** 2 + (pyf - y0f) ** 2 < rf_val**2 - 1e-9
            ):
                val = _eval_expr_real(f, sol)
                if val is not None:
                    pt_txt = format_point_canonical((px, py))
                    interior_found.append(f"{pt_txt} → {val}")
                    candidates.append(
                        _ExtremumCandidate(
                            pt_txt,
                            format_point_latex((px, py)),
                            val,
                            "interior",
                            coords=(px, py),
                        )
                    )

        # 2. Frontera circular: parametrización + detección de constancia + Lagrange
        t = sp.Symbol("_t", real=True)
        x_t = x0 + radius * sp.cos(t)
        y_t = y0 + radius * sp.sin(t)
        h_t = sp.trigsimp(sp.simplify(f.subs({x_v: x_t, y_v: y_t})))
        dh_t = sp.trigsimp(sp.simplify(sp.diff(h_t, t)))

        if t not in h_t.free_symbols or exact_zero_check(dh_t) is True:
            val = _eval_expr_real(h_t, {t: sp.Integer(0)})
            if val is not None:
                locus_txt = f"toda la frontera {circle_txt}"
                locus_ltx = rf"\text{{toda la frontera }}{circle_ltx}"
                candidates.append(
                    _ExtremumCandidate(
                        locus_txt,
                        locus_ltx,
                        val,
                        "frontera",
                        is_locus=True,
                    )
                )
                bdry_after = (
                    rf"f = {sp.latex(val)} \text{{ constante en }} {circle_ltx}"
                )
            else:
                bdry_after = r"\text{Frontera evaluada}"
        else:
            bdry_pts: list[tuple[sp.Expr, sp.Expr]] = []
            # 2a. Método de Lagrange sobre el círculo (da radicales algebraicos exactos)
            lam = _fresh_symbol("lam", {x_v.name, y_v.name})
            g_circ = (x_v - x0) ** 2 + (y_v - y0) ** 2 - radius**2
            lag_eqs = [
                sp.diff(f, x_v) - lam * sp.diff(g_circ, x_v),
                sp.diff(f, y_v) - lam * sp.diff(g_circ, y_v),
                g_circ,
            ]
            lag_sols, _ = _solve_real_system(lag_eqs, (x_v, y_v, lam))
            for sol in lag_sols:
                pt = (sol[x_v], sol[y_v])
                if not any(_points_close(pt, prev) for prev in bdry_pts):
                    bdry_pts.append(pt)

            # 2b. Respaldo paramétrico h'(t) = 0 en [0, 2π)
            for root_t in _solve_1d_roots_in_interval(
                dh_t, t, sp.Integer(0), 2 * sp.pi, strict_interior=False
            ):
                px = sp.simplify(x_t.subs(t, root_t))
                py = sp.simplify(y_t.subs(t, root_t))
                pt = (px, py)
                if not any(_points_close(pt, prev) for prev in bdry_pts):
                    bdry_pts.append(pt)

            # Evaluar cada candidato hallado sobre la frontera circular
            for px, py in bdry_pts:
                val = _eval_expr_real(f, {x_v: px, y_v: py})
                if val is not None:
                    candidates.append(
                        _ExtremumCandidate(
                            format_point_canonical((px, py)),
                            format_point_latex((px, py)),
                            val,
                            "frontera",
                            coords=(px, py),
                        )
                    )
            bdry_after = (
                r",\quad ".join(format_point_latex(pt) for pt in bdry_pts[:6])
                if bdry_pts
                else r"\text{Sin críticos adicionales en frontera}"
            )

        steps.append(
            EducationalStep(
                "abs_disk_int",
                "Puntos críticos interiores del disco",
                f"Resolvemos ∇f = 0 en el interior del {region_desc}.",
                rf"\nabla f = \mathbf{{0}},\quad {region_ltx}",
                r"\text{Ninguno}"
                if not interior_found
                else r",\quad ".join(interior_found),
            )
        )
        steps.append(
            EducationalStep(
                "abs_disk_bdry",
                "Análisis de la frontera circular",
                f"Restringimos f a la circunferencia {circle_txt} mediante "
                "parametrización trigonométrica y multiplicadores de Lagrange.",
                circle_ltx,
                bdry_after,
            )
        )
    else:
        raise ValueError(
            "Región no reconocida: usa rectángulo [[x0, x1], [y0, y1]] o "
            "disco [x0, y0, R]."
        )

    min_val, min_locs, max_val, max_locs = _compare_extrema_candidates(candidates)
    min_where = " y ".join(c.location_text for c in min_locs)
    max_where = " y ".join(c.location_text for c in max_locs)
    min_where_ltx = r",\ ".join(c.location_latex for c in min_locs)
    max_where_ltx = r",\ ".join(c.location_latex for c in max_locs)

    steps.append(
        EducationalStep(
            "abs_compare",
            "Comparación global de candidatos (Teorema de Weierstrass)",
            "Por continuidad sobre una región cerrada y acotada, el mínimo y "
            "máximo absolutos se alcanzan entre los candidatos del interior y "
            "de la frontera.",
            rf"f({sp.latex(x_v)}, {sp.latex(y_v)}) = {sp.latex(f)}",
            rf"\min = {sp.latex(min_val)}\text{{ en }}{min_where_ltx};"
            rf"\quad \max = {sp.latex(max_val)}\text{{ en }}{max_where_ltx}",
        )
    )

    canonical = (
        f"Mínimo absoluto: {min_val} en {min_where}; "
        f"Máximo absoluto: {max_val} en {max_where}"
    )
    latex = (
        rf"\min = {sp.latex(min_val)}\;\text{{en}}\;{min_where_ltx};"
        rf"\quad \max = {sp.latex(max_val)}\;\text{{en}}\;{max_where_ltx}"
    )
    related = (
        ResultItem(
            MathPayload(
                f"{min_val} en {min_where}",
                rf"{sp.latex(min_val)}\;\text{{en}}\;{min_where_ltx}",
            ),
            "Mínimo absoluto",
        ),
        ResultItem(
            MathPayload(
                f"{max_val} en {max_where}",
                rf"{sp.latex(max_val)}\;\text{{en}}\;{max_where_ltx}",
            ),
            "Máximo absoluto",
        ),
    )
    return VectorWorkedResult(
        canonical_text=canonical,
        latex=latex,
        label=f"Extremos absolutos en {region_desc}",
        steps=tuple(steps),
        related=related,
        verification=VERIFIED_OK,
    )


# === DIF-09: Multiplicadores de Lagrange (1 o 2 restricciones) ===


def op_lagrange_multipliers(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-09: Optimización con 1 o 2 restricciones incluyendo puntos degenerados."""
    raw_f, raw_constraints, raw_vars = require_items(
        value,
        3,
        "Usa [f, g = 0, [x, y]] o [f, [g1 = 0, g2 = 0], [x, y, z]].",
    )
    f = extract_scalar(raw_f)
    variables = extract_variables(raw_vars, allowed_dims=(2, 3), name="variables")

    if isinstance(raw_constraints, tuple):
        if len(raw_constraints) not in (1, 2):
            raise ValueError("Se admiten 1 o 2 restricciones de igualdad.")
        eqs_in = tuple(
            extract_equation(c, allow_expr_as_zero=True, name="restricción")
            for c in raw_constraints
        )
    else:
        eqs_in = (
            extract_equation(
                raw_constraints, allow_expr_as_zero=True, name="restricción"
            ),
        )

    if len(eqs_in) >= len(variables):
        raise ValueError(
            "El número de restricciones debe ser menor que el número de variables."
        )

    constraints = [sp.simplify(eq.lhs - eq.rhs) for eq in eqs_in]
    forbidden = {v.name for v in variables} | {
        s.name for s in f.free_symbols
    } | {s.name for g in constraints for s in g.free_symbols}
    lambdas = tuple(
        _fresh_symbol("lambda" if len(constraints) == 1 else f"l{i + 1}", forbidden)
        for i in range(len(constraints))
    )

    grad_f = [sp.simplify(sp.diff(f, v)) for v in variables]
    grad_gs = [[sp.simplify(sp.diff(g, v)) for v in variables] for g in constraints]

    # Sistema regular de Lagrange: ∇f = Σ λ_k ∇g_k, g_k = 0
    lag_eqs: list[sp.Expr] = []
    for i in range(len(variables)):
        rhs_i = sum(
            lambdas[k] * grad_gs[k][i] for k in range(len(constraints))
        )
        lag_eqs.append(sp.simplify(grad_f[i] - rhs_i))
    lag_eqs.extend(constraints)

    reg_sols, has_infinite = _solve_real_system(lag_eqs, (*variables, *lambdas))

    # Puntos degenerados de las restricciones (donde falla la regularidad ∇g = 0
    # o ∇g1 × ∇g2 = 0)
    if len(constraints) == 1:
        deg_eqs = grad_gs[0] + constraints
    else:
        v1 = sp.Matrix(grad_gs[0])
        v2 = sp.Matrix(grad_gs[1])
        cross_g = v1.cross(v2)
        deg_eqs = [sp.simplify(cross_g[i]) for i in range(3)] + constraints
    deg_sols, _ = _solve_real_system(deg_eqs, variables)

    # Recopilar todos los candidatos reales
    # `(coords, f_val, lambda_vals | None, is_degenerate)`
    all_cands: list[
        tuple[tuple[sp.Expr, ...], sp.Expr, tuple[sp.Expr, ...] | None, bool]
    ] = []

    for sol in reg_sols:
        pt_map = {v: sol[v] for v in variables}
        f_val = _eval_expr_real(f, pt_map)
        if f_val is None:
            continue
        coords = tuple(sol[v] for v in variables)
        lam_vals = tuple(sol[lam] for lam in lambdas)
        if not any(_points_close(coords, prev[0]) for prev in all_cands):
            all_cands.append((coords, f_val, lam_vals, False))

    degenerate_added: list[tuple[sp.Expr, ...]] = []
    for sol in deg_sols:
        f_val = _eval_expr_real(f, sol)
        if f_val is None:
            continue
        coords = tuple(sol[v] for v in variables)
        if not any(_points_close(coords, prev[0]) for prev in all_cands):
            all_cands.append((coords, f_val, None, True))
            degenerate_added.append(coords)

    warnings: list[str] = []
    if has_infinite:
        warnings.append(
            "El sistema de Lagrange admite familias continuas de soluciones "
            "además de los candidatos aislados."
        )
    if degenerate_added:
        pts_txt = ", ".join(format_point_canonical(c) for c in degenerate_added)
        warnings.append(
            f"Se detectaron puntos degenerados de la restricción (∇g = 0 o "
            f"gradientes dependientes) en {pts_txt}; se evaluaron por separado."
        )

    steps: list[EducationalStep] = [
        EducationalStep(
            "lag_sys",
            "Sistema de multiplicadores de Lagrange",
            "Planteamos ∇f = ∑ λ_k ∇g_k junto con las ecuaciones de restricción.",
            r"\nabla f = \sum_k \lambda_k \nabla g_k,\quad g_k = 0",
            r";\quad ".join(rf"{sp.latex(eq)} = 0" for eq in lag_eqs),
        ),
        EducationalStep(
            "lag_deg",
            "Revisión de puntos degenerados de la restricción",
            "Comprobamos por separado los puntos donde los gradientes de las "
            "restricciones se anulan o pierden rango, ya que el teorema de "
            "Lagrange requiere regularidad.",
            r"\nabla g = \mathbf{0},\; g = 0"
            if len(constraints) == 1
            else r"\nabla g_1 \times \nabla g_2 = \mathbf{0},\; g_1 = g_2 = 0",
            r"\text{Ninguno}"
            if not degenerate_added
            else r",\quad ".join(format_point_latex(c) for c in degenerate_added),
        ),
    ]

    if not all_cands:
        return VectorWorkedResult(
            canonical_text="Sin candidatos reales",
            latex=r"\text{Sin candidatos reales}",
            label="Multiplicadores de Lagrange",
            steps=tuple(steps),
            warnings=tuple(warnings),
            verification=VERIFIED_OK if not has_infinite else None,
        )

    # Clasificar máximo y mínimo entre los candidatos encontrados
    scored: list[
        tuple[float, tuple[sp.Expr, ...], sp.Expr, tuple[sp.Expr, ...] | None, bool]
    ] = []
    for coords, f_val, lam_vals, is_deg in all_cands:
        fv = eval_real_float(f_val)
        if fv is None:
            raise ValueError(
                "No se pueden ordenar valores simbólicos de f en los candidatos."
            )
        scored.append((fv, coords, f_val, lam_vals, is_deg))

    min_num = min(item[0] for item in scored)
    max_num = max(item[0] for item in scored)
    min_items = [item for item in scored if abs(item[0] - min_num) <= 1e-8]
    max_items = [item for item in scored if abs(item[0] - max_num) <= 1e-8]

    min_val = min_items[0][2]
    max_val = max_items[0][2]
    min_pts_txt = " y ".join(format_point_canonical(it[1]) for it in min_items)
    max_pts_txt = " y ".join(format_point_canonical(it[1]) for it in max_items)
    min_pts_ltx = r",\ ".join(format_point_latex(it[1]) for it in min_items)
    max_pts_ltx = r",\ ".join(format_point_latex(it[1]) for it in max_items)

    steps.append(
        EducationalStep(
            "lag_rank",
            "Evaluación y comparación de candidatos",
            "Evaluamos la función objetivo f en cada candidato real verificado.",
            rf"f = {sp.latex(f)}",
            rf"\max = {sp.latex(max_val)}\text{{ en }}{max_pts_ltx};"
            rf"\quad \min = {sp.latex(min_val)}\text{{ en }}{min_pts_ltx}",
        )
    )

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(
                f"{max_val} en {max_pts_txt}",
                rf"{sp.latex(max_val)}\;\text{{en}}\;{max_pts_ltx}",
            ),
            "Máximo restringido",
        ),
        ResultItem(
            MathPayload(
                f"{min_val} en {min_pts_txt}",
                rf"{sp.latex(min_val)}\;\text{{en}}\;{min_pts_ltx}",
            ),
            "Mínimo restringido",
        ),
    ]
    for _, coords, f_val, lam_vals, is_deg in sorted(scored, key=lambda x: x[0]):
        pt_txt = format_point_canonical(coords)
        pt_ltx = format_point_latex(coords)
        if is_deg or lam_vals is None:
            desc_txt = f"f{pt_txt} = {f_val} (punto degenerado: ∇g = 0)"
            desc_ltx = rf"f{pt_ltx} = {sp.latex(f_val)}\;\text{{(degenerado)}}"
        else:
            lam_txt = ", ".join(
                f"{lam}={lv}" for lam, lv in zip(lambdas, lam_vals, strict=True)
            )
            lam_ltx = r",\; ".join(
                rf"{sp.latex(lam)}={sp.latex(lv)}"
                for lam, lv in zip(lambdas, lam_vals, strict=True)
            )
            desc_txt = f"f{pt_txt} = {f_val} ({lam_txt})"
            desc_ltx = rf"f{pt_ltx} = {sp.latex(f_val)}\;({lam_ltx})"
        related.append(
            ResultItem(MathPayload(desc_txt, desc_ltx), f"Candidato {pt_txt}")
        )

    canonical = (
        f"Máximo: {max_val} en {max_pts_txt}; Mínimo: {min_val} en {min_pts_txt}"
    )
    latex = (
        rf"\max = {sp.latex(max_val)}\;\text{{en}}\;{max_pts_ltx};"
        rf"\quad \min = {sp.latex(min_val)}\;\text{{en}}\;{min_pts_ltx}"
    )
    return VectorWorkedResult(
        canonical_text=canonical,
        latex=latex,
        label="Extremos por multiplicadores de Lagrange",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=tuple(warnings),
    )
