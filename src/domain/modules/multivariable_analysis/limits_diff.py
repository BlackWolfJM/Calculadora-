"""Límites multivariables, parciales, regla de la cadena, plano tangente y gradiente.

Implementa las operaciones DIF-01 a DIF-05 con validación de dominio, refutación por
trayectorias, prueba uniforme polar/esférica y verificación simbólica independiente.
"""

from __future__ import annotations

import math
from typing import Any

import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    check_nonzero_vector,
    exact_zero_check,
    extract_equation,
    extract_point_dict,
    extract_scalar,
    extract_symbol,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
    require_items,
)
from src.domain.responses import MathPayload, ResolutionStatus, ResultItem
from src.domain.steps import EducationalStep, StepCoverage

VERIFIED_OK = "Verificado matemáticamente con éxito."


# === Helpers compartidos para el módulo multivariable_analysis ===


def validate_raw_expr(value: Any, *, name: str = "expresión") -> sp.Expr:
    """Valida una expresión escalar real finita SIN simplificar cancelaciones."""
    if not isinstance(value, sp.Expr) or isinstance(value, sp.Equality):
        raise ValueError(f"Se esperaba una {name} escalar.")
    if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        raise ValueError("La expresión debe ser real y finita.")
    if value.is_real is False:
        raise ValueError("Se requieren expresiones reales.")
    return value


def extract_variables(
    raw: Any,
    *,
    allowed_dims: tuple[int, ...] = (2, 3),
    name: str = "variables",
) -> tuple[sp.Symbol, ...]:
    """Valida una lista de símbolos únicos `[x, y]` o `[x, y, z]`."""
    if not isinstance(raw, tuple):
        raise ValueError(f"Las {name} deben indicarse como lista, ej. [x, y].")
    if len(raw) not in allowed_dims:
        dims = " o ".join(str(d) for d in allowed_dims)
        raise ValueError(
            f"Se requieren {dims} {name} (recibido: {len(raw)})."
        )
    symbols: list[sp.Symbol] = []
    seen: set[str] = set()
    for item in raw:
        sym = extract_symbol(item, name="variable")
        if sym.name in seen:
            raise ValueError(f"La variable '{sym.name}' está repetida.")
        seen.add(sym.name)
        symbols.append(sym)
    return tuple(symbols)


def format_point_canonical(coords: tuple[sp.Expr, ...] | list[sp.Expr]) -> str:
    return "(" + ", ".join(str(sp.simplify(c)) for c in coords) + ")"


def format_point_latex(coords: tuple[sp.Expr, ...] | list[sp.Expr]) -> str:
    body = r",\; ".join(sp.latex(sp.simplify(c)) for c in coords)
    return rf"\left({body}\right)"


def eval_real_float(expr: sp.Expr) -> float | None:
    """Evalúa una constante simbólica real a float finito o devuelve None."""
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(30))
        if math.isfinite(val.real) and abs(val.imag) < 1e-10:
            return float(val.real)
    except Exception:
        return None
    return None


def sign_of_expr(expr: sp.Expr) -> int | None:
    """Devuelve +1, -1, 0 o None si el signo no es determinable."""
    simp = sp.simplify(expr)
    if simp == 0 or simp.is_zero is True:
        return 0
    if simp.is_positive is True:
        return 1
    if simp.is_negative is True:
        return -1
    val = eval_real_float(simp)
    if val is not None:
        if abs(val) < 1e-12:
            return 0
        return 1 if val > 0 else -1
    return None


def _is_finite_real_expr(expr: sp.Expr) -> bool:
    if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        return False
    if expr.is_real is False:
        return False
    if not expr.free_symbols:
        return eval_real_float(expr) is not None
    return True


def _eval_at_point_safe(
    expr: sp.Expr, point: dict[sp.Symbol, sp.Expr]
) -> sp.Expr | None:
    try:
        val = sp.simplify(expr.subs(point))
    except Exception:
        return None
    return val if _is_finite_real_expr(val) else None


def inspect_domain_at_point(
    expr: sp.Expr, point: dict[sp.Symbol, sp.Expr]
) -> tuple[list[str], bool, bool]:
    """Analiza restricciones de dominio de `expr` en `point`.

    Retorna `(restricciones, definido_en_punto, continuo_en_entorno)`.
    """
    restrictions: list[str] = []
    defined = True
    continuous = True

    def _add(msg: str) -> None:
        if msg not in restrictions:
            restrictions.append(msg)

    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow):
            base, exp = node.args
            exp_val = eval_real_float(exp) if isinstance(exp, sp.Expr) else None
            # Denominadores (potencias negativas)
            if (exp.is_negative is True) or (exp_val is not None and exp_val < 0):
                _add(f"{base} ≠ 0")
                b_val = _eval_at_point_safe(base, point)
                if b_val is None or sign_of_expr(b_val) == 0:
                    defined = False
                    continuous = False
            # Raíces de índice par o exponentes no enteros
            if isinstance(exp, sp.Rational) and exp.q % 2 == 0:
                cond = ">" if exp.p < 0 else "≥"
                _add(f"{base} {cond} 0")
                b_val = _eval_at_point_safe(base, point)
                b_sign = sign_of_expr(b_val) if b_val is not None else None
                if b_val is None or b_sign == -1 or (b_sign == 0 and exp.p < 0):
                    defined = False
                    continuous = False
                elif b_sign == 0:
                    # En la frontera del dominio: continuo solo si base >= 0 en entorno
                    if base.is_nonnegative is not True:
                        continuous = False
                elif b_sign is None:
                    continuous = False
        elif isinstance(node, sp.log):
            arg = node.args[0]
            _add(f"{arg} > 0")
            a_val = _eval_at_point_safe(arg, point)
            a_sign = sign_of_expr(a_val) if a_val is not None else None
            if a_val is None or a_sign in (0, -1):
                defined = False
                continuous = False
            elif a_sign is None:
                continuous = False
        elif isinstance(node, sp.tan):
            arg = node.args[0]
            _add(f"cos({arg}) ≠ 0")
            c_val = _eval_at_point_safe(sp.cos(arg), point)
            if c_val is None or sign_of_expr(c_val) == 0:
                defined = False
                continuous = False
        elif isinstance(node, (sp.asin, sp.acos)):
            arg = node.args[0]
            _add(f"|{arg}| ≤ 1")
            a_val = _eval_at_point_safe(arg, point)
            f_val = eval_real_float(a_val) if a_val is not None else None
            if a_val is None or (f_val is not None and abs(f_val) > 1.0 + 1e-12):
                defined = False
                continuous = False
            elif f_val is None or abs(f_val) >= 1.0 - 1e-12:
                continuous = False
        elif isinstance(node, sp.atanh):
            arg = node.args[0]
            _add(f"|{arg}| < 1")
            a_val = _eval_at_point_safe(arg, point)
            f_val = eval_real_float(a_val) if a_val is not None else None
            if a_val is None or (f_val is not None and abs(f_val) >= 1.0 - 1e-12):
                defined = False
                continuous = False
            elif f_val is None:
                continuous = False
        elif isinstance(node, sp.acosh):
            arg = node.args[0]
            _add(f"{arg} ≥ 1")
            a_val = _eval_at_point_safe(arg, point)
            f_val = eval_real_float(a_val) if a_val is not None else None
            if a_val is None or (f_val is not None and f_val < 1.0 - 1e-12):
                defined = False
                continuous = False
            elif f_val is None or f_val <= 1.0 + 1e-12:
                continuous = False

    # Comprobar fracción global por si hay denominadores implícitos
    _, den = sp.fraction(sp.together(expr))
    if den != 1:
        _add(f"{den} ≠ 0")
        d_val = _eval_at_point_safe(den, point)
        if d_val is None or sign_of_expr(d_val) == 0:
            defined = False
            continuous = False
        elif sign_of_expr(d_val) is None:
            continuous = False

    if defined:
        direct = _eval_at_point_safe(expr, point)
        if direct is None:
            defined = False
            continuous = False

    return restrictions, defined, continuous


# === DIF-01: Límites multivariables ===


def _safe_bilateral_limit(
    expr: sp.Expr, var: sp.Symbol, target: sp.Expr
) -> tuple[sp.Expr | None, sp.Expr | None, bool]:
    """Calcula límites laterales (dir '+', '-') y detecta si coinciden."""
    try:
        lim_pos = sp.simplify(sp.limit(expr, var, target, dir="+"))
        lim_neg = sp.simplify(sp.limit(expr, var, target, dir="-"))
    except Exception:
        return None, None, False
    if lim_pos.has(sp.AccumBounds, sp.nan, sp.zoo, sp.I) or lim_neg.has(
        sp.AccumBounds, sp.nan, sp.zoo, sp.I
    ):
        return lim_pos, lim_neg, False
    same = (lim_pos == lim_neg) or (
        lim_pos.is_finite is True
        and lim_neg.is_finite is True
        and exact_zero_check(lim_pos - lim_neg) is True
    )
    return lim_pos, lim_neg, same


def _is_bounded_angle_expr(expr: sp.Expr, angle_syms: set[sp.Symbol]) -> bool:
    """Comprueba de forma conservadora si `expr` es acotada para todo ángulo real."""
    if not (expr.free_symbols & angle_syms):
        return _is_finite_real_expr(expr)
    if isinstance(expr, (sp.sin, sp.cos)):
        return True
    if isinstance(expr, sp.Abs):
        return _is_bounded_angle_expr(expr.args[0], angle_syms)
    if isinstance(expr, (sp.Add, sp.Mul)):
        return all(_is_bounded_angle_expr(a, angle_syms) for a in expr.args)
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if exp.is_Integer and exp.is_nonnegative:
            return _is_bounded_angle_expr(base, angle_syms)
        if exp.is_negative:
            # Denominador acotado lejos de 0: solo casos seguros como c + trig
            return _is_bounded_away_from_zero(base, angle_syms)
        if exp.is_positive and not (exp.free_symbols & angle_syms):
            return _is_bounded_angle_expr(base, angle_syms)
    return False


def _angle_abs_upper_bound(
    expr: sp.Expr, angle_syms: set[sp.Symbol]
) -> sp.Expr | None:
    """Devuelve una cota superior garantizada M >= |expr| para todo ángulo real."""
    if not (expr.free_symbols & angle_syms):
        if _is_finite_real_expr(expr):
            return sp.Abs(expr)
        return None
    if isinstance(expr, (sp.sin, sp.cos)):
        return sp.Integer(1)
    if isinstance(expr, sp.Abs):
        return _angle_abs_upper_bound(expr.args[0], angle_syms)
    if isinstance(expr, sp.Add):
        total = sp.Integer(0)
        for arg in expr.args:
            b = _angle_abs_upper_bound(arg, angle_syms)
            if b is None:
                return None
            total += b
        return total
    if isinstance(expr, sp.Mul):
        prod = sp.Integer(1)
        for arg in expr.args:
            b = _angle_abs_upper_bound(arg, angle_syms)
            if b is None:
                return None
            prod *= b
        return prod
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if exp.is_Integer and exp.is_nonnegative:
            b = _angle_abs_upper_bound(base, angle_syms)
            return b**exp if b is not None else None
        if exp.is_positive and not (exp.free_symbols & angle_syms):
            b = _angle_abs_upper_bound(base, angle_syms)
            return b**exp if b is not None else None
    return None


def _is_bounded_away_from_zero(expr: sp.Expr, angle_syms: set[sp.Symbol]) -> bool:
    """Verifica de forma estrictamente suficiente que |expr| >= c > 0."""
    simp = sp.trigsimp(sp.simplify(expr))
    if not (simp.free_symbols & angle_syms):
        return sign_of_expr(simp) in (1, -1)
    if isinstance(simp, sp.Add):
        const_part = sp.Integer(0)
        trig_bound = sp.Integer(0)
        all_ok = True
        for term in simp.args:
            if not (term.free_symbols & angle_syms):
                const_part += term
            else:
                upper = _angle_abs_upper_bound(term, angle_syms)
                if upper is not None and not (upper.free_symbols & angle_syms):
                    trig_bound += upper
                else:
                    all_ok = False
                    break
        if all_ok and sign_of_expr(sp.Abs(const_part) - trig_bound) == 1:
            return True
    return False


def _prove_uniform_radial_limit(
    expr_shifted: sp.Expr,
    u_vars: tuple[sp.Symbol, ...],
    candidate: sp.Expr,
) -> tuple[bool, str | None, str | None]:
    """Intenta demostrar convergencia uniforme en coordenadas polares o esféricas.

    Retorna `(probado, cota_latex, refutacion_detalle)`.
    """
    r = sp.Symbol("r", positive=True)
    theta = sp.Symbol("theta", real=True)
    phi = sp.Symbol("phi", real=True)

    if len(u_vars) == 2:
        subs_map = {u_vars[0]: r * sp.cos(theta), u_vars[1]: r * sp.sin(theta)}
        angle_syms = {theta}
        coord_desc = r"x - x_0 = r\cos\theta,\; y - y_0 = r\sin\theta"
    else:
        subs_map = {
            u_vars[0]: r * sp.sin(phi) * sp.cos(theta),
            u_vars[1]: r * sp.sin(phi) * sp.sin(theta),
            u_vars[2]: r * sp.cos(phi),
        }
        angle_syms = {theta, phi}
        coord_desc = (
            r"\Delta x = r\sin\phi\cos\theta,\;"
            r"\Delta y = r\sin\phi\sin\theta,\;"
            r"\Delta z = r\cos\phi"
        )

    try:
        radial = sp.trigsimp(sp.cancel(expr_shifted.subs(subs_map)))
    except Exception:
        return False, None, None

    # Caso 1: expresión radial independiente de los ángulos
    if not (radial.free_symbols & angle_syms):
        try:
            lim_r = sp.simplify(sp.limit(radial, r, 0, dir="+"))
            if lim_r.is_finite is True and exact_zero_check(lim_r - candidate) is True:
                return (
                    True,
                    rf"{coord_desc} \implies f = {sp.latex(radial)} \to "
                    rf"{sp.latex(candidate)}\;\text{{(independiente del ángulo)}}",
                    None,
                )
        except Exception:
            pass

    # Comprobar si el límite r -> 0+ depende del ángulo (refutación!)
    try:
        lim_ang = sp.trigsimp(sp.simplify(sp.limit(radial, r, 0, dir="+")))
        if lim_ang.free_symbols & angle_syms:
            v1 = _eval_at_point_safe(
                lim_ang, {theta: sp.Integer(0), phi: sp.pi / 2}
            )
            v2 = _eval_at_point_safe(
                lim_ang, {theta: sp.pi / 4, phi: sp.pi / 4}
            )
            if (
                v1 is not None
                and v2 is not None
                and exact_zero_check(v1 - v2) is False
            ):
                return (
                    False,
                    None,
                    f"En coordenadas radiales el límite cuando r → 0⁺ es "
                    f"{lim_ang}, que depende del ángulo.",
                )
    except Exception:
        pass

    # Caso 2: acotación uniforme |f(r, ángulos) - L| <= sum_k |A_k(r)| * M_k -> 0
    try:
        diff_expr = sp.trigsimp(sp.cancel(radial - candidate))
    except Exception:
        return False, None, None

    if exact_zero_check(diff_expr) is True:
        return (
            True,
            rf"{coord_desc} \implies |f - {sp.latex(candidate)}| = 0",
            None,
        )

    # Expandir numerador cuando el denominador está libre de ángulos o acotado
    num, den = sp.fraction(sp.together(diff_expr))
    terms = sp.Add.make_args(sp.expand(num))
    radial_parts: list[sp.Expr] = []
    all_uniform = True
    for term in terms:
        piece = sp.simplify(term / den)
        r_part, ang_part = piece.as_independent(*angle_syms, as_Add=False)
        if not _is_bounded_angle_expr(ang_part, angle_syms):
            all_uniform = False
            break
        try:
            lim_abs = sp.simplify(sp.limit(sp.Abs(r_part), r, 0, dir="+"))
        except Exception:
            all_uniform = False
            break
        if exact_zero_check(lim_abs) is not True:
            all_uniform = False
            break
        radial_parts.append(sp.Abs(r_part))

    if all_uniform and radial_parts:
        bound_expr = sp.simplify(sum(radial_parts))
        return (
            True,
            rf"{coord_desc} \implies |f - {sp.latex(candidate)}| \le C\cdot"
            rf"\left({sp.latex(bound_expr)}\right) \xrightarrow{{r\to 0^+}} 0",
            None,
        )

    return False, None, None


def op_multivar_limit(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-01: Límite multivariable con dominio, trayectorias y prueba uniforme."""
    raw_f, raw_vars, raw_pt = require_items(
        value, 3, "Usa [f, [x, y], [x0, y0]] o [f, [x, y, z], [x0, y0, z0]]."
    )
    f_raw = validate_raw_expr(raw_f, name="función f")
    variables = extract_variables(raw_vars, allowed_dims=(2, 3), name="variables")
    point = extract_point_dict(raw_pt, variables)
    coords = tuple(point[v] for v in variables)
    pt_str = format_point_canonical(coords)
    pt_ltx = format_point_latex(coords)
    vars_ltx = ", ".join(sp.latex(v) for v in variables)

    restrictions, defined, continuous = inspect_domain_at_point(f_raw, point)
    dom_desc = (
        "; ".join(restrictions) if restrictions else "ℝⁿ completo (sin restricciones)"
    )

    steps: list[EducationalStep] = [
        EducationalStep(
            "lim_domain",
            "Análisis de dominio y continuidad",
            f"Restricciones detectadas: {dom_desc}. "
            + (
                f"La función es continua en un entorno de {pt_str}."
                if (defined and continuous)
                else f"No es posible concluir por sustitución directa en {pt_str}."
            ),
            rf"\lim_{{({vars_ltx})\to {pt_ltx}}} {sp.latex(f_raw)}",
            rf"\text{{Dominio: }} {sp.latex(f_raw)}"
            if not restrictions
            else r"\text{Restricciones verificadas}",
        )
    ]

    # 1. Continuidad directa
    if defined and continuous:
        val = sp.simplify(f_raw.subs(point))
        steps.append(
            EducationalStep(
                "lim_direct",
                "Evaluación por continuidad",
                f"Como f es continua en un entorno de {pt_str}, el límite coincide "
                "con la sustitución directa.",
                rf"\lim_{{({vars_ltx})\to {pt_ltx}}} {sp.latex(f_raw)}",
                sp.latex(val),
            )
        )
        related: list[ResultItem] = [
            ResultItem(MathPayload(dom_desc, r"\text{Continuo}"), "Dominio en el punto")
        ]
        approx = numeric_approx_text(val)
        if approx is not None:
            related.append(
                ResultItem(MathPayload(approx, approx), "Aproximación decimal")
            )
        return VectorWorkedResult(
            canonical_text=str(val),
            latex=sp.latex(val),
            label=f"Límite en {pt_str}",
            steps=tuple(steps),
            related=tuple(related),
            verification=VERIFIED_OK,
        )

    # 2. Traslación al origen y prueba por trayectorias
    u_syms = tuple(
        sp.Symbol(f"_u{i}", real=True) for i in range(len(variables))
    )
    shift_map = {v: p + u for v, p, u in zip(variables, coords, u_syms, strict=True)}
    f_shifted = f_raw.subs(shift_map)

    t = sp.Symbol("_t", real=True)
    m = sp.Symbol("m", real=True)
    k = sp.Symbol("k", real=True)

    path_specs: list[tuple[str, dict[sp.Symbol, sp.Expr]]] = []
    if len(variables) == 2:
        x_v, y_v = variables
        x0, y0 = coords
        path_specs = [
            (f"{y_v} = {y0}", {u_syms[0]: t, u_syms[1]: sp.Integer(0)}),
            (f"{x_v} = {x0}", {u_syms[0]: sp.Integer(0), u_syms[1]: t}),
            (f"{y_v} - ({y0}) = {x_v} - ({x0})", {u_syms[0]: t, u_syms[1]: t}),
            (f"{y_v} - ({y0}) = -({x_v} - ({x0}))", {u_syms[0]: t, u_syms[1]: -t}),
            (f"{y_v} - ({y0}) = ({x_v} - ({x0}))^2", {u_syms[0]: t, u_syms[1]: t**2}),
            (f"{x_v} - ({x0}) = ({y_v} - ({y0}))^2", {u_syms[0]: t**2, u_syms[1]: t}),
            (f"{y_v} - ({y0}) = m*({x_v} - ({x0}))", {u_syms[0]: t, u_syms[1]: m * t}),
            (
                f"{y_v} - ({y0}) = k*({x_v} - ({x0}))^2",
                {u_syms[0]: t, u_syms[1]: k * t**2},
            ),
        ]
    else:
        z0 = sp.Integer(0)
        path_specs = [
            ("eje 1 (t, 0, 0)", {u_syms[0]: t, u_syms[1]: z0, u_syms[2]: z0}),
            ("eje 2 (0, t, 0)", {u_syms[0]: z0, u_syms[1]: t, u_syms[2]: z0}),
            ("eje 3 (0, 0, t)", {u_syms[0]: z0, u_syms[1]: z0, u_syms[2]: t}),
            ("diagonal (t, t, 0)", {u_syms[0]: t, u_syms[1]: t, u_syms[2]: z0}),
            ("diagonal (t, t, t)", {u_syms[0]: t, u_syms[1]: t, u_syms[2]: t}),
            ("diagonal (t, -t, t)", {u_syms[0]: t, u_syms[1]: -t, u_syms[2]: t}),
            ("recta (t, m*t, k*t)", {u_syms[0]: t, u_syms[1]: m * t, u_syms[2]: k * t}),
            ("parábola (t, t^2, t)", {u_syms[0]: t, u_syms[1]: t**2, u_syms[2]: t}),
        ]

    concrete_limits: list[tuple[str, sp.Expr]] = []
    refutation_pair: tuple[tuple[str, str], tuple[str, str]] | None = None
    param_refutation: tuple[str, sp.Expr] | None = None

    for label, sub in path_specs:
        try:
            restricted = f_shifted.subs(sub)
        except Exception:
            continue
        if restricted.has(sp.zoo, sp.nan):
            continue
        is_param = bool(restricted.free_symbols & {m, k})
        lim_p, lim_n, same = _safe_bilateral_limit(restricted, t, sp.Integer(0))
        if lim_p is None or lim_n is None:
            continue

        if is_param:
            if lim_p.free_symbols & {m, k}:
                # Verificar en dos valores concretos para confirmar variación real
                v_a = _eval_at_point_safe(
                    lim_p, {m: sp.Integer(1), k: sp.Integer(1)}
                )
                v_b = _eval_at_point_safe(
                    lim_p, {m: sp.Integer(2), k: sp.Integer(2)}
                )
                if (
                    v_a is not None
                    and v_b is not None
                    and exact_zero_check(v_a - v_b) is False
                ):
                    param_refutation = (label, lim_p)
            continue

        if not same:
            refutation_pair = (
                (f"{label} (t → 0⁺)", str(lim_p)),
                (f"{label} (t → 0⁻)", str(lim_n)),
            )
            break

        if lim_p.is_finite is True or lim_p in (sp.oo, -sp.oo):
            concrete_limits.append((label, lim_p))

    # Comparar límites concretos entre trayectorias
    if refutation_pair is None and len(concrete_limits) >= 2:
        first_lbl, first_val = concrete_limits[0]
        for other_lbl, other_val in concrete_limits[1:]:
            different = False
            if first_val in (sp.oo, -sp.oo) or other_val in (sp.oo, -sp.oo):
                different = first_val != other_val
            else:
                different = exact_zero_check(first_val - other_val) is False
            if different:
                refutation_pair = (
                    (first_lbl, str(first_val)),
                    (other_lbl, str(other_val)),
                )
                break

    if refutation_pair is not None:
        (p1, v1), (p2, v2) = refutation_pair
        steps.append(
            EducationalStep(
                "lim_refute_paths",
                "Refutación por trayectorias distintas",
                f"Por {p1} el límite es {v1}, mientras que por {p2} es {v2}. "
                "Al obtener valores distintos, el límite multivariable no existe.",
                rf"\text{{Trayectoria 1: }} {p1} \to {v1}",
                rf"\text{{Trayectoria 2: }} {p2} \to {v2} \implies \nexists\lim",
            )
        )
        related = (
            ResultItem(MathPayload(v1, sp.latex(v1)), f"Trayectoria 1 ({p1})"),
            ResultItem(MathPayload(v2, sp.latex(v2)), f"Trayectoria 2 ({p2})"),
        )
        return VectorWorkedResult(
            canonical_text="No existe",
            latex=r"\text{No existe}",
            label=f"Límite en {pt_str}",
            steps=tuple(steps),
            related=related,
            verification=VERIFIED_OK,
        )

    if param_refutation is not None:
        p_lbl, p_expr = param_refutation
        steps.append(
            EducationalStep(
                "lim_refute_param",
                "Refutación por familia paramétrica de trayectorias",
                f"A lo largo de {p_lbl}, el límite vale {p_expr}, que depende del "
                "parámetro de la trayectoria; por tanto, el límite no existe.",
                rf"\text{{Familia: }} {p_lbl}",
                rf"\lim = {sp.latex(p_expr)} \implies \nexists\lim",
            )
        )
        return VectorWorkedResult(
            canonical_text="No existe",
            latex=r"\text{No existe}",
            label=f"Límite en {pt_str}",
            steps=tuple(steps),
            related=(
                ResultItem(
                    MathPayload(str(p_expr), sp.latex(p_expr)),
                    f"Límite sobre {p_lbl}",
                ),
            ),
            verification=VERIFIED_OK,
        )

    # Caso todos los caminos divergen a +oo o -oo (verificar radialmente)
    if concrete_limits and all(v == concrete_limits[0][1] for _, v in concrete_limits):
        candidate = concrete_limits[0][1]
    else:
        candidate = None

    if candidate in (sp.oo, -sp.oo):
        # Comprobar si la divergencia es uniforme en polares/esféricas
        proved_div, bound_ltx, _ = _prove_uniform_radial_limit(
            sp.Integer(1) / f_shifted, u_syms, sp.Integer(0)
        )
        if proved_div and bound_ltx:
            steps.append(
                EducationalStep(
                    "lim_div_uniform",
                    "Divergencia uniforme",
                    f"Todas las trayectorias divergen a {candidate} y 1/f → 0 "
                    "uniformemente al acercarse al punto.",
                    bound_ltx,
                    sp.latex(candidate),
                )
            )
            return VectorWorkedResult(
                canonical_text=str(candidate),
                latex=sp.latex(candidate),
                label=f"Límite impropio en {pt_str}",
                steps=tuple(steps),
                warnings=(
                    "La función diverge (límite infinito; no existe límite finito).",
                ),
                verification=VERIFIED_OK,
            )

    if candidate is not None and candidate.is_finite is True:
        proved, bound_ltx, radial_refute = _prove_uniform_radial_limit(
            f_shifted, u_syms, candidate
        )
        if radial_refute is not None:
            steps.append(
                EducationalStep(
                    "lim_refute_radial",
                    "Refutación en coordenadas radiales",
                    radial_refute,
                    rf"\lim_{{({vars_ltx})\to {pt_ltx}}} {sp.latex(f_raw)}",
                    r"\text{No existe}",
                )
            )
            return VectorWorkedResult(
                canonical_text="No existe",
                latex=r"\text{No existe}",
                label=f"Límite en {pt_str}",
                steps=tuple(steps),
                verification=VERIFIED_OK,
            )
        if proved and bound_ltx is not None:
            steps.append(
                EducationalStep(
                    "lim_uniform_proof",
                    "Prueba uniforme en coordenadas polares/esféricas",
                    "Se acota |f - L| por una función radial que tiende a 0 "
                    "independientemente del ángulo, demostrando el límite.",
                    bound_ltx,
                    sp.latex(candidate),
                )
            )
            return VectorWorkedResult(
                canonical_text=str(candidate),
                latex=sp.latex(candidate),
                label=f"Límite en {pt_str}",
                steps=tuple(steps),
                related=(
                    ResultItem(
                        MathPayload(str(candidate), sp.latex(candidate)),
                        "Valor verificado por acotación uniforme",
                    ),
                ),
                verification=VERIFIED_OK,
            )

        # Caminos coinciden pero NO hay prueba uniforme -> PARTIAL honesto
        path_summary = ", ".join(f"{lbl} → {val}" for lbl, val in concrete_limits[:4])
        steps.append(
            EducationalStep(
                "lim_inconclusive",
                "Trayectorias coincidentes sin prueba uniforme",
                f"Las trayectorias probadas ({path_summary}) coinciden en "
                f"{candidate}, pero no se obtuvo una acotación uniforme.",
                rf"\lim_{{({vars_ltx})\to {pt_ltx}}} {sp.latex(f_raw)}",
                rf"\text{{Candidato: }} {sp.latex(candidate)}",
            )
        )
        return VectorWorkedResult(
            canonical_text=f"Inconcluso (candidato: {candidate})",
            latex=rf"\text{{Inconcluso (candidato: }}{sp.latex(candidate)}\text{{)}}",
            label=f"Límite en {pt_str} (sin demostración uniforme)",
            steps=tuple(steps),
            related=tuple(
                ResultItem(MathPayload(str(val), sp.latex(val)), f"Trayectoria {lbl}")
                for lbl, val in concrete_limits[:4]
            ),
            warnings=(
                "La coincidencia en trayectorias no demuestra la "
                "existencia del límite.",
            ),
            coverage=StepCoverage.PARTIAL,
            status=ResolutionStatus.PARTIAL,
        )

    return VectorWorkedResult(
        canonical_text="Inconcluso",
        latex=r"\text{Inconcluso}",
        label=f"Límite en {pt_str}",
        steps=tuple(steps),
        warnings=(
            "La coincidencia en trayectorias no demuestra la existencia del límite.",
            "No fue posible evaluar trayectorias suficientes para concluir.",
        ),
        coverage=StepCoverage.PARTIAL,
        status=ResolutionStatus.PARTIAL,
    )


# === DIF-02: Parciales mixtas, Clairaut y diferenciabilidad ===


def op_mixed_partials_diff(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-02: Parciales de orden 1 y 2, simetría de Clairaut y diferencial total."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [f, [x, y]] o [f, [x, y], [x0, y0]] (también admite 3 variables)."
        )
    f = extract_scalar(value[0])
    variables = extract_variables(value[1], allowed_dims=(2, 3), name="variables")
    point: dict[sp.Symbol, sp.Expr] | None = (
        extract_point_dict(value[2], variables) if len(value) == 3 else None
    )

    first_partials = [sp.simplify(sp.diff(f, v)) for v in variables]
    second_pure = [
        sp.simplify(sp.diff(fp, v))
        for fp, v in zip(first_partials, variables, strict=True)
    ]

    mixed_pairs: list[tuple[sp.Symbol, sp.Symbol, sp.Expr, sp.Expr, bool]] = []
    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            vi, vj = variables[i], variables[j]
            f_ij = sp.simplify(sp.diff(first_partials[i], vj))
            f_ji = sp.simplify(sp.diff(first_partials[j], vi))
            eq_ok = exact_zero_check(f_ij - f_ji) is True
            mixed_pairs.append((vi, vj, f_ij, f_ji, eq_ok))

    all_clairaut = all(ok for *_, ok in mixed_pairs)

    # Diferencial total df = sum f_{v_i} d(v_i)
    df_text = " + ".join(
        f"({fp})*d{v.name}" for fp, v in zip(first_partials, variables, strict=True)
    )
    df_latex = " + ".join(
        rf"\left({sp.latex(fp)}\right)\,d{sp.latex(v)}"
        for fp, v in zip(first_partials, variables, strict=True)
    )

    steps: list[EducationalStep] = [
        EducationalStep(
            "mp_first",
            "Derivadas parciales de primer orden",
            "Derivamos f respecto a cada variable manteniendo las demás constantes.",
            rf"f({', '.join(sp.latex(v) for v in variables)}) = {sp.latex(f)}",
            r",\quad ".join(
                rf"f_{{{sp.latex(v)}}} = {sp.latex(fp)}"
                for v, fp in zip(variables, first_partials, strict=True)
            ),
        ),
        EducationalStep(
            "mp_second",
            "Derivadas parciales segundas y mixtas (Clairaut–Schwarz)",
            "Calculamos las parciales segundas y comparamos las mixtas. El teorema "
            "de Clairaut–Schwarz garantiza f_xy = f_yx en los puntos donde ambas "
            "parciales mixtas son continuas en un entorno.",
            r",\quad ".join(
                rf"f_{{{sp.latex(vi)}{sp.latex(vj)}}},\; "
                rf"f_{{{sp.latex(vj)}{sp.latex(vi)}}}"
                for vi, vj, _, _, _ in mixed_pairs
            ),
            r",\quad ".join(
                rf"f_{{{sp.latex(vi)}{sp.latex(vj)}}} = "
                rf"f_{{{sp.latex(vj)}{sp.latex(vi)}}} = {sp.latex(f_ij)}"
                if ok
                else rf"f_{{{sp.latex(vi)}{sp.latex(vj)}}} = {sp.latex(f_ij)},\; "
                rf"f_{{{sp.latex(vj)}{sp.latex(vi)}}} = {sp.latex(f_ji)}"
                for vi, vj, f_ij, f_ji, ok in mixed_pairs
            ),
        ),
        EducationalStep(
            "mp_diff",
            "Diferencial total df",
            "El diferencial total combina las parciales primeras: "
            "df = ∑ (∂f/∂x_i) dx_i. Recuerda que la mera existencia de las "
            "parciales no garantiza diferenciabilidad sin continuidad en un entorno.",
            r"df = \sum_i \frac{\partial f}{\partial x_i}\,dx_i",
            rf"df = {df_latex}",
        ),
    ]

    related: list[ResultItem] = []
    for v, fp in zip(variables, first_partials, strict=True):
        related.append(
            ResultItem(MathPayload(str(fp), sp.latex(fp)), f"Parcial f_{v.name}")
        )
    for v, sp2 in zip(variables, second_pure, strict=True):
        related.append(
            ResultItem(
                MathPayload(str(sp2), sp.latex(sp2)),
                f"Segunda parcial f_{v.name}{v.name}",
            )
        )
    for vi, vj, f_ij, f_ji, ok in mixed_pairs:
        related.append(
            ResultItem(
                MathPayload(str(f_ij), sp.latex(f_ij)),
                f"Parcial mixta f_{vi.name}{vj.name}",
            )
        )
        related.append(
            ResultItem(
                MathPayload(str(f_ji), sp.latex(f_ji)),
                f"Parcial mixta f_{vj.name}{vi.name}",
            )
        )
        related.append(
            ResultItem(
                MathPayload(
                    "Sí (en dominio de continuidad)" if ok else "No coinciden",
                    r"\text{Sí (si son continuas)}" if ok else r"\text{No}",
                ),
                f"Simetría de Clairaut ({vi.name}, {vj.name})",
            )
        )
    related.append(
        ResultItem(
            MathPayload(f"df = {df_text}", rf"df = {df_latex}"),
            "Diferencial total",
        )
    )

    warnings: list[str] = []
    if point is not None:
        coords = tuple(point[v] for v in variables)
        pt_str = format_point_canonical(coords)
        _, f_def, f_cont = inspect_domain_at_point(f, point)
        partials_c1 = all(
            inspect_domain_at_point(fp, point)[1:] == (True, True)
            for fp in first_partials
        )
        mixed_cont = all(
            inspect_domain_at_point(f_ij, point)[1:] == (True, True)
            and inspect_domain_at_point(f_ji, point)[1:] == (True, True)
            for _, _, f_ij, f_ji, _ in mixed_pairs
        )
        if f_def and f_cont and partials_c1:
            diff_status = f"Diferenciable en {pt_str} (clase C¹ en un entorno)"
            diff_ltx = rf"\text{{Diferenciable en }}{format_point_latex(coords)}"
            if not mixed_cont:
                warnings.append(
                    f"Las parciales mixtas no son continuas en {pt_str}; "
                    "no se satisfacen las hipótesis de Clairaut en ese punto."
                )
        else:
            diff_status = f"No garantizada por C¹ en {pt_str}"
            diff_ltx = r"\text{Diferenciabilidad no garantizada por } C^1"
            warnings.append(
                "La mera existencia de las derivadas parciales no implica "
                "diferenciabilidad; verifica la continuidad de las parciales "
                f"en un entorno de {pt_str}."
            )
        steps.append(
            EducationalStep(
                "mp_point_diff",
                f"Diferenciabilidad en {pt_str}",
                f"Se comprobó la continuidad de f y sus parciales en {pt_str}. "
                f"Resultado: {diff_status}.",
                rf"P = {format_point_latex(coords)}",
                diff_ltx,
            )
        )
        related.append(
            ResultItem(
                MathPayload(diff_status, diff_ltx),
                f"Diferenciabilidad en {pt_str}",
            )
        )

    if len(mixed_pairs) == 1:
        vi, vj, f_ij, _, ok = mixed_pairs[0]
        primary_txt = (
            f"f_{vi.name}{vj.name} = f_{vj.name}{vi.name} = {f_ij}"
            if ok
            else f"f_{vi.name}{vj.name} = {f_ij}"
        )
        primary_ltx = (
            rf"f_{{{sp.latex(vi)}{sp.latex(vj)}}} = "
            rf"f_{{{sp.latex(vj)}{sp.latex(vi)}}} = {sp.latex(f_ij)}"
            if ok
            else rf"f_{{{sp.latex(vi)}{sp.latex(vj)}}} = {sp.latex(f_ij)}"
        )
    else:
        primary_txt = "; ".join(
            f"f_{vi.name}{vj.name} = {f_ij}" for vi, vj, f_ij, _, _ in mixed_pairs
        )
        primary_ltx = r",\quad ".join(
            rf"f_{{{sp.latex(vi)}{sp.latex(vj)}}} = {sp.latex(f_ij)}"
            for vi, vj, f_ij, _, _ in mixed_pairs
        )

    return VectorWorkedResult(
        canonical_text=primary_txt,
        latex=primary_ltx,
        label="Parciales mixtas y diferencial",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if all_clairaut else None,
        warnings=tuple(warnings),
    )


# === DIF-03a: Regla de la cadena multivariable ===


def op_chain_rule(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-03: Regla de la cadena (1 parámetro df/dt o varios con Jacobiano)."""
    raw_f, raw_subs, raw_params = require_items(
        value,
        3,
        "Usa [f, [[x, x(t)], [y, y(t)]], t] o [f, [[x, x(u,v)], [y, y(u,v)]], [u, v]].",
    )
    f = extract_scalar(raw_f)
    if not isinstance(raw_subs, tuple) or len(raw_subs) not in (2, 3):
        raise ValueError(
            "Las sustituciones deben listar 2 o 3 pares [[x, x(...)], [y, y(...)]]."
        )

    inter_vars: list[sp.Symbol] = []
    inter_exprs: list[sp.Expr] = []
    seen_inter: set[str] = set()
    for pair in raw_subs:
        v_raw, expr_raw = require_items(
            pair, 2, "Cada sustitución debe tener la forma [variable, expresión]."
        )
        sym = extract_symbol(v_raw, name="variable intermedia")
        if sym.name in seen_inter:
            raise ValueError(f"Variable intermedia repetida: '{sym.name}'.")
        seen_inter.add(sym.name)
        inter_vars.append(sym)
        inter_exprs.append(extract_scalar(expr_raw))

    if isinstance(raw_params, tuple):
        params = extract_variables(
            raw_params, allowed_dims=(1, 2, 3), name="parámetros independientes"
        )
        multi_param = len(params) > 1
    else:
        params = (extract_symbol(raw_params, name="parámetro independiente"),)
        multi_param = False

    sub_map = dict(zip(inter_vars, inter_exprs, strict=True))
    f_partials = [sp.simplify(sp.diff(f, v)) for v in inter_vars]
    f_partials_sub = [sp.simplify(fp.subs(sub_map)) for fp in f_partials]

    # Sustitución directa para verificación independiente
    f_composed = sp.simplify(f.subs(sub_map))

    chain_results: list[sp.Expr] = []
    direct_results: list[sp.Expr] = []
    all_verified = True
    jac_rows: list[list[sp.Expr]] = []

    for g_expr in inter_exprs:
        jac_rows.append([sp.simplify(sp.diff(g_expr, p)) for p in params])

    for p_idx, p in enumerate(params):
        chain_expr = sp.simplify(
            sum(
                f_partials_sub[i] * jac_rows[i][p_idx]
                for i in range(len(inter_vars))
            )
        )
        direct_expr = sp.simplify(sp.diff(f_composed, p))
        if exact_zero_check(sp.trigsimp(chain_expr - direct_expr)) is not True:
            all_verified = False
        chain_results.append(chain_expr)
        direct_results.append(direct_expr)

    d_op = r"\partial" if multi_param else "d"
    steps: list[EducationalStep] = [
        EducationalStep(
            "chain_partials",
            "Derivadas parciales de f respecto a las variables intermedias",
            "Calculamos ∂f/∂x_i y sustituimos las funciones intermedias.",
            rf"f = {sp.latex(f)}",
            r",\quad ".join(
                rf"\frac{{\partial f}}{{\partial {sp.latex(v)}}} = "
                rf"{sp.latex(fp)} = {sp.latex(fps)}"
                for v, fp, fps in zip(
                    inter_vars, f_partials, f_partials_sub, strict=True
                )
            ),
        ),
        EducationalStep(
            "chain_jac",
            "Derivadas de las funciones intermedias (Jacobiano)",
            "Derivamos cada variable intermedia respecto a los parámetros.",
            r",\quad ".join(
                rf"{sp.latex(v)} = {sp.latex(g)}"
                for v, g in zip(inter_vars, inter_exprs, strict=True)
            ),
            sp.latex(sp.Matrix(jac_rows), mat_delim="[", mat_str="matrix"),
        ),
        EducationalStep(
            "chain_combine",
            "Aplicación de la regla de la cadena",
            "Sumamos los productos (∂f/∂x_i)(∂x_i/∂p_j) para cada parámetro.",
            r",\quad ".join(
                rf"\frac{{{d_op} f}}{{{d_op} {sp.latex(p)}}} = "
                + " + ".join(
                    rf"\frac{{\partial f}}{{\partial {sp.latex(v)}}}"
                    rf"\frac{{{d_op} {sp.latex(v)}}}{{{d_op} {sp.latex(p)}}}"
                    for v in inter_vars
                )
                for p in params
            ),
            r",\quad ".join(
                rf"\frac{{{d_op} f}}{{{d_op} {sp.latex(p)}}} = {sp.latex(res)}"
                for p, res in zip(params, chain_results, strict=True)
            ),
        ),
        EducationalStep(
            "chain_verify",
            "Verificación independiente por sustitución directa",
            "Sustituimos las variables en f antes de derivar y comprobamos "
            "que el resultado coincide exactamente.",
            rf"f_{{\text{{comp}}}} = {sp.latex(f_composed)}",
            r",\quad ".join(
                rf"{sp.latex(d_res)}" for d_res in direct_results
            ),
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(str(f_composed), sp.latex(f_composed)),
            "Función compuesta f(x(...), y(...))",
        )
    ]

    if not multi_param:
        p = params[0]
        res = chain_results[0]
        return VectorWorkedResult(
            canonical_text=str(res),
            latex=sp.latex(res),
            label=f"Derivada total df/d{p.name}",
            steps=tuple(steps),
            related=tuple(related),
            verification=VERIFIED_OK if all_verified else None,
        )

    res_vec = sp.Matrix(chain_results)
    for p, res in zip(params, chain_results, strict=True):
        related.append(
            ResultItem(
                MathPayload(str(res), sp.latex(res)),
                f"Derivada parcial ∂f/∂{p.name}",
            )
        )
    jac_mat = sp.Matrix(jac_rows)
    related.append(
        ResultItem(
            MathPayload(
                str(jac_mat.tolist()),
                sp.latex(jac_mat, mat_delim="[", mat_str="matrix"),
            ),
            "Matriz jacobiana",
        )
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res_vec),
        latex=format_vector_latex(res_vec),
        label="Gradiente compuesto ("
        + ", ".join(f"∂f/∂{p.name}" for p in params)
        + ")",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if all_verified else None,
    )


# === DIF-03b: Derivación implícita ===


def op_implicit_diff(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-03: Derivación implícita mediante ∂z/∂x = -F_x/F_z donde F_z ≠ 0."""
    raw_eq, raw_indep, raw_dep = require_items(
        value,
        3,
        "Usa [F(x, y, z) = 0, [x, y], z] o [F(x, y) = 0, [x], y].",
    )
    eq = extract_equation(raw_eq, allow_expr_as_zero=True, name="ecuación implícita")
    F = sp.simplify(eq.lhs - eq.rhs)

    if isinstance(raw_indep, tuple):
        indep_vars = extract_variables(
            raw_indep, allowed_dims=(1, 2, 3), name="variables independientes"
        )
    else:
        indep_vars = (extract_symbol(raw_indep, name="variable independiente"),)

    dep_var = extract_symbol(raw_dep, name="variable dependiente")
    if dep_var in indep_vars:
        raise ValueError(
            f"La variable dependiente '{dep_var.name}' no puede ser independiente."
        )

    F_dep = sp.simplify(sp.diff(F, dep_var))
    zero_state = exact_zero_check(F_dep)
    if zero_state is True:
        raise ValueError(
            f"No se puede derivar implícitamente respecto a '{dep_var.name}': "
            f"∂F/∂{dep_var.name} = 0 idénticamente."
        )

    warnings: list[str] = []
    if zero_state is None or F_dep.free_symbols:
        warnings.append(
            f"Resultado condicional: válido únicamente donde "
            f"∂F/∂{dep_var.name} = {F_dep} ≠ 0."
        )

    partials: list[tuple[sp.Symbol, sp.Expr, sp.Expr]] = []
    verified = True
    for v in indep_vars:
        F_v = sp.simplify(sp.diff(F, v))
        deriv = sp.simplify(-F_v / F_dep)
        if exact_zero_check(F_v + F_dep * deriv) is not True:
            verified = False
        partials.append((v, F_v, deriv))

    steps = (
        EducationalStep(
            "imp_norm",
            "Forma implícita F = 0",
            "Reescribimos la ecuación como F = 0 y calculamos ∂F/∂"
            f"{dep_var.name}.",
            sp.latex(eq),
            rf"F = {sp.latex(F)} = 0,\quad "
            rf"F_{{{sp.latex(dep_var)}}} = {sp.latex(F_dep)}",
        ),
        EducationalStep(
            "imp_formula",
            "Teorema de la función implícita",
            f"Donde F_{dep_var.name} ≠ 0, cada derivada implícita es "
            f"-F_v / F_{dep_var.name}.",
            r",\quad ".join(
                rf"\frac{{\partial {sp.latex(dep_var)}}}{{\partial {sp.latex(v)}}} = "
                rf"-\frac{{F_{{{sp.latex(v)}}}}}{{F_{{{sp.latex(dep_var)}}}}}"
                for v, _, _ in partials
            ),
            r",\quad ".join(
                rf"\frac{{\partial {sp.latex(dep_var)}}}{{\partial {sp.latex(v)}}} = "
                rf"{sp.latex(d)}"
                for v, _, d in partials
            ),
        ),
    )

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(str(F_dep), sp.latex(F_dep)),
            f"Condición de regularidad F_{dep_var.name} ≠ 0",
        )
    ]
    for v, _, d in partials:
        related.append(
            ResultItem(
                MathPayload(str(d), sp.latex(d)),
                f"Derivada implícita {dep_var.name}_{v.name}",
            )
        )

    if len(partials) == 1:
        v, _, d = partials[0]
        return VectorWorkedResult(
            canonical_text=str(d),
            latex=sp.latex(d),
            label=f"Derivada implícita d{dep_var.name}/d{v.name}",
            steps=steps,
            related=tuple(related),
            verification=VERIFIED_OK if verified else None,
            warnings=tuple(warnings),
        )

    canonical = ", ".join(f"{dep_var.name}_{v.name} = {d}" for v, _, d in partials)
    latex = r",\quad ".join(
        rf"\frac{{\partial {sp.latex(dep_var)}}}{{\partial {sp.latex(v)}}} = "
        rf"{sp.latex(d)}"
        for v, _, d in partials
    )
    return VectorWorkedResult(
        canonical_text=canonical,
        latex=latex,
        label=f"Derivadas parciales implícitas de {dep_var.name}",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
    )


# === DIF-04: Plano tangente y linealización ===


def _normalize_plane_equation(
    expr_zero: sp.Expr, variables: tuple[sp.Symbol, ...]
) -> tuple[str, str]:
    """Formatea `a*x + b*y + c*z + d = 0` como `a*x + b*y + c*z = -d` reducido."""
    expanded = sp.expand(expr_zero)
    const = sp.simplify(expanded.subs({v: sp.Integer(0) for v in variables}))
    linear = sp.simplify(expanded - const)
    coeffs = [sp.simplify(linear.coeff(v)) for v in variables]

    # Normalizar signo del primer coeficiente no nulo y dividir por gcd racional
    nonzero = [c for c in coeffs if exact_zero_check(c) is False]
    factor = sp.Integer(1)
    if nonzero:
        first = nonzero[0]
        if all(c.is_Rational for c in coeffs + [const]):
            gcd_val = sp.gcd_list(coeffs + [const])
            if gcd_val != 0:
                factor = gcd_val
        if sign_of_expr(first / factor) == -1:
            factor = -factor

    lhs = sp.expand(sp.simplify(linear / factor))
    rhs = sp.simplify(-const / factor)
    return f"{lhs} = {rhs}", rf"{sp.latex(lhs)} = {sp.latex(rhs)}"


def op_tangent_plane(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-04: Plano tangente explícito z = f(x, y) o implícito F(x, y, z) = 0."""
    raw_surf, raw_vars, raw_pt = require_items(
        value,
        3,
        "Usa [f(x, y), [x, y], [a, b]] o [F(x, y, z) = 0, [x, y, z], [a, b, c]].",
    )
    variables = extract_variables(raw_vars, allowed_dims=(2, 3), name="variables")
    point = extract_point_dict(raw_pt, variables)
    coords = tuple(point[v] for v in variables)
    pt_str = format_point_canonical(coords)
    pt_ltx = format_point_latex(coords)

    if len(variables) == 2:
        if isinstance(raw_surf, sp.Equality):
            raise ValueError(
                "Para una superficie implícita F(x, y, z) = 0 indica las 3 "
                "variables [x, y, z] y un punto [a, b, c]."
            )
        f = extract_scalar(raw_surf)
        x_v, y_v = variables
        a, b = coords
        z_name = "w" if "z" in {x_v.name, y_v.name} else "z"

        z0 = _eval_at_point_safe(f, point)
        fx = sp.simplify(sp.diff(f, x_v))
        fy = sp.simplify(sp.diff(f, y_v))
        fx0 = _eval_at_point_safe(fx, point)
        fy0 = _eval_at_point_safe(fy, point)
        if z0 is None or fx0 is None or fy0 is None:
            raise ValueError(
                f"f o sus derivadas parciales no están definidas en {pt_str}."
            )

        lin_expr = sp.expand(z0 + fx0 * (x_v - a) + fy0 * (y_v - b))
        pt_slope_str = (
            f"{z_name} = {z0} + ({fx0})*({x_v} - ({a})) + ({fy0})*({y_v} - ({b}))"
            if (sign_of_expr(a) == -1 or sign_of_expr(b) == -1)
            else f"{z_name} = {z0} + {fx0}*({x_v} - {a}) + {fy0}*({y_v} - {b})"
        )
        pt_slope_ltx = (
            rf"{z_name} = {sp.latex(z0)} + \left({sp.latex(fx0)}\right)"
            rf"\left({sp.latex(x_v - a)}\right) + \left({sp.latex(fy0)}\right)"
            rf"\left({sp.latex(y_v - b)}\right)"
        )
        dz_str = f"d{z_name} = ({fx0})*d{x_v} + ({fy0})*d{y_v}"
        dz_ltx = (
            rf"d{z_name} = \left({sp.latex(fx0)}\right)\,d{sp.latex(x_v)} + "
            rf"\left({sp.latex(fy0)}\right)\,d{sp.latex(y_v)}"
        )
        normal = sp.Matrix([fx0, fy0, sp.Integer(-1)])

        verified = (
            exact_zero_check(lin_expr.subs(point) - z0) is True
            and exact_zero_check(sp.diff(lin_expr, x_v) - fx0) is True
            and exact_zero_check(sp.diff(lin_expr, y_v) - fy0) is True
        )

        steps = (
            EducationalStep(
                "tp_eval",
                "Evaluación de f y parciales en el punto",
                f"Evaluamos f, f_{x_v} y f_{y_v} en {pt_str}.",
                rf"P = {pt_ltx}",
                rf"f(P) = {sp.latex(z0)},\; f_{{{sp.latex(x_v)}}}(P) = "
                rf"{sp.latex(fx0)},\; f_{{{sp.latex(y_v)}}}(P) = {sp.latex(fy0)}",
            ),
            EducationalStep(
                "tp_formula",
                "Ecuación del plano tangente y linealización",
                "Aplicamos z = f(a,b) + f_x(a,b)(x-a) + f_y(a,b)(y-b) y simplificamos.",
                pt_slope_ltx,
                rf"{z_name} = {sp.latex(lin_expr)}",
            ),
        )
        related = (
            ResultItem(
                MathPayload(pt_slope_str, pt_slope_ltx),
                "Forma punto-pendiente",
            ),
            ResultItem(
                MathPayload(
                    str(lin_expr),
                    rf"L({sp.latex(x_v)}, {sp.latex(y_v)}) = {sp.latex(lin_expr)}",
                ),
                "Linealización L(x, y)",
            ),
            ResultItem(MathPayload(dz_str, dz_ltx), f"Diferencial d{z_name}"),
            ResultItem(
                MathPayload(
                    format_vector_canonical(normal), format_vector_latex(normal)
                ),
                "Vector normal del plano",
            ),
        )
        return VectorWorkedResult(
            canonical_text=f"{z_name} = {lin_expr}",
            latex=rf"{z_name} = {sp.latex(lin_expr)}",
            label=f"Plano tangente en {pt_str}",
            steps=steps,
            related=related,
            verification=VERIFIED_OK if verified else None,
        )

    # Caso implícito 3D: F(x, y, z) = 0
    eq = extract_equation(raw_surf, allow_expr_as_zero=True, name="superficie F = 0")
    F = sp.simplify(eq.lhs - eq.rhs)
    f_at_p = _eval_at_point_safe(F, point)
    if f_at_p is None:
        raise ValueError(f"La función implícita no está definida en {pt_str}.")

    warnings: list[str] = []
    on_surface = exact_zero_check(f_at_p)
    if on_surface is False:
        raise ValueError(
            f"El punto {pt_str} no pertenece a la superficie (F(P) = {f_at_p} ≠ 0)."
        )
    if on_surface is None:
        warnings.append(
            f"Resultado condicional: válido suponiendo F(P) = {f_at_p} = 0."
        )

    grad_sym = [sp.simplify(sp.diff(F, v)) for v in variables]
    grad_vals = [_eval_at_point_safe(g, point) for g in grad_sym]
    if any(g is None for g in grad_vals):
        raise ValueError(f"El gradiente ∇F no está definido en {pt_str}.")
    grad_p = sp.Matrix(grad_vals)
    warnings.extend(check_nonzero_vector(grad_p, "gradiente ∇F(P)"))

    plane_zero = sp.expand(
        sum(grad_p[i] * (variables[i] - coords[i]) for i in range(3))
    )
    plane_txt, plane_ltx = _normalize_plane_equation(plane_zero, variables)
    verified = exact_zero_check(plane_zero.subs(point)) is True

    dot_ltx = " + ".join(
        rf"\left({sp.latex(grad_p[i])}\right)"
        rf"\left({sp.latex(variables[i] - coords[i])}\right)"
        for i in range(3)
    )
    steps = (
        EducationalStep(
            "tp_imp_grad",
            "Gradiente normal a la superficie implícita",
            f"Confirmamos F(P) = 0 y calculamos ∇F(P) en {pt_str} sin dividir por F_z "
            "(admite planos tangentes verticales).",
            rf"F = {sp.latex(F)} = 0",
            rf"\nabla F{pt_ltx} = {format_vector_latex(grad_p)}",
        ),
        EducationalStep(
            "tp_imp_eq",
            "Ecuación del plano tangente ∇F(P) · (X - P) = 0",
            "Desarrollamos el producto escalar del gradiente por el desplazamiento.",
            rf"{dot_ltx} = 0",
            plane_ltx,
        ),
    )
    related = (
        ResultItem(
            MathPayload(format_vector_canonical(grad_p), format_vector_latex(grad_p)),
            "Vector normal ∇F(P)",
        ),
    )
    return VectorWorkedResult(
        canonical_text=plane_txt,
        latex=plane_ltx,
        label=f"Plano tangente implícito en {pt_str}",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
    )


# === DIF-05: Análisis completo del gradiente ===


def op_gradient_analysis(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """DIF-05: Gradiente, tasa máxima ||∇f(P)||, dirección unitaria y D_u f = 0."""
    raw_f, raw_vars, raw_pt = require_items(
        value,
        3,
        "Usa [f, [x, y], [a, b]] o [f, [x, y, z], [a, b, c]].",
    )
    f = extract_scalar(raw_f)
    variables = extract_variables(raw_vars, allowed_dims=(2, 3), name="variables")
    point = extract_point_dict(raw_pt, variables)
    coords = tuple(point[v] for v in variables)
    pt_str = format_point_canonical(coords)
    pt_ltx = format_point_latex(coords)

    grad_sym = sp.Matrix([sp.simplify(sp.diff(f, v)) for v in variables])
    grad_vals = [_eval_at_point_safe(g, point) for g in grad_sym]
    if any(g is None for g in grad_vals):
        raise ValueError(f"El gradiente ∇f no está definido en {pt_str}.")
    grad_p = sp.Matrix(grad_vals)

    sq_norm = sp.simplify(grad_p.dot(grad_p))
    norm = sp.simplify(sp.sqrt(sq_norm))
    zero_state = exact_zero_check(sq_norm)

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(
                format_vector_canonical(grad_sym), format_vector_latex(grad_sym)
            ),
            "Gradiente simbólico ∇f",
        ),
        ResultItem(
            MathPayload(str(norm), sp.latex(norm)),
            "Tasa máxima de crecimiento ||∇f(P)||",
        ),
    ]

    if zero_state is True:
        steps = (
            EducationalStep(
                "grad_sym",
                "Cálculo del gradiente simbólico y evaluación",
                f"Calculamos ∇f y lo evaluamos en {pt_str}.",
                rf"\nabla f = {format_vector_latex(grad_sym)}",
                rf"\nabla f{pt_ltx} = {format_vector_latex(grad_p)}",
            ),
            EducationalStep(
                "grad_zero",
                "Punto estacionario (∇f(P) = 0)",
                "Como el gradiente es nulo, la derivada direccional es 0 en "
                "cualquier dirección y no existe una dirección única de ascenso.",
                rf"\|\nabla f{pt_ltx}\| = 0",
                r"D_{\mathbf{u}} f(P) = 0\;\forall\,\|\mathbf{u}\|=1",
            ),
        )
        related.extend(
            [
                ResultItem(
                    MathPayload("No definida (∇f(P) = 0)", r"\text{No definida}"),
                    "Dirección unitaria de máximo ascenso",
                ),
                ResultItem(
                    MathPayload("0", "0"),
                    "Tasa mínima de crecimiento -||∇f(P)||",
                ),
                ResultItem(
                    MathPayload(
                        "Todas las direcciones unitarias",
                        r"\forall\,\|\mathbf{u}\|=1",
                    ),
                    "Direcciones de cambio nulo (D_u f = 0)",
                ),
            ]
        )
        return VectorWorkedResult(
            canonical_text=format_vector_canonical(grad_p),
            latex=format_vector_latex(grad_p),
            label=f"Gradiente ∇f{pt_str}",
            steps=steps,
            related=tuple(related),
            warnings=(
                "∇f(P) = 0: punto estacionario sin dirección única de máximo ascenso.",
            ),
            verification=VERIFIED_OK,
        )

    warnings: list[str] = []
    if zero_state is None:
        warnings.append(
            f"Resultado condicional: las direcciones unitarias requieren "
            f"||∇f(P)|| = {norm} ≠ 0."
        )

    u_max = (grad_p / norm).applyfunc(sp.simplify)
    u_min = (-u_max).applyfunc(sp.simplify)
    min_rate = sp.simplify(-norm)

    # Direcciones ortogonales (D_u f = 0)
    if len(variables) == 2:
        ortho_vec = sp.Matrix([-grad_p[1], grad_p[0]])
        u_zero = (ortho_vec / norm).applyfunc(sp.simplify)
        zero_txt = f"±{format_vector_canonical(u_zero)}"
        zero_ltx = rf"\pm {format_vector_latex(u_zero)}"
    else:
        u_s, v_s, w_s = sp.symbols("u v w", real=True)
        ortho_eq = sp.expand(grad_p[0] * u_s + grad_p[1] * v_s + grad_p[2] * w_s)
        zero_txt = f"{ortho_eq} = 0"
        zero_ltx = rf"{sp.latex(ortho_eq)} = 0"

    verified = (
        exact_zero_check(grad_p.dot(u_max) - norm) is True
        and exact_zero_check(u_max.dot(u_max) - 1) is True
    )

    steps = (
        EducationalStep(
            "grad_eval",
            "Gradiente simbólico y evaluación en P",
            f"Derivamos f respecto a cada variable y evaluamos en {pt_str}.",
            rf"\nabla f = {format_vector_latex(grad_sym)}",
            rf"\nabla f{pt_ltx} = {format_vector_latex(grad_p)}",
        ),
        EducationalStep(
            "grad_ascent",
            "Máximo ascenso, mínimo descenso y cambio nulo",
            "La derivada direccional alcanza su máximo ||∇f(P)|| en la dirección "
            "unitaria ∇f(P)/||∇f(P)||, su mínimo -||∇f(P)|| en la opuesta y vale "
            "0 en las direcciones ortogonales a ∇f(P).",
            r"\hat{\mathbf{u}}_{\max} = \frac{\nabla f(P)}{\|\nabla f(P)\|}",
            rf"\|\nabla f(P)\| = {sp.latex(norm)},\quad "
            rf"\hat{{\mathbf{{u}}}}_{{\max}} = {format_vector_latex(u_max)}",
        ),
    )

    related.extend(
        [
            ResultItem(
                MathPayload(
                    format_vector_canonical(u_max), format_vector_latex(u_max)
                ),
                "Dirección unitaria de máximo ascenso",
            ),
            ResultItem(
                MathPayload(str(min_rate), sp.latex(min_rate)),
                "Tasa mínima de crecimiento -||∇f(P)||",
            ),
            ResultItem(
                MathPayload(
                    format_vector_canonical(u_min), format_vector_latex(u_min)
                ),
                "Dirección unitaria de máximo descenso",
            ),
            ResultItem(
                MathPayload(zero_txt, zero_ltx),
                "Direcciones de cambio nulo (D_u f = 0)",
            ),
        ]
    )

    return VectorWorkedResult(
        canonical_text=format_vector_canonical(grad_p),
        latex=format_vector_latex(grad_p),
        label=f"Gradiente ∇f{pt_str}",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
    )
