"""Superficies paramétricas, normales, área escalar y flujo (SUP-01 a SUP-04, SUP-07).

Todo cálculo ocurre en Python puro con SymPy y NumPy; nunca usa `eval`,
`exec` ni `sympify` sobre cadenas de usuario.
"""

from __future__ import annotations

import math
from typing import Any

import sympy as sp

from src.domain.math_types.plot_builders import build_surface_plot
from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    check_nonzero_vector,
    exact_zero_check,
    extract_bound_spec,
    extract_int,
    extract_scalar,
    extract_symbol,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
)
from src.domain.responses import MathPayload, ResolutionStatus, ResultItem
from src.domain.steps import EducationalStep, StepCoverage

VERIFIED_OK = "Verificado matemáticamente con éxito."
X, Y, Z = sp.symbols("x y z", real=True)


def extract_orientation(raw: Any) -> int:
    """Valida el signo de orientación (1 natural/exterior o -1 invertida)."""
    val = extract_int(raw, min_val=-1, max_val=1, name="orientación")
    if val not in (-1, 1):
        raise ValueError(
            "La orientación debe ser 1 (natural/exterior) o -1 (invertida/interior)."
        )
    return val


def to_finite_float(expr: sp.Expr) -> float | None:
    """Convierte una constante real simbólica a float finito, o None."""
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(20))
    except Exception:
        return None
    if abs(val.imag) > 1e-10 or not math.isfinite(val.real):
        return None
    return float(val.real)


def clean_expr(expr: sp.Expr) -> sp.Expr:
    """Simplifica una expresión preservando identidades trigonométricas."""
    return sp.simplify(sp.trigsimp(expr))


def clean_vec(vec: sp.Matrix) -> sp.Matrix:
    """Simplifica cada componente de un vector simbólico."""
    return vec.applyfunc(clean_expr)


def norm_sq_and_norm(vec: sp.Matrix) -> tuple[sp.Expr, sp.Expr]:
    """Calcula ||v||² y ||v|| con simplificación trigonométrica."""
    sq = clean_expr(vec.dot(vec))
    norm = clean_expr(sp.sqrt(sq))
    return sq, norm


def _is_bound_spec(item: Any) -> bool:
    return (
        isinstance(item, tuple)
        and len(item) == 3
        and isinstance(item[0], sp.Symbol)
    )


def _is_symbol_pair(item: Any) -> bool:
    return (
        isinstance(item, tuple)
        and len(item) == 2
        and all(isinstance(x, sp.Symbol) for x in item)
    )


def _is_scalar_pair(item: Any) -> bool:
    return (
        isinstance(item, tuple)
        and len(item) == 2
        and all(isinstance(x, sp.Expr) for x in item)
    )


def _simplify_abs_on_ordered_interval(
    expr: sp.Expr,
    var: sp.Symbol,
    lo: sp.Expr,
    hi: sp.Expr,
) -> sp.Expr:
    """Elimina Abs(...) cuando el argumento no cambia de signo en (lo, hi)."""
    if not expr.has(sp.Abs):
        return expr

    lo_f = to_finite_float(lo)
    hi_f = to_finite_float(hi)

    # Si el intervalo está en [0, hi] con hi > 0, sustituir var positivo ayuda
    # a simplificar Abs(var) y sqrt(var**2).
    if lo_f is not None and lo_f >= 0.0 and (hi_f is None or hi_f > lo_f):
        pos_var = sp.Symbol(var.name, positive=True)
        expr = sp.simplify(expr.subs(var, pos_var)).subs(pos_var, var)

    if not expr.has(sp.Abs) or lo_f is None or hi_f is None or lo_f >= hi_f:
        return expr

    replacements: dict[sp.Expr, sp.Expr] = {}
    for abs_node in expr.atoms(sp.Abs):
        arg = abs_node.args[0]
        if arg.free_symbols - {var}:
            continue
        try:
            roots = sp.solveset(arg, var, sp.Interval.open(lo, hi))
        except Exception:
            continue
        if roots is not sp.EmptySet:
            continue
        signs: list[int] = []
        for k in range(1, 10):
            pt = lo_f + (hi_f - lo_f) * (k / 10.0)
            val = to_finite_float(arg.subs(var, pt))
            if val is None or abs(val) < 1e-12:
                signs = []
                break
            signs.append(1 if val > 0.0 else -1)
        if signs and all(s == 1 for s in signs):
            replacements[abs_node] = arg
        elif signs and all(s == -1 for s in signs):
            replacements[abs_node] = -arg

    if replacements:
        return clean_expr(expr.xreplace(replacements))
    return expr


def safe_integrate_1d(
    expr: sp.Expr,
    var: sp.Symbol,
    lo: sp.Expr,
    hi: sp.Expr,
) -> tuple[sp.Expr, bool]:
    """Evalúa ∫_{lo}^{hi} expr d(var) manejando Abs y retornando (valor, evaluada)."""
    if exact_zero_check(hi - lo) is True:
        return sp.Integer(0), True

    lo_f = to_finite_float(lo)
    hi_f = to_finite_float(hi)
    sign = sp.Integer(1)
    a, b = lo, hi
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        sign = sp.Integer(-1)
        a, b = hi, lo
        lo_f, hi_f = hi_f, lo_f

    work = _simplify_abs_on_ordered_interval(expr, var, a, b)

    # Si quedan Abs con raíces interiores finitas conocidas, partir el intervalo.
    if work.has(sp.Abs) and lo_f is not None and hi_f is not None:
        split_pts: list[tuple[float, sp.Expr]] = []
        for abs_node in work.atoms(sp.Abs):
            arg = abs_node.args[0]
            if arg.free_symbols - {var}:
                continue
            try:
                roots = sp.solveset(arg, var, sp.Interval.open(a, b))
            except Exception:
                continue
            if isinstance(roots, sp.FiniteSet) and len(roots) <= 4:
                for root in roots:
                    rf = to_finite_float(root)
                    if rf is not None and lo_f < rf < hi_f:
                        split_pts.append((rf, sp.simplify(root)))
        if split_pts:
            split_pts.sort(key=lambda item: item[0])
            dedup: list[sp.Expr] = [a]
            last_f = lo_f
            for rf, r_expr in split_pts:
                if rf - last_f > 1e-10:
                    dedup.append(r_expr)
                    last_f = rf
            dedup.append(b)
            total: sp.Expr = sp.Integer(0)
            for idx in range(len(dedup) - 1):
                part_val, ok = safe_integrate_1d(work, var, dedup[idx], dedup[idx + 1])
                if not ok:
                    return sp.Integral(expr, (var, lo, hi)), False
                total += part_val
            return clean_expr(sign * total), True

    raw = sp.integrate(work, (var, a, b))
    if raw.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError(
            "La integral diverge o presenta una singularidad no integrable."
        )
    if raw.has(sp.Integral):
        return sp.Integral(expr, (var, lo, hi)), False
    simplified = clean_expr(sign * raw)
    if simplified.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError(
            "La integral diverge o presenta una singularidad no integrable."
        )
    if simplified.has(sp.Integral):
        return sp.Integral(expr, (var, lo, hi)), False
    return simplified, True


def validate_param_domain(
    var: sp.Symbol, lo: sp.Expr, hi: sp.Expr
) -> None:
    """Valida que los límites de un dominio paramétrico [lo, hi] sean coherentes."""
    if exact_zero_check(hi - lo) is True:
        raise ValueError(
            f"El dominio del parámetro '{var.name}' es degenerado (límites iguales)."
        )
    lo_f = to_finite_float(lo)
    hi_f = to_finite_float(hi)
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        raise ValueError(
            f"En el dominio de '{var.name}', el límite inferior debe ser menor "
            "que el superior."
        )


def safe_double_integral(
    integrand: sp.Expr,
    u: sp.Symbol,
    u0: sp.Expr,
    u1: sp.Expr,
    v: sp.Symbol,
    v0: sp.Expr,
    v1: sp.Expr,
) -> tuple[sp.Expr, bool]:
    """Evalúa ∬_D integrand du dv respetando dependencia de límites y Fubini."""
    u_dep_v = v in (u0.free_symbols | u1.free_symbols)
    v_dep_u = u in (v0.free_symbols | v1.free_symbols)
    if u_dep_v and v_dep_u:
        raise ValueError(
            "Los límites de ambos parámetros no pueden depender mutuamente."
        )

    if u_dep_v:
        orders = [((u, u0, u1), (v, v0, v1))]
    elif v_dep_u:
        orders = [((v, v0, v1), (u, u0, u1))]
    else:
        orders = [
            ((u, u0, u1), (v, v0, v1)),
            ((v, v0, v1), (u, u0, u1)),
        ]

    for (in_var, in_lo, in_hi), (out_var, out_lo, out_hi) in orders:
        inner_val, ok_in = safe_integrate_1d(integrand, in_var, in_lo, in_hi)
        if not ok_in:
            continue
        outer_val, ok_out = safe_integrate_1d(inner_val, out_var, out_lo, out_hi)
        if ok_out:
            return outer_val, True

    return sp.Integral(integrand, (u, u0, u1), (v, v0, v1)), False


def safe_triple_integral(
    integrand: sp.Expr,
    b1: tuple[sp.Symbol, sp.Expr, sp.Expr],
    b2: tuple[sp.Symbol, sp.Expr, sp.Expr],
    b3: tuple[sp.Symbol, sp.Expr, sp.Expr],
) -> tuple[sp.Expr, bool]:
    """Evalúa ∭ integrand en orden (b1 interna, b2 intermedia, b3 externa)."""
    v1, lo1, hi1 = b1
    v2, lo2, hi2 = b2
    v3, lo3, hi3 = b3
    val1, ok1 = safe_integrate_1d(integrand, v1, lo1, hi1)
    if not ok1:
        return sp.Integral(integrand, b1, b2, b3), False
    val2, ok2 = safe_integrate_1d(val1, v2, lo2, hi2)
    if not ok2:
        return sp.Integral(integrand, b1, b2, b3), False
    val3, ok3 = safe_integrate_1d(val2, v3, lo3, hi3)
    if not ok3:
        return sp.Integral(integrand, b1, b2, b3), False
    return val3, True


def build_parametric_surface_traces(
    r_vec: sp.Matrix,
    u: sp.Symbol,
    u0: sp.Expr,
    u1: sp.Expr,
    v: sp.Symbol,
    v0: sp.Expr,
    v1: sp.Expr,
    *,
    normal_sign: int = 1,
    field_vec: sp.Matrix | None = None,
    grid_n: int = 24,
) -> tuple[dict[str, Any], ...]:
    """Construye trazas Plotly 3D para dominios rectangulares o tipo I/II."""
    if r_vec.free_symbols - {u, v}:
        return ()

    active_field: sp.Matrix | None = None
    if field_vec is not None and not (field_vec.free_symbols - {X, Y, Z}):
        active_field = field_vec

    u_dep_v = v in (u0.free_symbols | u1.free_symbols)
    v_dep_u = u in (v0.free_symbols | v1.free_symbols)

    if not u_dep_v and not v_dep_u:
        u0_f, u1_f = to_finite_float(u0), to_finite_float(u1)
        v0_f, v1_f = to_finite_float(v0), to_finite_float(v1)
        if None in (u0_f, u1_f, v0_f, v1_f):
            return ()
        assert (
            u0_f is not None
            and u1_f is not None
            and v0_f is not None
            and v1_f is not None
        )
        if u0_f >= u1_f or v0_f >= v1_f:
            return ()
        return build_surface_plot(
            r_vec,
            u,
            v,
            (u0_f, u1_f),
            (v0_f, v1_f),
            normal_sign=normal_sign,
            field_vec=active_field,
            xyz=(X, Y, Z) if active_field is not None else None,
            grid_n=grid_n,
        )

    # Reparametrización afin s in [0, 1] para dominios con límites dependientes.
    s_sym = sp.Symbol("_s_plot", real=True)
    if v_dep_u and not u_dep_v:
        u0_f, u1_f = to_finite_float(u0), to_finite_float(u1)
        if u0_f is None or u1_f is None or u0_f >= u1_f:
            return ()
        v_expr = v0 + s_sym * (v1 - v0)
        if v_expr.free_symbols - {u, s_sym}:
            return ()
        r_reparam = r_vec.subs(v, v_expr)
        return build_surface_plot(
            r_reparam,
            u,
            s_sym,
            (u0_f, u1_f),
            (0.0, 1.0),
            normal_sign=normal_sign,
            field_vec=active_field,
            xyz=(X, Y, Z) if active_field is not None else None,
            grid_n=grid_n,
        )
    if u_dep_v and not v_dep_u:
        v0_f, v1_f = to_finite_float(v0), to_finite_float(v1)
        if v0_f is None or v1_f is None or v0_f >= v1_f:
            return ()
        u_expr = u0 + s_sym * (u1 - u0)
        if u_expr.free_symbols - {v, s_sym}:
            return ()
        r_reparam = r_vec.subs(u, u_expr)
        return build_surface_plot(
            r_reparam,
            s_sym,
            v,
            (0.0, 1.0),
            (v0_f, v1_f),
            normal_sign=normal_sign,
            field_vec=active_field,
            xyz=(X, Y, Z) if active_field is not None else None,
            grid_n=grid_n,
        )
    return ()


def _parse_surface_analysis_input(
    value: Any,
) -> tuple[
    sp.Matrix,
    sp.Symbol,
    sp.Symbol,
    tuple[sp.Expr, sp.Expr] | None,
    tuple[sp.Expr, sp.Expr] | None,
    tuple[sp.Expr, sp.Expr] | None,
    int,
]:
    """Analiza entradas flexibles para `surface_analysis`."""
    if not isinstance(value, tuple) or len(value) < 2 or len(value) > 5:
        raise ValueError(
            "Usa [r(u,v), [u, v]], [r(u,v), [u, u0, u1], [v, v0, v1]] "
            "o añade [u0, v0] y orientación opcional (1 o -1)."
        )

    r_vec = extract_vector(value[0], allowed_dims=(3,), name="superficie r(u,v)")
    u_range: tuple[sp.Expr, sp.Expr] | None = None
    v_range: tuple[sp.Expr, sp.Expr] | None = None
    pt: tuple[sp.Expr, sp.Expr] | None = None
    orient = 1

    if _is_bound_spec(value[1]):
        if len(value) < 3 or not _is_bound_spec(value[2]):
            raise ValueError(
                "Si indicas rango para el primer parámetro, debes incluir "
                "también [v, v0, v1]."
            )
        u_sym, u0, u1 = extract_bound_spec(value[1], name="rango de u")
        v_sym, v0, v1 = extract_bound_spec(value[2], name="rango de v")
        validate_param_domain(u_sym, u0, u1)
        validate_param_domain(v_sym, v0, v1)
        u_range = (u0, u1)
        v_range = (v0, v1)
        tail = value[3:]
    elif _is_symbol_pair(value[1]):
        u_sym = extract_symbol(value[1][0], name="primer parámetro")
        v_sym = extract_symbol(value[1][1], name="segundo parámetro")
        tail = value[2:]
    else:
        raise ValueError(
            "El segundo elemento debe ser [u, v] o un rango [u, u0, u1]."
        )

    if u_sym == v_sym:
        raise ValueError("Los dos parámetros de la superficie deben ser distintos.")

    if len(tail) == 1:
        if _is_scalar_pair(tail[0]):
            pt = (extract_scalar(tail[0][0]), extract_scalar(tail[0][1]))
        else:
            orient = extract_orientation(tail[0])
    elif len(tail) == 2:
        if not _is_scalar_pair(tail[0]):
            raise ValueError("El punto de evaluación debe escribirse como [u0, v0].")
        pt = (extract_scalar(tail[0][0]), extract_scalar(tail[0][1]))
        orient = extract_orientation(tail[1])
    elif len(tail) > 2:
        raise ValueError("Demasiados argumentos para el análisis de superficie.")

    return r_vec, u_sym, v_sym, u_range, v_range, pt, orient


def op_surface_analysis(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Análisis geométrico de superficie paramétrica (SUP-01 + SUP-02 + SUP-07)."""
    r_vec, u, v, u_range, v_range, pt, orient = _parse_surface_analysis_input(value)

    r_u = clean_vec(r_vec.diff(u))
    r_v = clean_vec(r_vec.diff(v))
    natural_n = clean_vec(r_u.cross(r_v))
    normal = clean_vec(sp.Integer(orient) * natural_n)

    warnings = list(
        check_nonzero_vector(
            normal,
            "vector normal r_u × r_v (la superficie es singular en todo el dominio)",
        )
    )

    sq_norm, norm_n = norm_sq_and_norm(normal)
    unit_n = clean_vec(normal / norm_n)

    e_coeff = clean_expr(r_u.dot(r_u))
    f_coeff = clean_expr(r_u.dot(r_v))
    g_coeff = clean_expr(r_v.dot(r_v))

    lagrange_ok = exact_zero_check(e_coeff * g_coeff - f_coeff**2 - sq_norm) is True
    ortho_ok = (
        exact_zero_check(normal.dot(r_u)) is True
        and exact_zero_check(normal.dot(r_v)) is True
    )

    u_name, v_name = u.name, v.name
    orient_txt = "" if orient == 1 else " con orientación invertida (-1)"
    steps: list[EducationalStep] = [
        EducationalStep(
            "sup_tangents",
            "Vectores tangentes parciales",
            f"Derivamos r({u_name}, {v_name}) respecto a {u_name} y a {v_name}.",
            rf"\mathbf{{r}}_{{{u_name}}} = \frac{{\partial \mathbf{{r}}}}"
            rf"{{\partial {u_name}}},\quad "
            rf"\mathbf{{r}}_{{{v_name}}} = \frac{{\partial \mathbf{{r}}}}"
            rf"{{\partial {v_name}}}",
            rf"\mathbf{{r}}_{{{u_name}}} = {format_vector_latex(r_u)},\quad "
            rf"\mathbf{{r}}_{{{v_name}}} = {format_vector_latex(r_v)}",
        ),
        EducationalStep(
            "sup_normal",
            "Vector normal fundamental y elemento de área",
            f"Calculamos el producto cruz r_{u_name} × r_{v_name}{orient_txt} y "
            "su norma ||N||.",
            rf"\mathbf{{N}} = {'' if orient == 1 else '-'}"
            rf"\mathbf{{r}}_{{{u_name}}} \times \mathbf{{r}}_{{{v_name}}}",
            rf"\mathbf{{N}} = {format_vector_latex(normal)},\quad "
            rf"\|\mathbf{{N}}\| = {sp.latex(norm_n)}",
        ),
        EducationalStep(
            "sup_unit_normal",
            "Vector normal unitario y primera forma fundamental",
            "Normalizamos N y obtenemos E = r_u·r_u, F = r_u·r_v, G = r_v·r_v "
            "(verificando EG − F² = ||N||²).",
            r"\hat{\mathbf{n}} = \frac{\mathbf{N}}{\|\mathbf{N}\|},\quad "
            r"I = E\,du^2 + 2F\,du\,dv + G\,dv^2",
            rf"\hat{{\mathbf{{n}}}} = {format_vector_latex(unit_n)},\quad "
            rf"(E, F, G) = \left({sp.latex(e_coeff)},\; {sp.latex(f_coeff)},\; "
            rf"{sp.latex(g_coeff)}\right)",
        ),
    ]

    regularity_text = (
        "Regular en todo el dominio (N ≠ 0)"
        if not warnings
        else f"Regular donde ||N|| ≠ 0 ({norm_n} ≠ 0)"
    )
    regularity_latex = (
        r"\mathbf{N} \neq \mathbf{0}\ \text{(regular en todo el dominio)}"
        if not warnings
        else rf"\text{{Regular donde }}\|\mathbf{{N}}\| = {sp.latex(norm_n)} \neq 0"
    )

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(format_vector_canonical(r_u), format_vector_latex(r_u)),
            f"Derivada parcial r_{u_name}",
        ),
        ResultItem(
            MathPayload(format_vector_canonical(r_v), format_vector_latex(r_v)),
            f"Derivada parcial r_{v_name}",
        ),
        ResultItem(
            MathPayload(str(norm_n), sp.latex(norm_n)),
            f"Elemento de área ||r_{u_name} × r_{v_name}||",
        ),
        ResultItem(
            MathPayload(format_vector_canonical(unit_n), format_vector_latex(unit_n)),
            "Vector normal unitario n̂",
        ),
        ResultItem(
            MathPayload(
                f"({e_coeff}, {f_coeff}, {g_coeff})",
                rf"\left({sp.latex(e_coeff)},\; {sp.latex(f_coeff)},\; "
                rf"{sp.latex(g_coeff)}\right)",
            ),
            "Primera forma fundamental (E, F, G)",
        ),
        ResultItem(
            MathPayload(regularity_text, regularity_latex),
            "Regularidad de la parametrización",
        ),
    ]

    traces: list[dict[str, Any]] = []
    if u_range is not None and v_range is not None:
        traces.extend(
            build_parametric_surface_traces(
                r_vec,
                u,
                u_range[0],
                u_range[1],
                v,
                v_range[0],
                v_range[1],
                normal_sign=orient,
            )
        )

    if pt is not None:
        u_pt, v_pt = pt
        sub_pt = {u: u_pt, v: v_pt}
        p0 = clean_vec(r_vec.subs(sub_pt, simultaneous=True))
        n0 = clean_vec(normal.subs(sub_pt, simultaneous=True))
        if any(c.has(sp.zoo, sp.oo, -sp.oo, sp.nan, sp.I) for c in p0) or any(
            c.has(sp.zoo, sp.oo, -sp.oo, sp.nan, sp.I) for c in n0
        ):
            raise ValueError(
                f"La superficie o su normal presentan una singularidad en "
                f"({u.name}, {v.name}) = ({u_pt}, {v_pt}); no existe plano tangente."
            )
        pt_warnings = check_nonzero_vector(
            n0,
            "vector normal en el punto elegido (punto singular: "
            "no existe plano tangente bien definido)",
        )
        warnings.extend(pt_warnings)
        _, n0_norm = norm_sq_and_norm(n0)
        unit_n0 = clean_vec(n0 / n0_norm)
        xyz_vec = sp.Matrix([X, Y, Z])
        plane_lhs = sp.expand(n0.dot(xyz_vec))
        plane_rhs = sp.expand(n0.dot(p0))
        plane_eq = sp.Eq(plane_lhs, plane_rhs)
        plane_canon = f"{plane_lhs} = {plane_rhs}"
        plane_latex = sp.latex(plane_eq)

        steps.append(
            EducationalStep(
                "sup_tangent_plane",
                "Plano tangente en el punto evaluado",
                "Evaluamos P₀ = r(u₀, v₀) y N₀ = N(u₀, v₀) y aplicamos "
                "N₀ · (X − P₀) = 0.",
                rf"\mathbf{{N}}_0 \cdot (\mathbf{{X}} - \mathbf{{P}}_0) = 0,\quad "
                rf"\mathbf{{P}}_0 = {format_vector_latex(p0)}",
                plane_latex,
            )
        )
        related.extend(
            [
                ResultItem(
                    MathPayload(
                        format_vector_canonical(p0), format_vector_latex(p0)
                    ),
                    f"Punto P₀ = r({u_pt}, {v_pt})",
                ),
                ResultItem(
                    MathPayload(
                        format_vector_canonical(n0), format_vector_latex(n0)
                    ),
                    "Normal en P₀",
                ),
                ResultItem(
                    MathPayload(
                        format_vector_canonical(unit_n0),
                        format_vector_latex(unit_n0),
                    ),
                    "Normal unitaria en P₀",
                ),
                ResultItem(
                    MathPayload(plane_canon, plane_latex),
                    "Plano tangente en P₀",
                ),
            ]
        )

        p0_floats = [to_finite_float(c) for c in p0]
        if traces and all(val is not None for val in p0_floats):
            traces.append(
                {
                    "type": "scatter3d",
                    "mode": "markers",
                    "name": "Punto P₀",
                    "x": [p0_floats[0]],
                    "y": [p0_floats[1]],
                    "z": [p0_floats[2]],
                    "marker": {"size": 6, "color": "#7C3AED"},
                }
            )

    return VectorWorkedResult(
        canonical_text=format_vector_canonical(normal),
        latex=format_vector_latex(normal),
        label=f"Vector normal N = {'-' if orient == -1 else ''}r_{u_name} × r_{v_name}",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if (lagrange_ok and ortho_ok) else None,
        warnings=tuple(warnings),
        graph_data=tuple(traces),
    )


def _parse_surface_area_input(
    value: Any,
) -> tuple[
    sp.Expr,
    sp.Matrix,
    sp.Symbol,
    sp.Expr,
    sp.Expr,
    sp.Symbol,
    sp.Expr,
    sp.Expr,
    int | None,
]:
    """Analiza [f, r, [u,u0,u1], [v,v0,v1]] o shorthand [r, [u,u0,u1], [v,v0,v1]]."""
    if not isinstance(value, tuple) or len(value) not in (3, 4, 5):
        raise ValueError(
            "Usa [f, r(u,v), [u, u0, u1], [v, v0, v1]] o "
            "[r(u,v), [u, u0, u1], [v, v0, v1]] para área superficial (f = 1)."
        )

    orient_arg: int | None = None
    if isinstance(value[0], tuple) and len(value[0]) == 3:
        # Shorthand f = 1: [r, [u, u0, u1], [v, v0, v1]] (y orient opcional)
        if len(value) not in (3, 4):
            raise ValueError(
                "Para área superficial usa [r(u,v), [u, u0, u1], [v, v0, v1]]."
            )
        f_expr: sp.Expr = sp.Integer(1)
        r_vec = extract_vector(value[0], allowed_dims=(3,), name="superficie r(u,v)")
        u, u0, u1 = extract_bound_spec(value[1], name="rango de u")
        v, v0, v1 = extract_bound_spec(value[2], name="rango de v")
        if len(value) == 4:
            orient_arg = extract_orientation(value[3])
    else:
        if len(value) not in (4, 5):
            raise ValueError(
                "Usa [f, r(u,v), [u, u0, u1], [v, v0, v1]] "
                "(con orientación opcional 1/-1)."
            )
        f_expr = extract_scalar(value[0])
        r_vec = extract_vector(value[1], allowed_dims=(3,), name="superficie r(u,v)")
        u, u0, u1 = extract_bound_spec(value[2], name="rango de u")
        v, v0, v1 = extract_bound_spec(value[3], name="rango de v")
        if len(value) == 5:
            orient_arg = extract_orientation(value[4])

    if u == v:
        raise ValueError("Los dos parámetros de la superficie deben ser distintos.")
    validate_param_domain(u, u0, u1)
    validate_param_domain(v, v0, v1)
    return f_expr, r_vec, u, u0, u1, v, v0, v1, orient_arg


def op_surface_area_scalar(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    """Área e integral de superficie escalar ∬_S f dS (SUP-03 + SUP-07)."""
    f_expr, r_vec, u, u0, u1, v, v0, v1, orient_arg = _parse_surface_area_input(value)

    r_u = clean_vec(r_vec.diff(u))
    r_v = clean_vec(r_vec.diff(v))
    normal = clean_vec(r_u.cross(r_v))
    if exact_zero_check(normal.dot(normal)) is True:
        raise ValueError(
            "La superficie es singular (r_u × r_v = 0 en todo el dominio); "
            "el elemento de área es idénticamente nulo."
        )

    _, d_area = norm_sq_and_norm(normal)
    f_sub = clean_expr(
        f_expr.subs({X: r_vec[0], Y: r_vec[1], Z: r_vec[2]}, simultaneous=True)
    )
    integrand = clean_expr(f_sub * d_area)

    warnings: list[str] = []
    if orient_arg == -1:
        warnings.append(
            "La integral de superficie escalar es independiente de la orientación: "
            "dS = ||r_u × r_v|| du dv ≥ 0 siempre conserva signo positivo."
        )

    val, evaluated = safe_double_integral(integrand, u, u0, u1, v, v0, v1)

    u_name, v_name = u.name, v.name
    is_area = exact_zero_check(f_expr - 1) is True
    label = (
        "Área superficial ∬_S dS"
        if is_area
        else "Integral de superficie escalar ∬_S f dS"
    )

    steps = (
        EducationalStep(
            "sup_area_elem",
            "Elemento de área superficial dS",
            f"Calculamos r_{u_name} × r_{v_name} y su norma positiva ||r_{u_name} × "
            f"r_{v_name}|| (invariante frente a la orientación).",
            rf"\mathbf{{r}}_{{{u_name}}} \times \mathbf{{r}}_{{{v_name}}} = "
            rf"{format_vector_latex(normal)}",
            rf"dS = {sp.latex(d_area)}\,d{u_name}\,d{v_name}",
        ),
        EducationalStep(
            "sup_area_setup",
            "Planteamiento de la integral doble",
            "Sustituimos r(u, v) en el campo escalar f y multiplicamos por dS.",
            rf"\iint_S f\,dS = \int_{{{sp.latex(v0)}}}^{{{sp.latex(v1)}}} "
            rf"\int_{{{sp.latex(u0)}}}^{{{sp.latex(u1)}}} "
            rf"{sp.latex(integrand)}\,d{u_name}\,d{v_name}",
            sp.latex(val),
        ),
    )

    traces = build_parametric_surface_traces(
        r_vec, u, u0, u1, v, v0, v1, normal_sign=1
    )

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(str(d_area), sp.latex(d_area)),
            f"Elemento de área ||r_{u_name} × r_{v_name}||",
        ),
        ResultItem(
            MathPayload(str(integrand), sp.latex(integrand)),
            "Integrando f(r(u,v))·||r_u × r_v||",
        ),
    ]

    if not evaluated:
        warnings.append(
            "No se encontró una antiderivada cerrada simbólica; se devuelve la "
            "integral planteada sin evaluar."
        )
        return VectorWorkedResult(
            canonical_text=str(val),
            latex=sp.latex(val),
            label=label,
            steps=steps,
            related=tuple(related),
            verification=None,
            warnings=tuple(warnings),
            coverage=StepCoverage.PARTIAL,
            status=ResolutionStatus.UNEVALUATED,
            graph_data=traces,
        )

    approx = numeric_approx_text(val)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )

    return VectorWorkedResult(
        canonical_text=str(val),
        latex=sp.latex(val),
        label=label,
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=tuple(warnings),
        graph_data=traces,
    )


def _parse_surface_flux_input(
    value: Any,
) -> tuple[
    sp.Matrix,
    sp.Matrix,
    sp.Symbol,
    sp.Expr,
    sp.Expr,
    sp.Symbol,
    sp.Expr,
    sp.Expr,
    int,
    bool,
]:
    """Analiza flujo paramétrico o sobre grafo z = g(x, y)."""
    if not isinstance(value, tuple) or len(value) not in (4, 5):
        raise ValueError(
            "Usa [F, r(u,v), [u, u0, u1], [v, v0, v1]] o "
            "[F, g(x,y), [x, x0, x1], [y, y0, y1]] (orientación opcional 1/-1)."
        )

    field_vec = extract_vector(value[0], allowed_dims=(3,), name="campo vectorial F")
    u, u0, u1 = extract_bound_spec(value[2], name="primer rango")
    v, v0, v1 = extract_bound_spec(value[3], name="segundo rango")
    if u == v:
        raise ValueError("Los dos parámetros de la superficie deben ser distintos.")
    validate_param_domain(u, u0, u1)
    validate_param_domain(v, v0, v1)
    orient = extract_orientation(value[4]) if len(value) == 5 else 1

    raw_surf = value[1]
    if isinstance(raw_surf, sp.Expr):
        g_expr = extract_scalar(raw_surf)
        # Si es grafo z = g(x, y) y pasaron [y, ...] antes que [x, ...],
        # reordenamos (x, y) para mantener r_x × r_y = (-g_x, -g_y, 1) (+k).
        if u == Y and v == X:
            u, u0, u1, v, v0, v1 = v, v0, v1, u, u0, u1
        r_vec = sp.Matrix([u, v, g_expr])
        return field_vec, r_vec, u, u0, u1, v, v0, v1, orient, True

    r_vec = extract_vector(raw_surf, allowed_dims=(3,), name="superficie r(u,v)")
    return field_vec, r_vec, u, u0, u1, v, v0, v1, orient, False


def op_surface_flux(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Integral de flujo ∬_S F · dS paramétrica o sobre grafo (SUP-04 + SUP-07)."""
    field_vec, r_vec, u, u0, u1, v, v0, v1, orient, is_graph = (
        _parse_surface_flux_input(value)
    )

    r_u = clean_vec(r_vec.diff(u))
    r_v = clean_vec(r_vec.diff(v))
    natural_n = clean_vec(r_u.cross(r_v))
    if exact_zero_check(natural_n.dot(natural_n)) is True:
        raise ValueError(
            "La superficie es singular (r_u × r_v = 0 en todo el dominio); "
            "no se puede definir un flujo orientado."
        )

    normal = clean_vec(sp.Integer(orient) * natural_n)
    f_sub = clean_vec(
        field_vec.subs({X: r_vec[0], Y: r_vec[1], Z: r_vec[2]}, simultaneous=True)
    )
    # Clave: F · (orient * r_u × r_v), sin multiplicar dos veces por ||r_u × r_v||.
    flux_integrand = clean_expr(f_sub.dot(normal))

    val, evaluated = safe_double_integral(flux_integrand, u, u0, u1, v, v0, v1)

    u_name, v_name = u.name, v.name
    orient_label = (
        "superior (+k)"
        if (is_graph and orient == 1)
        else "inferior (-k)"
        if (is_graph and orient == -1)
        else f"natural (+r_{u_name} × r_{v_name})"
        if orient == 1
        else f"invertida (-r_{u_name} × r_{v_name})"
    )

    mode_desc = (
        f"Para el grafo z = {r_vec[2]} usamos la normal orientada "
        f"N = {'+' if orient == 1 else '-'}(-g_{u_name}, -g_{v_name}, 1)."
        if is_graph
        else f"Usamos la normal orientada N = {'+' if orient == 1 else '-'}"
        f"(r_{u_name} × r_{v_name}) sin duplicar ||r_u × r_v||."
    )

    steps = (
        EducationalStep(
            "sup_flux_normal",
            "Vector normal orientado dS = N du dv",
            mode_desc,
            rf"\mathbf{{N}} = {format_vector_latex(normal)}",
            rf"\mathbf{{F}}(\mathbf{{r}}({u_name},{v_name})) = "
            rf"{format_vector_latex(f_sub)}",
        ),
        EducationalStep(
            "sup_flux_dot",
            "Producto punto F(r(u,v)) · N",
            "El flujo elemental es F · n̂ dS = F · N du dv.",
            rf"\mathbf{{F}} \cdot \mathbf{{N}} = {sp.latex(flux_integrand)}",
            rf"\iint_S \mathbf{{F}} \cdot d\mathbf{{S}} = "
            rf"\int_{{{sp.latex(v0)}}}^{{{sp.latex(v1)}}} "
            rf"\int_{{{sp.latex(u0)}}}^{{{sp.latex(u1)}}} "
            rf"{sp.latex(flux_integrand)}\,d{u_name}\,d{v_name} = {sp.latex(val)}",
        ),
    )

    traces = build_parametric_surface_traces(
        r_vec,
        u,
        u0,
        u1,
        v,
        v0,
        v1,
        normal_sign=orient,
        field_vec=field_vec,
    )

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(format_vector_canonical(normal), format_vector_latex(normal)),
            f"Normal orientada ({orient_label})",
        ),
        ResultItem(
            MathPayload(str(flux_integrand), sp.latex(flux_integrand)),
            "Integrando de flujo F(r)·N",
        ),
    ]

    if not evaluated:
        return VectorWorkedResult(
            canonical_text=str(val),
            latex=sp.latex(val),
            label="Flujo superficial ∬_S F · dS",
            steps=steps,
            related=tuple(related),
            verification=None,
            warnings=(
                "No se encontró una antiderivada cerrada simbólica; se muestra "
                "la integral de flujo planteada.",
            ),
            coverage=StepCoverage.PARTIAL,
            status=ResolutionStatus.UNEVALUATED,
            graph_data=traces,
        )

    approx = numeric_approx_text(val)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )

    return VectorWorkedResult(
        canonical_text=str(val),
        latex=sp.latex(val),
        label="Flujo superficial ∬_S F · dS",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        graph_data=traces,
    )
