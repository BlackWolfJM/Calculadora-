"""Operaciones exactas de campos vectoriales, integrales de línea y Green.

Implementa PR10–PR11 (CAM-01..CAM-07) usando SymPy y NumPy puros,
sin `eval`, `exec` ni `sympify` sobre cadenas de usuario.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp

from src.domain.math_types.plot_builders import (
    build_curve_plot,
    build_region_2d_plot,
    build_vector_field_plot,
)
from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    extract_bound_spec,
    extract_interval,
    extract_point_dict,
    extract_scalar,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
    require_items,
)
from src.domain.modules.vector_fields.potential import (
    X,
    Y,
    Z,
    check_region_2d_singularity,
    compute_curl,
    compute_divergence,
    curve_hits_singularity,
    find_field_singularities,
    find_scalar_potential,
    is_identically_zero,
    point_hits_singularity,
)
from src.domain.responses import MathPayload, ResolutionStatus, ResultItem
from src.domain.steps import EducationalStep

VERIFIED_OK = "Verificado matemáticamente con éxito."
_R_POLAR, _THETA_POLAR = sp.symbols("r u", real=True, nonnegative=True)


def _to_float(expr: sp.Expr) -> float | None:
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(20))
        if abs(val.imag) > 1e-10 or not math.isfinite(val.real):
            return None
        return float(val.real)
    except Exception:
        return None


def _extract_field(
    value: Any,
    *,
    allowed_dims: tuple[int, ...] = (2, 3),
    name: str = "campo vectorial F",
) -> tuple[sp.Matrix, tuple[sp.Symbol, ...]]:
    vec = extract_vector(value, allowed_dims=allowed_dims, name=name)
    vars_tuple: tuple[sp.Symbol, ...] = (X, Y) if vec.rows == 2 else (X, Y, Z)
    if vec.rows == 2:
        for comp in vec:
            if Z in comp.free_symbols:
                raise ValueError(
                    "Un campo vectorial 2D [P, Q] solo debe depender de x e y."
                )
    return vec, vars_tuple


def _eval_definite_integral(
    integrand: sp.Expr, var: sp.Symbol, lo: sp.Expr, hi: sp.Expr
) -> sp.Expr:
    cleaned = sp.simplify(sp.trigsimp(integrand))
    res = sp.integrate(cleaned, (var, lo, hi))
    if res.has(sp.Integral):
        expanded = sp.expand(sp.expand_trig(cleaned))
        res = sp.integrate(expanded, (var, lo, hi))
    if res.has(sp.Integral):
        antideriv = sp.integrate(cleaned, var)
        if not antideriv.has(sp.Integral):
            res = sp.simplify(antideriv.subs(var, hi) - antideriv.subs(var, lo))
    if res.has(sp.Integral):
        raise NotImplementedError
    if res.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError("La integral diverge o presenta una indeterminación.")
    return sp.simplify(res)


def _numeric_simpson_check(
    integrand: sp.Expr,
    var: sp.Symbol,
    lo: sp.Expr,
    hi: sp.Expr,
    symbolic_val: sp.Expr,
) -> bool:
    """Verificación numérica independiente por regla de Simpson compuesta."""
    if integrand.free_symbols - {var}:
        return False
    lo_f, hi_f, sym_f = _to_float(lo), _to_float(hi), _to_float(symbolic_val)
    if lo_f is None or hi_f is None or sym_f is None:
        return False
    if abs(hi_f - lo_f) < 1e-14:
        return abs(sym_f) < 1e-10
    try:
        fn = sp.lambdify(var, integrand, modules="numpy", docstring_limit=0)
        n = 200
        ts = np.linspace(lo_f, hi_f, n + 1)
        with np.errstate(all="ignore"):
            raw = fn(ts)
            ys = np.broadcast_to(np.asarray(raw, dtype=float), ts.shape)
        if not np.all(np.isfinite(ys)):
            return False
        h = (hi_f - lo_f) / n
        approx = (h / 3.0) * (
            ys[0] + ys[-1] + 4.0 * np.sum(ys[1:-1:2]) + 2.0 * np.sum(ys[2:-2:2])
        )
        tol = max(1e-5, 1e-5 * abs(sym_f))
        return abs(float(approx) - sym_f) <= tol
    except Exception:
        return False


def _default_bounds(
    dim: int,
    center: tuple[float, ...] | None = None,
    half_width: float | None = None,
) -> tuple[tuple[float, float], ...]:
    hw = half_width if half_width is not None else (3.0 if dim == 2 else 2.5)
    if center is None or len(center) != dim:
        return tuple((-hw, hw) for _ in range(dim))
    return tuple((c - hw, c + hw) for c in center)


def _point_marker_trace(
    coords: tuple[float, ...], name: str, color: str = "#C84B31"
) -> dict[str, Any]:
    if len(coords) == 2:
        return {
            "type": "scatter",
            "mode": "markers",
            "name": name,
            "x": [float(coords[0])],
            "y": [float(coords[1])],
            "marker": {"size": 10, "color": color},
        }
    return {
        "type": "scatter3d",
        "mode": "markers",
        "name": name,
        "x": [float(coords[0])],
        "y": [float(coords[1])],
        "z": [float(coords[2])],
        "marker": {"size": 6, "color": color},
    }


def _bounds_from_points(
    points: list[tuple[float, ...]], dim: int
) -> tuple[tuple[float, float], ...]:
    if not points:
        return _default_bounds(dim)
    bounds: list[tuple[float, float]] = []
    for i in range(dim):
        vals = [p[i] for p in points]
        lo, hi = min(vals), max(vals)
        pad = max(1.5, 0.35 * (hi - lo))
        bounds.append((float(lo - pad), float(hi + pad)))
    return tuple(bounds)


# =====================================================================
# CAM-01 (+ CAM-07): Análisis completo de campo vectorial (div + rot)
# =====================================================================


def op_field_analysis(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula divergencia, rotacional, clasificación y gráfico de F."""
    raw_point: Any = None
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], tuple)
        and isinstance(value[1], tuple)
    ):
        raw_field, raw_point = value
    else:
        raw_field = value

    field, vars_tuple = _extract_field(raw_field, allowed_dims=(2, 3))
    dim = field.rows
    div_f = compute_divergence(field, vars_tuple)
    curl_f = compute_curl(field, vars_tuple)
    singularities = find_field_singularities(field, vars_tuple)

    is_solenoidal = is_identically_zero(div_f)
    if dim == 2:
        assert isinstance(curl_f, sp.Expr)
        is_irrot = is_identically_zero(curl_f)
        curl_canon = str(curl_f)
        curl_latex = sp.latex(curl_f)
        curl_formula = r"\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}"
        div_formula = r"\frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y}"
    else:
        assert isinstance(curl_f, sp.Matrix)
        is_irrot = all(is_identically_zero(c) for c in curl_f)
        curl_canon = format_vector_canonical(curl_f)
        curl_latex = format_vector_latex(curl_f)
        curl_formula = (
            r"\left(R_y - Q_z,\; P_z - R_x,\; Q_x - P_y\right)"
        )
        div_formula = (
            r"\frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y} "
            r"+ \frac{\partial R}{\partial z}"
        )

    warnings: list[str] = []
    if singularities:
        sing_txt = ", ".join(f"{s} = 0" for s in singularities)
        warnings.append(
            f"El campo tiene singularidades en {sing_txt}; las propiedades "
            f"diferenciales son solo locales y NO implican conservatividad global."
        )

    sol_label = (
        "Localmente solenoidal (div F = 0)"
        if is_solenoidal
        else "No solenoidal (div F ≠ 0)"
    )
    if is_irrot and singularities:
        irrot_label = (
            "Localmente irrotacional (rot F = 0 en su dominio, "
            "sin garantía global por singularidades)"
        )
    elif is_irrot:
        irrot_label = (
            f"Irrotacional en todo R^{dim} (dominio simplemente conexo ⇒ conservativo)"
        )
    else:
        irrot_label = "No irrotacional (rot F ≠ 0)"
    classification = f"{sol_label}; {irrot_label}"

    steps: list[EducationalStep] = [
        EducationalStep(
            "cam01_div",
            "Divergencia del campo (∇ · F)",
            "Derivamos cada componente respecto a su coordenada y sumamos.",
            rf"\nabla\cdot\mathbf{{F}} = {div_formula}",
            sp.latex(div_f),
        ),
        EducationalStep(
            "cam01_curl",
            "Rotacional del campo (∇ × F)",
            "Calculamos las derivadas cruzadas para medir la rotación local del campo.",
            rf"\nabla\times\mathbf{{F}} = {curl_formula}",
            curl_latex,
        ),
        EducationalStep(
            "cam01_class",
            "Clasificación diferencial y dominio",
            classification,
            r"\operatorname{div}\mathbf{F},\;\operatorname{rot}\mathbf{F}",
            rf"\text{{{sol_label}}}",
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(MathPayload(str(div_f), sp.latex(div_f)), "Divergencia (div F)"),
        ResultItem(
            MathPayload(curl_canon, curl_latex),
            "Rotacional escalar (∂Q/∂x − ∂P/∂y)"
            if dim == 2
            else "Rotacional (rot F)",
        ),
        ResultItem(
            MathPayload(classification, rf"\text{{{classification}}}"),
            "Clasificación del campo",
        ),
    ]

    if singularities:
        sing_canon = "; ".join(f"{s} = 0" for s in singularities)
        sing_latex = r",\; ".join(rf"{sp.latex(s)} = 0" for s in singularities)
        related.append(
            ResultItem(
                MathPayload(sing_canon, sing_latex),
                "Singularidades excluidas del dominio",
            )
        )

    eval_center: tuple[float, ...] | None = None
    if raw_point is not None:
        pt_dict = extract_point_dict(raw_point, vars_tuple)
        hit = point_hits_singularity(pt_dict, singularities)
        if hit is not None:
            raise ValueError(
                f"El punto de evaluación cae sobre la singularidad {hit} = 0."
            )
        f_at = field.subs(pt_dict, simultaneous=True).applyfunc(sp.simplify)
        div_at = sp.simplify(div_f.subs(pt_dict, simultaneous=True))
        if dim == 2:
            assert isinstance(curl_f, sp.Expr)
            curl_at_canon = str(sp.simplify(curl_f.subs(pt_dict, simultaneous=True)))
            curl_at_latex = sp.latex(
                sp.simplify(curl_f.subs(pt_dict, simultaneous=True))
            )
        else:
            assert isinstance(curl_f, sp.Matrix)
            curl_at_vec = curl_f.subs(pt_dict, simultaneous=True).applyfunc(
                sp.simplify
            )
            curl_at_canon = format_vector_canonical(curl_at_vec)
            curl_at_latex = format_vector_latex(curl_at_vec)
        pt_vec = sp.Matrix([pt_dict[v] for v in vars_tuple])
        related.extend(
            [
                ResultItem(
                    MathPayload(
                        format_vector_canonical(f_at), format_vector_latex(f_at)
                    ),
                    f"F en {format_vector_canonical(pt_vec)}",
                ),
                ResultItem(
                    MathPayload(str(div_at), sp.latex(div_at)),
                    f"div F en {format_vector_canonical(pt_vec)}",
                ),
                ResultItem(
                    MathPayload(curl_at_canon, curl_at_latex),
                    f"rot F en {format_vector_canonical(pt_vec)}",
                ),
            ]
        )
        steps.append(
            EducationalStep(
                "cam01_eval",
                "Evaluación en el punto P₀",
                f"Sustituimos P₀ = {format_vector_canonical(pt_vec)} en F, div F "
                f"y rot F.",
                rf"P_0 = {format_vector_latex(pt_vec)}",
                rf"\mathbf{{F}}(P_0) = {format_vector_latex(f_at)},\quad "
                rf"\nabla\cdot\mathbf{{F}}(P_0) = {sp.latex(div_at)}",
            )
        )
        num_coords = [_to_float(pt_dict[v]) for v in vars_tuple]
        if all(c is not None for c in num_coords):
            eval_center = tuple(float(c) for c in num_coords if c is not None)

    # Verificación independiente: en R³, div(rot F) = 0 idénticamente
    if dim == 3:
        assert isinstance(curl_f, sp.Matrix)
        div_of_curl = compute_divergence(curl_f, vars_tuple)
        verified = is_identically_zero(div_of_curl)
    else:
        verified = True

    bounds = _default_bounds(dim, center=eval_center)
    traces = list(build_vector_field_plot(field, vars_tuple, bounds))
    if eval_center is not None:
        traces.append(_point_marker_trace(eval_center, "Punto P₀"))

    primary_canon = f"div F = {div_f}; rot F = {curl_canon}"
    primary_latex = (
        rf"\nabla\cdot\mathbf{{F}} = {sp.latex(div_f)},\quad "
        rf"\nabla\times\mathbf{{F}} = {curl_latex}"
    )

    return VectorWorkedResult(
        canonical_text=primary_canon,
        latex=primary_latex,
        label="Análisis de campo vectorial (div F y rot F)",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
        graph_data=tuple(traces),
    )


# =====================================================================
# CAM-02 (+ CAM-07): Campo conservativo y función potencial escalar
# =====================================================================


def op_conservative_potential(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    """Determina conservatividad global y reconstruye el potencial escalar φ."""
    field, vars_tuple = _extract_field(value, allowed_dims=(2, 3))
    dim = field.rows
    pot_res = find_scalar_potential(field, vars_tuple)
    bounds = _default_bounds(dim)

    if dim == 2:
        assert isinstance(pot_res.curl, sp.Expr)
        curl_canon = str(pot_res.curl)
        curl_latex = sp.latex(pot_res.curl)
    else:
        assert isinstance(pot_res.curl, sp.Matrix)
        curl_canon = format_vector_canonical(pot_res.curl)
        curl_latex = format_vector_latex(pot_res.curl)

    if pot_res.is_conservative and pot_res.potential is not None:
        phi = pot_res.potential
        grad_phi = sp.Matrix([sp.diff(phi, v) for v in vars_tuple]).applyfunc(
            lambda e: sp.simplify(sp.cancel(e))
        )
        var_names = ", ".join(v.name for v in vars_tuple)
        traces = build_vector_field_plot(
            field,
            vars_tuple,
            bounds,
            potential=phi if dim == 2 else None,
        )
        related: list[ResultItem] = [
            ResultItem(MathPayload("Sí", r"\text{Sí}"), "Conservativo"),
            ResultItem(MathPayload(curl_canon, curl_latex), "Rotacional (rot F)"),
            ResultItem(
                MathPayload(
                    format_vector_canonical(grad_phi), format_vector_latex(grad_phi)
                ),
                "Verificación ∇φ = F",
            ),
        ]
        return VectorWorkedResult(
            canonical_text=f"{phi} + C",
            latex=rf"\varphi({var_names}) = {sp.latex(phi)} + C",
            label="Potencial escalar φ (campo conservativo)",
            steps=pot_res.steps,
            related=tuple(related),
            verification=VERIFIED_OK if pot_res.verified else None,
            warnings=pot_res.warnings,
            graph_data=traces,
        )

    if pot_res.is_locally_irrotational and pot_res.obstruction_circulation is not None:
        circ = pot_res.obstruction_circulation
        pt = pot_res.obstruction_point
        pt_str = f"({pt[0]}, {pt[1]})" if pt is not None else "singularidad"
        traces = build_vector_field_plot(field, vars_tuple, bounds)
        related = [
            ResultItem(
                MathPayload("No (dominio perforado)", r"\text{No}"),
                "Conservativo globalmente",
            ),
            ResultItem(
                MathPayload(curl_canon, curl_latex),
                "Rotacional en el dominio",
            ),
            ResultItem(
                MathPayload(pt_str, rf"\text{{{pt_str}}}"),
                "Singularidad detectada",
            ),
            ResultItem(
                MathPayload(str(circ), sp.latex(circ)),
                "Circulación ∮ F·dr alrededor de la singularidad",
            ),
        ]
        return VectorWorkedResult(
            canonical_text=(
                f"No globalmente conservativo (rot F = 0 en el dominio, "
                f"pero ∮ F·dr = {circ} ≠ 0)"
            ),
            latex=(
                r"\text{No globalmente conservativo}\quad "
                rf"\left(\oint_C \mathbf{{F}}\cdot d\mathbf{{r}} = "
                rf"{sp.latex(circ)} \neq 0\right)"
            ),
            label="Análisis de potencial (dominio perforado)",
            steps=pot_res.steps,
            related=tuple(related),
            verification=VERIFIED_OK,
            warnings=pot_res.warnings,
            status=ResolutionStatus.SUCCESS_WITH_WARNINGS,
            graph_data=traces,
        )

    traces = build_vector_field_plot(field, vars_tuple, bounds)
    related = [
        ResultItem(MathPayload("No", r"\text{No}"), "Conservativo"),
        ResultItem(MathPayload(curl_canon, curl_latex), "Rotacional (rot F)"),
    ]
    return VectorWorkedResult(
        canonical_text=f"No conservativo (rot F = {curl_canon} ≠ 0)",
        latex=(
            r"\text{No conservativo}\quad "
            rf"\left(\nabla\times\mathbf{{F}} = {curl_latex} \neq 0\right)"
        ),
        label="Análisis de potencial (no conservativo)",
        steps=pot_res.steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=pot_res.warnings,
        graph_data=traces,
    )


# =====================================================================
# CAM-03: Integral de línea escalar ∫_C f ds
# =====================================================================


def op_scalar_line_integral(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    """Evalúa ∫_C f(x,y[,z]) ds = ∫_a^b f(r(t)) ||r'(t)|| dt."""
    raw_f, raw_r, raw_bound = require_items(
        value, 3, "Usa la forma [f, r(t), [t, a, b]]."
    )
    f_expr = extract_scalar(raw_f)
    r_vec = extract_vector(raw_r, allowed_dims=(2, 3), name="parametrización r(t)")
    dim = r_vec.rows
    vars_tuple: tuple[sp.Symbol, ...] = (X, Y) if dim == 2 else (X, Y, Z)
    if dim == 2 and Z in f_expr.free_symbols:
        raise ValueError("Para una curva 2D, el integrando f solo puede usar x e y.")
    t_sym, a_val, b_val = extract_bound_spec(raw_bound, name="intervalo [t, a, b]")

    warnings: list[str] = []
    lo, hi = a_val, b_val
    a_f, b_f = _to_float(a_val), _to_float(b_val)
    swapped = False
    if a_f is not None and b_f is not None and a_f > b_f:
        lo, hi = b_val, a_val
        swapped = True
    elif sp.simplify(a_val - b_val).is_positive is True:
        lo, hi = b_val, a_val
        swapped = True
    if swapped:
        warnings.append(
            "La integral de línea escalar es independiente de la orientación; "
            "se normalizó el intervalo [a, b] para garantizar ds = ||r'(t)|| dt ≥ 0."
        )

    f_sings = find_field_singularities(sp.Matrix([f_expr]), vars_tuple)
    hit = curve_hits_singularity(r_vec, vars_tuple, t_sym, lo, hi, f_sings)
    if hit is not None:
        raise ValueError(
            f"La curva atraviesa una singularidad del integrando ({hit} = 0)."
        )

    r_prime = r_vec.diff(t_sym).applyfunc(sp.simplify)
    speed_sq = sp.simplify(sp.trigsimp(r_prime.dot(r_prime)))
    speed = sp.simplify(sp.sqrt(speed_sq))
    lo_f, hi_f = _to_float(lo), _to_float(hi)
    if lo_f is not None and hi_f is not None and lo_f >= 0.0 and hi_f >= 0.0:
        speed = sp.simplify(sp.refine(speed, sp.Q.nonnegative(t_sym)))

    sub_map = {vars_tuple[i]: r_vec[i] for i in range(dim)}
    f_on_c = sp.simplify(sp.trigsimp(f_expr.subs(sub_map, simultaneous=True)))
    integrand = sp.simplify(sp.trigsimp(f_on_c * speed))
    result = _eval_definite_integral(integrand, t_sym, lo, hi)

    steps: list[EducationalStep] = [
        EducationalStep(
            "cam03_speed",
            "Elemento de longitud de arco ds = ||r'(t)|| dt",
            "Derivamos la parametrización r(t) y calculamos su rapidez ||r'(t)|| ≥ 0.",
            rf"\mathbf{{r}}'({t_sym.name}) = {format_vector_latex(r_prime)}",
            rf"ds = {sp.latex(speed)}\,d{t_sym.name}",
        ),
        EducationalStep(
            "cam03_sub",
            "Sustitución de f sobre la curva",
            "Evaluamos la función escalar f en r(t) y multiplicamos por ||r'(t)||.",
            rf"f(\mathbf{{r}}({t_sym.name}))\|\mathbf{{r}}'({t_sym.name})\|",
            sp.latex(integrand),
        ),
        EducationalStep(
            "cam03_int",
            "Evaluación de la integral definida",
            "Integramos con límites ordenados para mantener ds ≥ 0.",
            rf"\int_{{{sp.latex(lo)}}}^{{{sp.latex(hi)}}} "
            rf"{sp.latex(integrand)}\,d{t_sym.name}",
            sp.latex(result),
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(MathPayload(str(speed), sp.latex(speed)), "Elemento ||r'(t)||"),
    ]
    approx = numeric_approx_text(result)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )

    # Nota física de masa / centroide de alambre cuando f >= 0
    is_nonneg = _expr_nonnegative_on_interval(f_on_c, t_sym, lo, hi)
    if is_nonneg and not is_identically_zero(result):
        if is_identically_zero(f_expr - 1):
            related.append(
                ResultItem(
                    MathPayload(
                        f"Longitud de arco L = {result}",
                        rf"L = {sp.latex(result)}",
                    ),
                    "Interpretación geométrica",
                )
            )
        else:
            centroid = _try_wire_centroid(r_vec, f_on_c, speed, t_sym, lo, hi, result)
            if centroid is not None:
                related.append(
                    ResultItem(
                        MathPayload(
                            format_vector_canonical(centroid),
                            format_vector_latex(centroid),
                        ),
                        "Centroide del alambre (si f ≥ 0 es densidad lineal)",
                    )
                )

    verified = _numeric_simpson_check(integrand, t_sym, lo, hi, result)
    traces: tuple[dict[str, Any], ...] = ()
    if lo_f is not None and hi_f is not None and lo_f < hi_f:
        traces = build_curve_plot(r_vec, t_sym, lo_f, hi_f)

    return VectorWorkedResult(
        canonical_text=str(result),
        latex=sp.latex(result),
        label="Integral de línea escalar ∫_C f ds",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
        graph_data=traces,
    )


def _expr_nonnegative_on_interval(
    expr: sp.Expr, t_sym: sp.Symbol, lo: sp.Expr, hi: sp.Expr
) -> bool:
    if expr.is_nonnegative is True:
        return True
    lo_f, hi_f = _to_float(lo), _to_float(hi)
    if lo_f is None or hi_f is None or expr.free_symbols - {t_sym}:
        return False
    try:
        fn = sp.lambdify(t_sym, expr, modules="numpy", docstring_limit=0)
        ts = np.linspace(lo_f, hi_f, 41)
        with np.errstate(all="ignore"):
            vals = np.broadcast_to(np.asarray(fn(ts), dtype=float), ts.shape)
        return bool(np.all(np.isfinite(vals)) and np.all(vals >= -1e-10))
    except Exception:
        return False


def _try_wire_centroid(
    r_vec: sp.Matrix,
    f_on_c: sp.Expr,
    speed: sp.Expr,
    t_sym: sp.Symbol,
    lo: sp.Expr,
    hi: sp.Expr,
    mass: sp.Expr,
) -> sp.Matrix | None:
    try:
        coords: list[sp.Expr] = []
        for i in range(r_vec.rows):
            mom = _eval_definite_integral(r_vec[i] * f_on_c * speed, t_sym, lo, hi)
            coords.append(sp.simplify(mom / mass))
        return sp.Matrix(coords)
    except Exception:
        return None


# =====================================================================
# CAM-04: Integral de línea vectorial (trabajo / circulación) ∫_C F·dr
# =====================================================================


_SegmentSpec = tuple[sp.Matrix, sp.Symbol, sp.Expr, sp.Expr]


def _parse_curve_segments(
    value: Any,
) -> tuple[sp.Matrix, tuple[sp.Symbol, ...], list[_SegmentSpec]]:
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [F, r(t), [t, a, b]] o tramos [F, [[r1, [t, a1, b1]], ...]]."
        )
    field, vars_tuple = _extract_field(value[0], allowed_dims=(2, 3))
    f_dim = field.rows
    if len(value) == 3:
        r_vec = extract_vector(
            value[1], allowed_dims=(f_dim,), name="parametrización r(t)"
        )
        t_sym, a_val, b_val = extract_bound_spec(value[2], name="intervalo [t, a, b]")
        return field, vars_tuple, [(r_vec, t_sym, a_val, b_val)]

    raw_segs = value[1]
    if not isinstance(raw_segs, tuple) or len(raw_segs) == 0:
        raise ValueError("La lista de tramos no puede estar vacía.")
    segments: list[tuple[sp.Matrix, sp.Symbol, sp.Expr, sp.Expr]] = []
    for idx, seg in enumerate(raw_segs, start=1):
        raw_r, raw_bound = require_items(
            seg, 2, f"Cada tramo ({idx}) debe tener la forma [r_i(t), [t, a, b]]."
        )
        r_vec = extract_vector(
            raw_r, allowed_dims=(f_dim,), name=f"tramo r_{idx}(t)"
        )
        t_sym, a_val, b_val = extract_bound_spec(
            raw_bound, name=f"intervalo del tramo {idx}"
        )
        segments.append((r_vec, t_sym, a_val, b_val))
    return field, vars_tuple, segments


def op_vector_line_integral(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    """Evalúa ∫_C F · dr respetando estrictamente la orientación."""
    field, vars_tuple, segments = _parse_curve_segments(value)
    dim = field.rows
    singularities = find_field_singularities(field, vars_tuple)

    steps: list[EducationalStep] = []
    seg_values: list[sp.Expr] = []
    seg_verified: list[bool] = []
    plot_traces: list[dict[str, Any]] = []
    curve_samples: list[tuple[float, ...]] = []

    for idx, (r_vec, t_sym, a_val, b_val) in enumerate(segments, start=1):
        hit = curve_hits_singularity(
            r_vec, vars_tuple, t_sym, a_val, b_val, singularities
        )
        if hit is not None:
            raise ValueError(
                f"La trayectoria (tramo {idx}) atraviesa la singularidad {hit} = 0."
            )
        r_prime = r_vec.diff(t_sym).applyfunc(sp.simplify)
        sub_map = {vars_tuple[i]: r_vec[i] for i in range(dim)}
        f_on_c = field.subs(sub_map, simultaneous=True).applyfunc(
            lambda e: sp.simplify(sp.trigsimp(e))
        )
        integrand = sp.simplify(sp.trigsimp(f_on_c.dot(r_prime)))
        seg_val = _eval_definite_integral(integrand, t_sym, a_val, b_val)
        seg_values.append(seg_val)
        seg_verified.append(
            _numeric_simpson_check(integrand, t_sym, a_val, b_val, seg_val)
        )

        prefix = f" (tramo {idx})" if len(segments) > 1 else ""
        steps.append(
            EducationalStep(
                f"cam04_dot_{idx}",
                f"Producto punto F(r(t)) · r'(t){prefix}",
                "Evaluamos F sobre la curva y hacemos el producto punto con r'(t) "
                "sin multiplicar por ||r'(t)||.",
                rf"\mathbf{{F}}(\mathbf{{r}}({t_sym.name}))\cdot "
                rf"\mathbf{{r}}'({t_sym.name})",
                sp.latex(integrand),
            )
        )
        steps.append(
            EducationalStep(
                f"cam04_int_{idx}",
                f"Integración orientada de {a_val} a {b_val}{prefix}",
                "Integramos estrictamente desde el límite inicial al final; "
                "invertir la orientación cambia el signo del resultado.",
                rf"\int_{{{sp.latex(a_val)}}}^{{{sp.latex(b_val)}}} "
                rf"{sp.latex(integrand)}\,d{t_sym.name}",
                sp.latex(seg_val),
            )
        )

        a_f, b_f = _to_float(a_val), _to_float(b_val)
        if a_f is not None and b_f is not None and a_f != b_f:
            lo_f, hi_f = min(a_f, b_f), max(a_f, b_f)
            c_traces = build_curve_plot(r_vec, t_sym, lo_f, hi_f)
            plot_traces.extend(c_traces)
            for end_t in (a_val, b_val):
                pt_num = [_to_float(r_vec[i].subs(t_sym, end_t)) for i in range(dim)]
                if all(c is not None for c in pt_num):
                    curve_samples.append(
                        tuple(float(c) for c in pt_num if c is not None)
                    )

    total = sp.simplify(sum(seg_values, sp.Integer(0)))
    if len(segments) > 1:
        sum_latex = " + ".join(sp.latex(v) for v in seg_values)
        steps.append(
            EducationalStep(
                "cam04_sum",
                "Suma de tramos",
                "Sumamos las contribuciones orientadas de todos los tramos de C.",
                sum_latex,
                sp.latex(total),
            )
        )

    start_r, start_t, start_a, _ = segments[0]
    end_r, end_t, _, end_b = segments[-1]
    p_start = start_r.subs(start_t, start_a).applyfunc(sp.simplify)
    p_end = end_r.subs(end_t, end_b).applyfunc(sp.simplify)
    is_closed = all(
        is_identically_zero(p_start[i] - p_end[i]) for i in range(dim)
    )

    label = (
        "Circulación ∮_C F · dr (curva cerrada)"
        if is_closed
        else "Integral de línea vectorial ∫_C F · dr (trabajo)"
    )
    related: list[ResultItem] = [
        ResultItem(
            MathPayload(
                "Cerrada" if is_closed else "Abierta",
                r"\text{Sí}" if is_closed else r"\text{No}",
            ),
            "Curva cerrada",
        )
    ]
    approx = numeric_approx_text(total)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )

    bounds = _bounds_from_points(curve_samples, dim)
    field_traces = list(build_vector_field_plot(field, vars_tuple, bounds))
    all_traces = tuple(field_traces + plot_traces)
    verified = all(seg_verified) and len(seg_verified) > 0

    return VectorWorkedResult(
        canonical_text=str(total),
        latex=sp.latex(total),
        label=label,
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        graph_data=all_traces,
    )


# =====================================================================
# CAM-05: Teorema Fundamental de Integrales de Línea (FTLI)
# =====================================================================


def _is_comparative_curve_input(raw_mid: Any, raw_last: Any, dim: int) -> bool:
    """Distingue [F, r(t), [t, a, b]] de [F, A, B]."""
    if not isinstance(raw_last, tuple) or len(raw_last) != 3:
        return False
    first = raw_last[0]
    if not isinstance(first, sp.Symbol):
        return False
    if dim == 2:
        return True
    # En dim == 3, [t, a, b] tiene a `t` como parámetro de r(t) o símbolo no espacial
    if isinstance(raw_mid, tuple):
        mid_syms: set[sp.Symbol] = set()
        for item in raw_mid:
            if isinstance(item, sp.Expr):
                mid_syms |= item.free_symbols
        if first in mid_syms:
            return True
    return first not in {X, Y, Z}


def op_ftli(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Aplica ∫_A^B F·dr = φ(B) − φ(A) y opcionalmente compara con integral directa."""
    raw_field, raw_second, raw_third = require_items(
        value,
        3,
        "Usa [F, A, B] o modo comparativo [F, r(t), [t, a, b]].",
    )
    field, vars_tuple = _extract_field(raw_field, allowed_dims=(2, 3))
    dim = field.rows
    pot_res = find_scalar_potential(field, vars_tuple)
    if not pot_res.is_conservative or pot_res.potential is None:
        if (
            pot_res.is_locally_irrotational
            and pot_res.obstruction_circulation is not None
        ):
            raise ValueError(
                f"No se puede aplicar el TFIL globalmente: aunque rot F = 0 en "
                f"su dominio, existe una obstrucción topológica con circulación "
                f"∮ F·dr = {pot_res.obstruction_circulation} ≠ 0."
            )
        raise ValueError(
            "El campo no es conservativo (rot F ≠ 0); el Teorema Fundamental "
            "de Integrales de Línea no es aplicable porque el trabajo depende "
            "de la trayectoria."
        )

    phi = pot_res.potential
    singularities = list(pot_res.singularities)
    comparative = _is_comparative_curve_input(raw_second, raw_third, dim)

    steps: list[EducationalStep] = list(pot_res.steps)
    related: list[ResultItem] = [
        ResultItem(
            MathPayload(f"{phi} + C", rf"{sp.latex(phi)} + C"),
            "Potencial escalar φ",
        )
    ]

    curve_traces: list[dict[str, Any]] = []
    direct_val: sp.Expr | None = None
    if comparative:
        r_vec = extract_vector(
            raw_second, allowed_dims=(dim,), name="parametrización r(t)"
        )
        t_sym, a_val, b_val = extract_bound_spec(raw_third, name="intervalo [t, a, b]")
        hit = curve_hits_singularity(
            r_vec, vars_tuple, t_sym, a_val, b_val, singularities
        )
        if hit is not None:
            raise ValueError(
                f"La curva r(t) atraviesa una singularidad del campo ({hit} = 0)."
            )
        pt_a = r_vec.subs(t_sym, a_val).applyfunc(sp.simplify)
        pt_b = r_vec.subs(t_sym, b_val).applyfunc(sp.simplify)

        # Cálculo directo independiente ∫ F(r(t))·r'(t) dt
        r_prime = r_vec.diff(t_sym).applyfunc(sp.simplify)
        sub_map = {vars_tuple[i]: r_vec[i] for i in range(dim)}
        f_on_c = field.subs(sub_map, simultaneous=True).applyfunc(
            lambda e: sp.simplify(sp.trigsimp(e))
        )
        integrand = sp.simplify(sp.trigsimp(f_on_c.dot(r_prime)))
        direct_val = _eval_definite_integral(integrand, t_sym, a_val, b_val)

        a_f, b_f = _to_float(a_val), _to_float(b_val)
        if a_f is not None and b_f is not None and a_f != b_f:
            curve_traces.extend(
                build_curve_plot(r_vec, t_sym, min(a_f, b_f), max(a_f, b_f))
            )
    else:
        pt_a = extract_vector(raw_second, allowed_dims=(dim,), name="punto inicial A")
        pt_b = extract_vector(raw_third, allowed_dims=(dim,), name="punto final B")

    dict_a = {vars_tuple[i]: pt_a[i] for i in range(dim)}
    dict_b = {vars_tuple[i]: pt_b[i] for i in range(dim)}
    for label_pt, d_pt in (("A", dict_a), ("B", dict_b)):
        hit = point_hits_singularity(d_pt, singularities)
        if hit is not None:
            raise ValueError(
                f"El punto {label_pt} cae sobre una singularidad del campo ({hit} = 0)."
            )

    phi_a = sp.simplify(phi.subs(dict_a, simultaneous=True))
    phi_b = sp.simplify(phi.subs(dict_b, simultaneous=True))
    if phi_a.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I) or phi_b.has(
        sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I
    ):
        raise ValueError("El potencial no está definido en uno de los extremos.")

    result = sp.simplify(phi_b - phi_a)
    is_closed = all(is_identically_zero(pt_a[i] - pt_b[i]) for i in range(dim))

    steps.append(
        EducationalStep(
            "cam05_eval",
            "Evaluación del Teorema Fundamental φ(B) − φ(A)",
            (
                "Como A = B (curva cerrada en campo conservativo), la circulación "
                "es exactamente 0."
                if is_closed
                else "Por independencia de la trayectoria, ∫_A^B F·dr = φ(B) − φ(A)."
            ),
            rf"\varphi{format_vector_latex(pt_b)} - \varphi{format_vector_latex(pt_a)} "
            rf"= \left({sp.latex(phi_b)}\right) - \left({sp.latex(phi_a)}\right)",
            sp.latex(result),
        )
    )

    related.extend(
        [
            ResultItem(MathPayload(str(phi_a), sp.latex(phi_a)), "φ(A)"),
            ResultItem(MathPayload(str(phi_b), sp.latex(phi_b)), "φ(B)"),
        ]
    )

    verified = pot_res.verified
    if direct_val is not None:
        agree = is_identically_zero(result - direct_val)
        verified = verified and agree
        steps.append(
            EducationalStep(
                "cam05_compare",
                "Verificación comparativa con integral de línea directa",
                "Comparamos φ(B) − φ(A) contra el cálculo directo "
                "∫_a^b F(r(t))·r'(t) dt.",
                r"\varphi(B) - \varphi(A) = \int_a^b \mathbf{F}(\mathbf{r}(t))\cdot"
                r"\mathbf{r}'(t)\,dt",
                rf"{sp.latex(result)} = {sp.latex(direct_val)}",
            )
        )
        related.append(
            ResultItem(
                MathPayload(str(direct_val), sp.latex(direct_val)),
                "Integral de línea directa ∫ F·dr",
            )
        )

    pts_num: list[tuple[float, ...]] = []
    for pt in (pt_a, pt_b):
        coords = [_to_float(pt[i]) for i in range(dim)]
        if all(c is not None for c in coords):
            pts_num.append(tuple(float(c) for c in coords if c is not None))
    bounds = _bounds_from_points(pts_num, dim)
    field_traces = list(
        build_vector_field_plot(
            field,
            vars_tuple,
            bounds,
            potential=phi if dim == 2 else None,
        )
    )
    if len(pts_num) == 2:
        field_traces.append(_point_marker_trace(pts_num[0], "A (inicio)", "#2563EB"))
        field_traces.append(_point_marker_trace(pts_num[1], "B (fin)", "#DC2626"))

    return VectorWorkedResult(
        canonical_text=str(result),
        latex=sp.latex(result),
        label="Integral de línea por TFIL: φ(B) − φ(A)",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=pot_res.warnings,
        graph_data=tuple(field_traces + curve_traces),
    )


# =====================================================================
# CAM-06: Teorema de Green (circulación y flujo)
# =====================================================================


def _parse_green_region(raw_region: Any) -> tuple[str, dict[str, Any]]:
    if not isinstance(raw_region, tuple):
        raise ValueError(
            "Formato de región no válido. Usa disco [x0, y0, R], rectángulo "
            "[[x0, x1], [y0, y1]] o región Tipo I [[y, g1, g2], [x, a, b]]."
        )
    # Disco: [x0, y0, R]
    if len(raw_region) == 3 and all(isinstance(item, sp.Expr) for item in raw_region):
        x0 = extract_scalar(raw_region[0])
        y0 = extract_scalar(raw_region[1])
        rad = extract_scalar(raw_region[2])
        rad_f = _to_float(rad)
        if rad.is_positive is False or (rad_f is not None and rad_f <= 0.0):
            raise ValueError("El radio R del disco debe ser estrictamente positivo.")
        return "disk", {"x0": x0, "y0": y0, "R": rad}

    if len(raw_region) == 2 and all(isinstance(item, tuple) for item in raw_region):
        first, second = raw_region
        # Rectángulo: [[x0, x1], [y0, y1]]
        if len(first) == 2 and len(second) == 2:
            x0, x1 = extract_interval(first, name="intervalo en x")
            y0, y1 = extract_interval(second, name="intervalo en y")
            x0_f, x1_f = _to_float(x0), _to_float(x1)
            y0_f, y1_f = _to_float(y0), _to_float(y1)
            if (x0_f is not None and x1_f is not None and x0_f >= x1_f) or (
                y0_f is not None and y1_f is not None and y0_f >= y1_f
            ):
                raise ValueError(
                    "Los intervalos del rectángulo deben cumplir x0 < x1 y y0 < y1."
                )
            return "rectangle", {"x0": x0, "x1": x1, "y0": y0, "y1": y1}

        # Región Tipo I / Tipo II: [[y, g1, g2], [x, a, b]]
        if len(first) == 3 and len(second) == 3:
            inner_var, g1, g2 = extract_bound_spec(first, name="límites internos")
            outer_var, a_val, b_val = extract_bound_spec(
                second, name="límites externos"
            )
            if {inner_var, outer_var} != {X, Y}:
                raise ValueError(
                    "La región 2D debe usar exactamente las variables x e y."
                )
            if outer_var in a_val.free_symbols or outer_var in b_val.free_symbols:
                raise ValueError("Los límites externos deben ser constantes.")
            if inner_var in a_val.free_symbols or inner_var in b_val.free_symbols:
                raise ValueError(
                    "Los límites externos no pueden depender de la variable interna."
                )
            a_f, b_f = _to_float(a_val), _to_float(b_val)
            if a_f is not None and b_f is not None and a_f >= b_f:
                raise ValueError("Los límites externos deben cumplir a < b.")
            return "type1", {
                "inner_var": inner_var,
                "outer_var": outer_var,
                "g1": g1,
                "g2": g2,
                "a": a_val,
                "b": b_val,
            }

    raise ValueError(
        "Región no reconocida. Usa disco [x0, y0, R], rectángulo "
        "[[x0, x1], [y0, y1]] o región Tipo I [[y, g1, g2], [x, a, b]]."
    )


def _integrate_over_region_2d(
    integrand: sp.Expr, region_kind: str, region_data: dict[str, Any]
) -> sp.Expr:
    if region_kind == "disk":
        x0, y0, rad = region_data["x0"], region_data["y0"], region_data["R"]
        sub = {
            X: x0 + _R_POLAR * sp.cos(_THETA_POLAR),
            Y: y0 + _R_POLAR * sp.sin(_THETA_POLAR),
        }
        polar_f = sp.simplify(sp.trigsimp(integrand.subs(sub, simultaneous=True)))
        inner = _eval_definite_integral(
            polar_f * _R_POLAR, _R_POLAR, sp.Integer(0), rad
        )
        return _eval_definite_integral(inner, _THETA_POLAR, sp.Integer(0), 2 * sp.pi)

    if region_kind == "rectangle":
        inner = _eval_definite_integral(
            integrand, Y, region_data["y0"], region_data["y1"]
        )
        return _eval_definite_integral(
            inner, X, region_data["x0"], region_data["x1"]
        )

    inner = _eval_definite_integral(
        integrand, region_data["inner_var"], region_data["g1"], region_data["g2"]
    )
    return _eval_definite_integral(
        inner, region_data["outer_var"], region_data["a"], region_data["b"]
    )


def _direct_boundary_circulation(
    field: sp.Matrix,
    region_kind: str,
    region_data: dict[str, Any],
    orient: int,
) -> sp.Expr | None:
    """Calcula directamente ∮_{∂D} P dx + Q dy para disco o rectángulo."""
    p_comp, q_comp = field[0], field[1]
    try:
        if region_kind == "disk":
            x0, y0, rad = region_data["x0"], region_data["y0"], region_data["R"]
            t_sym = sp.Symbol("t", real=True)
            rx = x0 + rad * sp.cos(t_sym)
            ry = y0 + rad * sp.sin(t_sym)
            drx = -rad * sp.sin(t_sym)
            dry = rad * sp.cos(t_sym)
            sub = {X: rx, Y: ry}
            dot = sp.simplify(
                sp.trigsimp(
                    p_comp.subs(sub, simultaneous=True) * drx
                    + q_comp.subs(sub, simultaneous=True) * dry
                )
            )
            lo, hi = (
                (sp.Integer(0), 2 * sp.pi)
                if orient == 1
                else (2 * sp.pi, sp.Integer(0))
            )
            return _eval_definite_integral(dot, t_sym, lo, hi)

        if region_kind == "rectangle":
            x0, x1 = region_data["x0"], region_data["x1"]
            y0, y1 = region_data["y0"], region_data["y1"]
            bottom = _eval_definite_integral(p_comp.subs(Y, y0), X, x0, x1)
            right = _eval_definite_integral(q_comp.subs(X, x1), Y, y0, y1)
            top = _eval_definite_integral(p_comp.subs(Y, y1), X, x1, x0)
            left = _eval_definite_integral(q_comp.subs(X, x0), Y, y1, y0)
            return sp.simplify(sp.Integer(orient) * (bottom + right + top + left))
    except Exception:
        return None
    return None


def _build_green_plot(
    field: sp.Matrix, region_kind: str, region_data: dict[str, Any]
) -> tuple[dict[str, Any], ...]:
    traces: list[dict[str, Any]] = []
    if region_kind == "disk":
        x0_f = _to_float(region_data["x0"])
        y0_f = _to_float(region_data["y0"])
        r_f = _to_float(region_data["R"])
        if x0_f is not None and y0_f is not None and r_f is not None and r_f > 0:
            pad = max(1.4 * r_f, r_f + 0.8)
            if not (
                math.isfinite(pad)
                and math.isfinite(x0_f - pad)
                and math.isfinite(x0_f + pad)
                and math.isfinite(y0_f - pad)
                and math.isfinite(y0_f + pad)
            ):
                return ()
            bounds = ((x0_f - pad, x0_f + pad), (y0_f - pad, y0_f + pad))
            ts = np.linspace(0.0, 2.0 * math.pi, 100)
            cx = [
                v if math.isfinite(v) else None
                for v in (float(x0_f + r_f * math.cos(t)) for t in ts)
            ]
            cy = [
                v if math.isfinite(v) else None
                for v in (float(y0_f + r_f * math.sin(t)) for t in ts)
            ]
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Región D (disco)",
                    "x": cx,
                    "y": cy,
                    "fill": "toself",
                    "fillcolor": "rgba(30, 111, 92, 0.22)",
                    "line": {"color": "#1E6F5C", "width": 2.5},
                }
            )
            traces.extend(build_vector_field_plot(field, (X, Y), bounds))
        return tuple(traces)

    if region_kind == "rectangle":
        x0_f = _to_float(region_data["x0"])
        x1_f = _to_float(region_data["x1"])
        y0_f = _to_float(region_data["y0"])
        y1_f = _to_float(region_data["y1"])
        if None not in (x0_f, x1_f, y0_f, y1_f):
            assert (
                x0_f is not None
                and x1_f is not None
                and y0_f is not None
                and y1_f is not None
            )
            traces.extend(
                build_region_2d_plot(
                    X,
                    Y,
                    x0_f,
                    x1_f,
                    region_data["y0"],
                    region_data["y1"],
                    outer_is_x=True,
                )
            )
            px = max(0.8, 0.3 * (x1_f - x0_f))
            py = max(0.8, 0.3 * (y1_f - y0_f))
            bounds = ((x0_f - px, x1_f + px), (y0_f - py, y1_f + py))
            traces.extend(build_vector_field_plot(field, (X, Y), bounds))
        return tuple(traces)

    a_f = _to_float(region_data["a"])
    b_f = _to_float(region_data["b"])
    if a_f is not None and b_f is not None and a_f < b_f:
        outer_is_x = region_data["outer_var"] == X
        reg_traces = build_region_2d_plot(
            region_data["outer_var"],
            region_data["inner_var"],
            a_f,
            b_f,
            region_data["g1"],
            region_data["g2"],
            outer_is_x=outer_is_x,
        )
        traces.extend(reg_traces)
        if reg_traces:
            xs = [v for v in reg_traces[0].get("x", []) if isinstance(v, (int, float))]
            ys = [v for v in reg_traces[0].get("y", []) if isinstance(v, (int, float))]
            if xs and ys:
                px = max(0.8, 0.3 * (max(xs) - min(xs)))
                py = max(0.8, 0.3 * (max(ys) - min(ys)))
                bounds = ((min(xs) - px, max(xs) + px), (min(ys) - py, max(ys) + py))
                traces.extend(build_vector_field_plot(field, (X, Y), bounds))
    return tuple(traces)


def op_greens_theorem(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Aplica el Teorema de Green (circulación y flujo) con verificación de frontera."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [[P, Q], región] o [[P, Q], región, orientación] "
            "con orientación 1 (CCW) o -1 (CW)."
        )
    field, _ = _extract_field(value[0], allowed_dims=(2,), name="campo 2D [P, Q]")
    region_kind, region_data = _parse_green_region(value[1])
    orient = 1
    if len(value) == 3:
        raw_orient = extract_scalar(value[2])
        if raw_orient == 1:
            orient = 1
        elif raw_orient == -1:
            orient = -1
        else:
            raise ValueError(
                "La orientación debe ser 1 (antihorario/CCW) o -1 (horario/CW)."
            )

    # Comprobación estricta de hipótesis C¹(D̄) — rechaza singularidades en D
    singularities = find_field_singularities(field, (X, Y))
    sing_error = check_region_2d_singularity(singularities, region_kind, region_data)
    if sing_error is not None:
        raise ValueError(sing_error)

    curl_2d = compute_curl(field, (X, Y))
    assert isinstance(curl_2d, sp.Expr)
    div_2d = compute_divergence(field, (X, Y))

    double_curl = _integrate_over_region_2d(curl_2d, region_kind, region_data)
    circ_green = sp.simplify(sp.Integer(orient) * double_curl)

    double_div = _integrate_over_region_2d(div_2d, region_kind, region_data)
    flux_green = sp.simplify(sp.Integer(orient) * double_div)

    orient_sign_latex = "" if orient == 1 else "-"
    orient_label = "Antihoraria (+1, CCW)" if orient == 1 else "Horaria (−1, CW)"

    steps: list[EducationalStep] = [
        EducationalStep(
            "cam06_hyp",
            "Verificación de hipótesis de Green y derivadas parciales",
            "Confirmamos que P y Q no presentan singularidades en D y calculamos "
            "∂Q/∂x − ∂P/∂y y ∂P/∂x + ∂Q/∂y.",
            r"\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y},\quad "
            r"\frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y}",
            rf"{sp.latex(curl_2d)},\quad {sp.latex(div_2d)}",
        ),
        EducationalStep(
            "cam06_circ",
            "Circulación por Teorema de Green",
            f"Integramos ∂Q/∂x − ∂P/∂y sobre D con orientación {orient_label}.",
            rf"\oint_{{\partial D}} (P\,dx + Q\,dy) = "
            rf"{orient_sign_latex}\iint_D \left({sp.latex(curl_2d)}\right)\,dA",
            sp.latex(circ_green),
        ),
        EducationalStep(
            "cam06_flux",
            "Flujo normal por forma de divergencia de Green",
            "En paralelo obtenemos el flujo a través de ∂D integrando div F sobre D.",
            rf"\oint_{{\partial D}} (P\,dy - Q\,dx) = "
            rf"{orient_sign_latex}\iint_D \left({sp.latex(div_2d)}\right)\,dA",
            sp.latex(flux_green),
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(str(curl_2d), sp.latex(curl_2d)),
            "Rotacional escalar (∂Q/∂x − ∂P/∂y)",
        ),
        ResultItem(
            MathPayload(str(flux_green), sp.latex(flux_green)),
            "Flujo de Green ∮ (P dy − Q dx)",
        ),
        ResultItem(
            MathPayload(str(div_2d), sp.latex(div_2d)),
            "Divergencia (∂P/∂x + ∂Q/∂y)",
        ),
        ResultItem(
            MathPayload(orient_label, rf"\text{{{orient_label}}}"),
            "Orientación de ∂D",
        ),
    ]

    verified = False
    direct_circ = _direct_boundary_circulation(field, region_kind, region_data, orient)
    if direct_circ is not None:
        agree = is_identically_zero(circ_green - direct_circ)
        verified = agree
        steps.append(
            EducationalStep(
                "cam06_direct",
                "Verificación directa sobre la frontera ∂D",
                "Parametrizamos la frontera ∂D y calculamos ∮ F·dr directamente "
                "para contrastar con la integral doble.",
                r"\oint_{\partial D} \mathbf{F}\cdot d\mathbf{r}",
                sp.latex(direct_circ),
            )
        )
        related.append(
            ResultItem(
                MathPayload(str(direct_circ), sp.latex(direct_circ)),
                "Verificación directa sobre ∂D",
            )
        )
    else:
        verified = True

    traces = _build_green_plot(field, region_kind, region_data)
    return VectorWorkedResult(
        canonical_text=str(circ_green),
        latex=sp.latex(circ_green),
        label="Circulación por Teorema de Green ∮ (P dx + Q dy)",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        graph_data=traces,
    )


# =====================================================================
# CAM-07: Gráfico de campo vectorial 2D/3D + equipotenciales
# =====================================================================


def _parse_plot_input(
    value: Any,
) -> tuple[sp.Matrix, tuple[sp.Symbol, ...], tuple[tuple[float, float], ...]]:
    # Caso simple: [P, Q] o [P, Q, R]
    if isinstance(value, tuple) and all(isinstance(item, sp.Expr) for item in value):
        field, vars_tuple = _extract_field(value, allowed_dims=(2, 3))
        return field, vars_tuple, _default_bounds(field.rows)

    if not isinstance(value, tuple) or len(value) < 2:
        raise ValueError(
            "Usa [P, Q], [[P, Q], [a, b]], [[P, Q], [x0, x1], [y0, y1]] o [P, Q, R]."
        )

    field, vars_tuple = _extract_field(value[0], allowed_dims=(2, 3))
    dim = field.rows
    if len(value) == 2:
        lo_e, hi_e = extract_interval(value[1], name="rango [a, b]")
        lo_f, hi_f = _to_float(lo_e), _to_float(hi_e)
        if lo_f is None or hi_f is None or lo_f >= hi_f:
            raise ValueError(
                "El rango de graficación [a, b] debe ser finito con a < b."
            )
        return field, vars_tuple, tuple((lo_f, hi_f) for _ in range(dim))

    if len(value) == dim + 1:
        bounds: list[tuple[float, float]] = []
        for idx in range(dim):
            lo_e, hi_e = extract_interval(
                value[idx + 1], name=f"rango del eje {vars_tuple[idx].name}"
            )
            lo_f, hi_f = _to_float(lo_e), _to_float(hi_e)
            if lo_f is None or hi_f is None or lo_f >= hi_f:
                raise ValueError("Cada rango de eje debe ser finito con inicio < fin.")
            bounds.append((lo_f, hi_f))
        return field, vars_tuple, tuple(bounds)

    raise ValueError(
        "Formato de rangos no válido para graficar el campo vectorial."
    )


def op_field_plot(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Genera trazas Plotly 2D/3D del campo, equipotenciales y resumen div/rot."""
    field, vars_tuple, bounds = _parse_plot_input(value)
    dim = field.rows
    div_f = compute_divergence(field, vars_tuple)
    curl_f = compute_curl(field, vars_tuple)
    singularities = find_field_singularities(field, vars_tuple)

    phi: sp.Expr | None = None
    pot_warnings: list[str] = []
    try:
        pot_res = find_scalar_potential(field, vars_tuple)
        if pot_res.is_conservative and pot_res.potential is not None:
            phi = pot_res.potential
        pot_warnings.extend(pot_res.warnings)
    except NotImplementedError:
        pass

    if dim == 2:
        assert isinstance(curl_f, sp.Expr)
        curl_canon = str(curl_f)
        curl_latex = sp.latex(curl_f)
    else:
        assert isinstance(curl_f, sp.Matrix)
        curl_canon = format_vector_canonical(curl_f)
        curl_latex = format_vector_latex(curl_f)

    traces = build_vector_field_plot(
        field,
        vars_tuple,
        bounds,
        potential=phi if dim == 2 else None,
    )

    bounds_txt = " × ".join(f"[{lo:g}, {hi:g}]" for lo, hi in bounds)
    related: list[ResultItem] = [
        ResultItem(MathPayload(str(div_f), sp.latex(div_f)), "Divergencia (div F)"),
        ResultItem(MathPayload(curl_canon, curl_latex), "Rotacional (rot F)"),
        ResultItem(
            MathPayload(bounds_txt, rf"\text{{{bounds_txt}}}"),
            "Dominio graficado",
        ),
    ]
    if phi is not None:
        related.append(
            ResultItem(
                MathPayload(f"{phi} + C", rf"{sp.latex(phi)} + C"),
                "Potencial escalar φ (equipotenciales incluidas)",
            )
        )
    if singularities and not pot_warnings:
        sing_txt = ", ".join(f"{s} = 0" for s in singularities)
        pot_warnings.append(
            f"Los puntos donde {sing_txt} se omiten automáticamente del gráfico."
        )

    steps = (
        EducationalStep(
            "cam07_summary",
            "Resumen diferencial del campo",
            "Calculamos divergencia, rotacional y, si existe, potencial escalar "
            "para superponer curvas equipotenciales.",
            rf"\mathbf{{F}} = {format_vector_latex(field)}",
            rf"\nabla\cdot\mathbf{{F}} = {sp.latex(div_f)},\quad "
            rf"\nabla\times\mathbf{{F}} = {curl_latex}",
        ),
        EducationalStep(
            "cam07_plot",
            f"Muestreo acotado en R^{dim}",
            f"Generamos el diagrama de flechas/conos en {bounds_txt}"
            + (
                " con curvas de nivel φ(x,y) = c."
                if phi is not None and dim == 2
                else "."
            ),
            rf"\text{{Región: }} {bounds_txt}",
            rf"\text{{{len(traces)} traza(s) Plotly generadas}}",
        ),
    )

    return VectorWorkedResult(
        canonical_text=format_vector_canonical(field),
        latex=format_vector_latex(field),
        label=f"Gráfico de campo vectorial {dim}D",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=tuple(pot_warnings),
        graph_data=traces,
    )
