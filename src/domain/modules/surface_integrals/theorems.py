"""Teoremas de Stokes y de Gauss-Divergencia (SUP-05, SUP-06 y SUP-07).

Calcula ambos lados de forma independiente y comprueba su igualdad exacta,
detectando discrepancias de orientación y singularidades interiores.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp

from src.domain.math_types.plot_builders import build_surface_plot
from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_bound_spec,
    extract_interval,
    extract_scalar,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
)
from src.domain.modules.surface_integrals.surfaces import (
    VERIFIED_OK,
    X,
    Y,
    Z,
    build_parametric_surface_traces,
    clean_expr,
    clean_vec,
    extract_orientation,
    safe_double_integral,
    safe_integrate_1d,
    safe_triple_integral,
    to_finite_float,
    validate_param_domain,
)
from src.domain.responses import MathPayload, ResolutionStatus, ResultItem
from src.domain.steps import EducationalStep, StepCoverage


def _curl(field_vec: sp.Matrix) -> sp.Matrix:
    p, q, r = field_vec[0], field_vec[1], field_vec[2]
    return clean_vec(
        sp.Matrix(
            [
                r.diff(Y) - q.diff(Z),
                p.diff(Z) - r.diff(X),
                q.diff(X) - p.diff(Y),
            ]
        )
    )


def _divergence(field_vec: sp.Matrix) -> sp.Expr:
    return clean_expr(
        field_vec[0].diff(X) + field_vec[1].diff(Y) + field_vec[2].diff(Z)
    )


def _require_positive_dim(expr: sp.Expr, name: str) -> list[str]:
    """Valida que un parámetro geométrico (radio o altura) sea > 0."""
    val_f = to_finite_float(expr)
    if val_f is not None:
        if val_f <= 0.0:
            raise ValueError(f"El parámetro {name} debe ser estrictamente positivo.")
        return []
    if expr.is_nonpositive is True:
        raise ValueError(f"El parámetro {name} debe ser estrictamente positivo.")
    return [f"Resultado condicional: válido para {sp.latex(expr)} > 0."]


def _build_boundary_curve_trace(
    c_vec: sp.Matrix,
    t_sym: sp.Symbol,
    t0: sp.Expr,
    t1: sp.Expr,
) -> dict[str, Any] | None:
    """Construye traza 3D explícita de la curva frontera ∂S."""
    if c_vec.free_symbols - {t_sym}:
        return None
    t0_f, t1_f = to_finite_float(t0), to_finite_float(t1)
    if t0_f is None or t1_f is None or abs(t1_f - t0_f) < 1e-12:
        return None
    ts = np.linspace(t0_f, t1_f, 120)
    coords: list[list[float | None]] = []
    for i in range(3):
        fn = sp.lambdify(t_sym, c_vec[i], modules="numpy", docstring_limit=0)
        with np.errstate(all="ignore"):
            raw = np.broadcast_to(np.asarray(fn(ts)), ts.shape)
            if np.iscomplexobj(raw):
                raw = np.where(np.abs(raw.imag) < 1e-8, raw.real, np.nan)
            arr = np.asarray(raw, dtype=float)
        coords.append([float(x) if math.isfinite(x) else None for x in arr])
    return {
        "type": "scatter3d",
        "mode": "lines",
        "name": "Curva frontera ∂S (orientada)",
        "x": coords[0],
        "y": coords[1],
        "z": coords[2],
        "connectgaps": False,
        "line": {"color": "#7C3AED", "width": 6},
    }


def _parse_stokes_input(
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
    sp.Matrix,
    sp.Symbol,
    sp.Expr,
    sp.Expr,
    int,
    list[str],
]:
    """Analiza forma completa o atajo de disco [F, [x0, y0, z0, R], orient?]."""
    if not isinstance(value, tuple):
        raise ValueError(
            "Usa [F, r(u,v), [u, u0, u1], [v, v0, v1], c(t), [t, t0, t1]] "
            "o el atajo de disco [F, [x0, y0, z0, R]]."
        )

    warnings: list[str] = []
    if len(value) in (2, 3):
        field_vec = extract_vector(value[0], allowed_dims=(3,), name="campo F")
        disk_raw = value[1]
        if not isinstance(disk_raw, tuple) or len(disk_raw) != 4:
            raise ValueError(
                "El atajo de disco requiere [F, [x0, y0, z0, R]] "
                "(con orientación opcional 1/-1)."
            )
        x0 = extract_scalar(disk_raw[0])
        y0 = extract_scalar(disk_raw[1])
        z0 = extract_scalar(disk_raw[2])
        radius = extract_scalar(disk_raw[3])
        warnings.extend(_require_positive_dim(radius, "radio R"))
        orient = extract_orientation(value[2]) if len(value) == 3 else 1

        r_sym, t_sym = sp.symbols("r t", real=True)
        r_vec = sp.Matrix(
            [x0 + r_sym * sp.cos(t_sym), y0 + r_sym * sp.sin(t_sym), z0]
        )
        c_vec = sp.Matrix(
            [x0 + radius * sp.cos(t_sym), y0 + radius * sp.sin(t_sym), z0]
        )
        t_lo = sp.Integer(0) if orient == 1 else 2 * sp.pi
        t_hi = 2 * sp.pi if orient == 1 else sp.Integer(0)
        return (
            field_vec,
            r_vec,
            r_sym,
            sp.Integer(0),
            radius,
            t_sym,
            sp.Integer(0),
            2 * sp.pi,
            c_vec,
            t_sym,
            t_lo,
            t_hi,
            orient,
            warnings,
        )

    if len(value) not in (6, 7):
        raise ValueError(
            "Usa [F, r(u,v), [u, u0, u1], [v, v0, v1], c(t), [t, t0, t1]] "
            "(orientación opcional 1/-1) o [F, [x0, y0, z0, R]]."
        )

    field_vec = extract_vector(value[0], allowed_dims=(3,), name="campo F")
    r_vec = extract_vector(value[1], allowed_dims=(3,), name="superficie r(u,v)")
    u, u0, u1 = extract_bound_spec(value[2], name="rango de u")
    v, v0, v1 = extract_bound_spec(value[3], name="rango de v")
    if u == v:
        raise ValueError("Los dos parámetros de la superficie deben ser distintos.")
    validate_param_domain(u, u0, u1)
    validate_param_domain(v, v0, v1)

    c_vec = extract_vector(value[4], allowed_dims=(3,), name="frontera c(t)")
    t_sym, t0, t1 = extract_bound_spec(value[5], name="rango de t")
    if exact_zero_check(t1 - t0) is True:
        raise ValueError("El intervalo de la curva frontera ∂S es degenerado.")
    orient = extract_orientation(value[6]) if len(value) == 7 else 1

    return (
        field_vec,
        r_vec,
        u,
        u0,
        u1,
        v,
        v0,
        v1,
        c_vec,
        t_sym,
        t0,
        t1,
        orient,
        warnings,
    )


def op_stokes_theorem(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Teorema de Stokes: ∬_S (∇ × F) · dS = ∮_{∂S} F · dr (SUP-05 + SUP-07)."""
    (
        field_vec,
        r_vec,
        u,
        u0,
        u1,
        v,
        v0,
        v1,
        c_vec,
        t_sym,
        t0,
        t1,
        orient,
        warnings,
    ) = _parse_stokes_input(value)

    # Verificar que la frontera c(t) es cerrada: c(t0) == c(t1).
    c_start = clean_vec(c_vec.subs(t_sym, t0))
    c_end = clean_vec(c_vec.subs(t_sym, t1))
    closure_diff = clean_vec(c_end - c_start)
    if exact_zero_check(closure_diff.dot(closure_diff)) is False:
        raise ValueError(
            "La curva frontera ∂S debe ser cerrada (c(t₀) = c(t₁)) para "
            "aplicar el teorema de Stokes."
        )

    # Lado 1: Flujo superficial del rotacional ∬_S (∇ × F) · (orient * r_u × r_v) du dv
    curl_f = _curl(field_vec)
    r_u = clean_vec(r_vec.diff(u))
    r_v = clean_vec(r_vec.diff(v))
    natural_n = clean_vec(r_u.cross(r_v))
    if exact_zero_check(natural_n.dot(natural_n)) is True:
        raise ValueError(
            "La superficie es singular (r_u × r_v = 0 en todo el dominio)."
        )
    normal = clean_vec(sp.Integer(orient) * natural_n)
    curl_sub = clean_vec(
        curl_f.subs({X: r_vec[0], Y: r_vec[1], Z: r_vec[2]}, simultaneous=True)
    )
    surf_integrand = clean_expr(curl_sub.dot(normal))
    side1, ok1 = safe_double_integral(surf_integrand, u, u0, u1, v, v0, v1)

    # Lado 2: Circulación en la frontera ∮_{∂S} F(c(t)) · c'(t) dt
    c_prime = clean_vec(c_vec.diff(t_sym))
    f_on_c = clean_vec(
        field_vec.subs({X: c_vec[0], Y: c_vec[1], Z: c_vec[2]}, simultaneous=True)
    )
    line_integrand = clean_expr(f_on_c.dot(c_prime))
    side2, ok2 = safe_integrate_1d(line_integrand, t_sym, t0, t1)

    traces = list(
        build_parametric_surface_traces(
            r_vec,
            u,
            u0,
            u1,
            v,
            v0,
            v1,
            normal_sign=orient,
            field_vec=curl_f,
        )
    )
    b_trace = _build_boundary_curve_trace(c_vec, t_sym, t0, t1)
    if b_trace is not None:
        traces.append(b_trace)

    steps: list[EducationalStep] = [
        EducationalStep(
            "stokes_curl",
            "Rotacional del campo ∇ × F",
            "Calculamos el rotacional de F = (P, Q, R) en coordenadas cartesianas.",
            r"\nabla \times \mathbf{F} = (R_y - Q_z,\; P_z - R_x,\; Q_x - P_y)",
            format_vector_latex(curl_f),
        ),
        EducationalStep(
            "stokes_surface_side",
            "Lado 1 · Flujo del rotacional sobre S",
            "Evaluamos ∬_S (∇ × F) · N du dv con la normal orientada N.",
            rf"\iint_S (\nabla \times \mathbf{{F}}) \cdot \mathbf{{N}}\,d{u.name}"
            rf"\,d{v.name},\quad \text{{integrando}} = {sp.latex(surf_integrand)}",
            sp.latex(side1),
        ),
        EducationalStep(
            "stokes_line_side",
            "Lado 2 · Circulación en la frontera ∂S",
            "Evaluamos independientemente ∮_{∂S} F(c(t)) · c'(t) dt.",
            rf"\int_{{{sp.latex(t0)}}}^{{{sp.latex(t1)}}} "
            rf"{sp.latex(line_integrand)}\,d{t_sym.name}",
            sp.latex(side2),
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(format_vector_canonical(curl_f), format_vector_latex(curl_f)),
            "Rotacional ∇ × F",
        ),
        ResultItem(
            MathPayload(str(side1), sp.latex(side1)),
            "Lado 1: Flujo ∬_S (∇ × F) · dS",
        ),
        ResultItem(
            MathPayload(str(side2), sp.latex(side2)),
            "Lado 2: Circulación ∮_{∂S} F · dr",
        ),
    ]

    if not (ok1 and ok2):
        warnings.append(
            "Al menos uno de los lados del teorema de Stokes no tiene forma "
            "cerrada simbólica."
        )
        return VectorWorkedResult(
            canonical_text=str(side1 if ok1 else side2),
            latex=sp.latex(side1 if ok1 else side2),
            label="Teorema de Stokes",
            steps=tuple(steps),
            related=tuple(related),
            verification=None,
            warnings=tuple(warnings),
            coverage=StepCoverage.PARTIAL,
            status=ResolutionStatus.UNEVALUATED,
            graph_data=tuple(traces),
        )

    diff_check = exact_zero_check(side1 - side2)
    sum_check = exact_zero_check(side1 + side2)
    verification: str | None
    if diff_check is True:
        comparison_txt = "Igualdad exacta verificada: ∬_S (∇×F)·dS = ∮_{∂S} F·dr"
        comparison_tex = (
            r"\iint_S (\nabla\times\mathbf{F})\cdot d\mathbf{S} = "
            r"\oint_{\partial S} \mathbf{F}\cdot d\mathbf{r}"
        )
        verification = VERIFIED_OK
    elif sum_check is True and exact_zero_check(side1) is False:
        comparison_txt = (
            "Discrepancia de orientación: los lados tienen signos opuestos"
        )
        comparison_tex = (
            r"\iint_S (\nabla\times\mathbf{F})\cdot d\mathbf{S} = "
            r"-\oint_{\partial S} \mathbf{F}\cdot d\mathbf{r}"
        )
        warnings.append(
            "Discrepancia de orientación detectada: la frontera ∂S está "
            "orientada en sentido opuesto a la regla de la mano derecha "
            "inducida por la normal n̂ de S (los lados difieren en signo)."
        )
        verification = (
            "Advertencia: orientación opuesta entre S y ∂S (signos contrarios)."
        )
    else:
        comparison_txt = "Los dos lados no coinciden simbólicamente"
        comparison_tex = (
            r"\iint_S (\nabla\times\mathbf{F})\cdot d\mathbf{S} \neq "
            r"\oint_{\partial S} \mathbf{F}\cdot d\mathbf{r}"
        )
        warnings.append(
            "Los lados de Stokes no coincidieron exactamente; comprueba que ∂S "
            "sea realmente la frontera de S y que F sea C¹ en S."
        )
        verification = None

    related.append(
        ResultItem(
            MathPayload(comparison_txt, comparison_tex),
            "Verificación de Stokes",
        )
    )
    approx = numeric_approx_text(side1)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )

    return VectorWorkedResult(
        canonical_text=str(side1),
        latex=sp.latex(side1),
        label="Teorema de Stokes (∬_S (∇×F)·dS = ∮_{∂S} F·dr)",
        steps=tuple(steps),
        related=tuple(related),
        verification=verification,
        warnings=tuple(warnings),
        graph_data=tuple(traces),
    )


def _point_inside_solid(
    pt: tuple[float, float, float],
    shape: str,
    params: tuple[float, ...],
) -> bool:
    px, py, pz = pt
    eps = 1e-9
    if shape == "sphere":
        r = params[0]
        return px * px + py * py + pz * pz <= (r + eps) ** 2
    if shape == "cylinder":
        r, h = params
        return (px * px + py * py <= (r + eps) ** 2) and (-eps <= pz <= h + eps)
    x0, x1, y0, y1, z0, z1 = params
    return (
        x0 - eps <= px <= x1 + eps
        and y0 - eps <= py <= y1 + eps
        and z0 - eps <= pz <= z1 + eps
    )


def _check_field_singularities_in_solid(
    field_vec: sp.Matrix,
    shape: str,
    numeric_params: tuple[float, ...] | None,
) -> None:
    """Detecta singularidades de F dentro del sólido W (denominadores/log)."""
    singular_exprs: list[sp.Expr] = []
    log_args: list[sp.Expr] = []

    for comp in field_vec:
        together = sp.together(comp)
        _, denom = sp.fraction(together)
        if denom != 1 and denom.free_symbols:
            singular_exprs.append(denom)
        for pow_node in comp.atoms(sp.Pow):
            exp = pow_node.exp
            exp_f = to_finite_float(exp)
            if exp_f is not None and exp_f < 0 and pow_node.base.free_symbols:
                singular_exprs.append(pow_node.base)
        for log_node in comp.atoms(sp.log):
            if log_node.args[0].free_symbols:
                log_args.append(log_node.args[0])

    if not singular_exprs and not log_args:
        return

    # Puntos de prueba representativos en el sólido (incluyendo origen si aplica).
    test_points: list[tuple[float, float, float]] = []
    if numeric_params is not None:
        if shape == "sphere":
            r = numeric_params[0]
            test_points = [
                (0.0, 0.0, 0.0),
                (r * 0.5, 0.0, 0.0),
                (0.0, r * 0.5, 0.0),
                (0.0, 0.0, r * 0.5),
            ]
        elif shape == "cylinder":
            r, h = numeric_params
            test_points = [
                (0.0, 0.0, 0.0),
                (0.0, 0.0, h * 0.5),
                (0.0, 0.0, h),
                (r * 0.5, 0.0, h * 0.5),
                (0.0, r * 0.5, h * 0.5),
            ]
        else:
            x0, x1, y0, y1, z0, z1 = numeric_params
            xm, ym, zm = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
            test_points = [(xm, ym, zm)]
            if _point_inside_solid((0.0, 0.0, 0.0), shape, numeric_params):
                test_points.append((0.0, 0.0, 0.0))
            if x0 <= 0.0 <= x1:
                test_points.append((0.0, ym, zm))
            if y0 <= 0.0 <= y1:
                test_points.append((xm, 0.0, zm))
            if z0 <= 0.0 <= z1:
                test_points.append((xm, ym, 0.0))
    else:
        # Caso simbólico: esfera y cilindro siempre contienen el origen (0,0,0)
        # y el eje z en el interior/frontera.
        if shape in ("sphere", "cylinder"):
            test_points = [(0.0, 0.0, 0.0)]

    for pt in test_points:
        sub = {X: sp.Float(pt[0]), Y: sp.Float(pt[1]), Z: sp.Float(pt[2])}
        for denom in singular_exprs:
            if denom.free_symbols - {X, Y, Z}:
                continue
            val = to_finite_float(denom.subs(sub, simultaneous=True))
            if val is not None and abs(val) < 1e-11:
                raise ValueError(
                    "El campo vectorial F presenta una singularidad dentro del "
                    "sólido W; no se cumplen las hipótesis del teorema de Gauss."
                )
        for arg in log_args:
            if arg.free_symbols - {X, Y, Z}:
                continue
            val = to_finite_float(arg.subs(sub, simultaneous=True))
            if val is not None and val <= 1e-11:
                raise ValueError(
                    "El campo vectorial F presenta una singularidad logarítmica "
                    "dentro del sólido W; no aplica el teorema de Gauss."
                )

    # Comprobar también polos univariantes en caja o esfera/cilindro numérico.
    if numeric_params is not None:
        if shape == "sphere":
            r = numeric_params[0]
            bounds_map = {X: (-r, r), Y: (-r, r), Z: (-r, r)}
        elif shape == "cylinder":
            r, h = numeric_params
            bounds_map = {X: (-r, r), Y: (-r, r), Z: (0.0, h)}
        else:
            x0, x1, y0, y1, z0, z1 = numeric_params
            bounds_map = {X: (x0, x1), Y: (y0, y1), Z: (z0, z1)}
        for denom in singular_exprs:
            free = denom.free_symbols
            if len(free) == 1:
                var = next(iter(free))
                if var in bounds_map:
                    lo_v, hi_v = bounds_map[var]
                    try:
                        roots = sp.solveset(denom, var, sp.Interval(lo_v, hi_v))
                    except Exception:
                        roots = sp.EmptySet
                    if roots is not sp.EmptySet:
                        raise ValueError(
                            f"El campo vectorial F tiene una singularidad en "
                            f"{var.name} dentro del sólido W; no aplica el "
                            "teorema de Gauss."
                        )


def _retag_traces(
    traces: tuple[dict[str, Any], ...],
    prefix: str,
    *,
    keep_scale: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for trace in traces:
        cloned = dict(trace)
        cloned["name"] = f"{prefix} · {trace.get('name', '')}".strip(" ·")
        if cloned.get("type") == "surface" and not keep_scale:
            cloned["showscale"] = False
        out.append(cloned)
    return out


def _gauss_sphere(
    field_vec: sp.Matrix,
    div_f: sp.Expr,
    radius: sp.Expr,
    orient: int,
) -> tuple[
    sp.Expr,
    bool,
    sp.Expr,
    bool,
    list[ResultItem],
    tuple[dict[str, Any], ...],
]:
    rho, phi, theta = sp.symbols("r p t", real=True)
    # Lado 1: ∭_W (∇·F) ρ² sin(φ) dρ dφ dθ
    x_s = rho * sp.sin(phi) * sp.cos(theta)
    y_s = rho * sp.sin(phi) * sp.sin(theta)
    z_s = rho * sp.cos(phi)
    div_sph = clean_expr(
        div_f.subs({X: x_s, Y: y_s, Z: z_s}, simultaneous=True)
        * rho**2
        * sp.sin(phi)
    )
    vol_val, ok_vol = safe_triple_integral(
        div_sph,
        (rho, sp.Integer(0), radius),
        (phi, sp.Integer(0), sp.pi),
        (theta, sp.Integer(0), 2 * sp.pi),
    )

    # Lado 2: Flujo directo en esfera ρ = R
    r_vec = sp.Matrix(
        [
            radius * sp.sin(phi) * sp.cos(theta),
            radius * sp.sin(phi) * sp.sin(theta),
            radius * sp.cos(phi),
        ]
    )
    normal = clean_vec(sp.Integer(orient) * r_vec.diff(phi).cross(r_vec.diff(theta)))
    f_surf = clean_vec(
        field_vec.subs({X: r_vec[0], Y: r_vec[1], Z: r_vec[2]}, simultaneous=True)
    )
    flux_int = clean_expr(f_surf.dot(normal))
    surf_val, ok_surf = safe_double_integral(
        flux_int, phi, sp.Integer(0), sp.pi, theta, sp.Integer(0), 2 * sp.pi
    )

    traces: tuple[dict[str, Any], ...] = ()
    r_f = to_finite_float(radius)
    if r_f is not None and r_f > 0.0:
        active_f = None if (field_vec.free_symbols - {X, Y, Z}) else field_vec
        traces = build_surface_plot(
            r_vec,
            phi,
            theta,
            (0.0, math.pi),
            (0.0, 2.0 * math.pi),
            normal_sign=orient,
            field_vec=active_f,
            xyz=(X, Y, Z) if active_f is not None else None,
            grid_n=24,
        )

    face_items = [
        ResultItem(
            MathPayload(str(surf_val), sp.latex(surf_val)),
            "Flujo sobre la frontera esférica",
        )
    ]
    return vol_val, ok_vol, surf_val, ok_surf, face_items, traces


def _gauss_cylinder(
    field_vec: sp.Matrix,
    div_f: sp.Expr,
    radius: sp.Expr,
    height: sp.Expr,
    orient: int,
) -> tuple[
    sp.Expr,
    bool,
    sp.Expr,
    bool,
    list[ResultItem],
    tuple[dict[str, Any], ...],
]:
    r_sym, t_sym, z_sym = sp.symbols("r t z", real=True)
    # Lado 1: ∭_W (∇·F) r dz dt dr
    div_cyl = clean_expr(
        div_f.subs(
            {X: r_sym * sp.cos(t_sym), Y: r_sym * sp.sin(t_sym), Z: z_sym},
            simultaneous=True,
        )
        * r_sym
    )
    vol_val, ok_vol = safe_triple_integral(
        div_cyl,
        (z_sym, sp.Integer(0), height),
        (t_sym, sp.Integer(0), 2 * sp.pi),
        (r_sym, sp.Integer(0), radius),
    )

    # Lado 2: Flujo directo = cara lateral + tapa superior + tapa inferior
    r_lat = sp.Matrix([radius * sp.cos(t_sym), radius * sp.sin(t_sym), z_sym])
    n_lat = clean_vec(sp.Integer(orient) * r_lat.diff(t_sym).cross(r_lat.diff(z_sym)))
    f_lat = clean_vec(
        field_vec.subs({X: r_lat[0], Y: r_lat[1], Z: r_lat[2]}, simultaneous=True)
    )
    flux_lat, ok_lat = safe_double_integral(
        clean_expr(f_lat.dot(n_lat)),
        t_sym,
        sp.Integer(0),
        2 * sp.pi,
        z_sym,
        sp.Integer(0),
        height,
    )

    r_top = sp.Matrix([r_sym * sp.cos(t_sym), r_sym * sp.sin(t_sym), height])
    n_top = clean_vec(sp.Integer(orient) * r_top.diff(r_sym).cross(r_top.diff(t_sym)))
    f_top = clean_vec(
        field_vec.subs({X: r_top[0], Y: r_top[1], Z: r_top[2]}, simultaneous=True)
    )
    flux_top, ok_top = safe_double_integral(
        clean_expr(f_top.dot(n_top)),
        r_sym,
        sp.Integer(0),
        radius,
        t_sym,
        sp.Integer(0),
        2 * sp.pi,
    )

    r_bot = sp.Matrix([r_sym * sp.cos(t_sym), r_sym * sp.sin(t_sym), sp.Integer(0)])
    n_bot = clean_vec(
        sp.Integer(-orient) * r_bot.diff(r_sym).cross(r_bot.diff(t_sym))
    )
    f_bot = clean_vec(
        field_vec.subs({X: r_bot[0], Y: r_bot[1], Z: r_bot[2]}, simultaneous=True)
    )
    flux_bot, ok_bot = safe_double_integral(
        clean_expr(f_bot.dot(n_bot)),
        r_sym,
        sp.Integer(0),
        radius,
        t_sym,
        sp.Integer(0),
        2 * sp.pi,
    )

    ok_surf = ok_lat and ok_top and ok_bot
    surf_val = (
        clean_expr(flux_lat + flux_top + flux_bot)
        if ok_surf
        else flux_lat + flux_top + flux_bot
    )

    traces: list[dict[str, Any]] = []
    r_f, h_f = to_finite_float(radius), to_finite_float(height)
    if r_f is not None and h_f is not None and r_f > 0.0 and h_f > 0.0:
        active_f = None if (field_vec.free_symbols - {X, Y, Z}) else field_vec
        xyz_arg = (X, Y, Z) if active_f is not None else None
        traces.extend(
            _retag_traces(
                build_surface_plot(
                    r_lat,
                    t_sym,
                    z_sym,
                    (0.0, 2.0 * math.pi),
                    (0.0, h_f),
                    normal_sign=orient,
                    field_vec=active_f,
                    xyz=xyz_arg,
                    grid_n=20,
                ),
                "Lateral",
                keep_scale=True,
            )
        )
        traces.extend(
            _retag_traces(
                build_surface_plot(
                    r_top,
                    r_sym,
                    t_sym,
                    (0.0, r_f),
                    (0.0, 2.0 * math.pi),
                    normal_sign=orient,
                    field_vec=active_f,
                    xyz=xyz_arg,
                    grid_n=16,
                ),
                "Tapa superior",
                keep_scale=False,
            )
        )
        traces.extend(
            _retag_traces(
                build_surface_plot(
                    r_bot,
                    r_sym,
                    t_sym,
                    (0.0, r_f),
                    (0.0, 2.0 * math.pi),
                    normal_sign=-orient,
                    field_vec=active_f,
                    xyz=xyz_arg,
                    grid_n=16,
                ),
                "Base inferior",
                keep_scale=False,
            )
        )

    face_items = [
        ResultItem(MathPayload(str(flux_lat), sp.latex(flux_lat)), "Flujo lateral"),
        ResultItem(
            MathPayload(str(flux_top), sp.latex(flux_top)), "Flujo tapa superior"
        ),
        ResultItem(
            MathPayload(str(flux_bot), sp.latex(flux_bot)), "Flujo base inferior"
        ),
    ]
    return vol_val, ok_vol, surf_val, ok_surf, face_items, tuple(traces)


def _gauss_box(
    field_vec: sp.Matrix,
    div_f: sp.Expr,
    x_int: tuple[sp.Expr, sp.Expr],
    y_int: tuple[sp.Expr, sp.Expr],
    z_int: tuple[sp.Expr, sp.Expr],
    orient: int,
) -> tuple[
    sp.Expr,
    bool,
    sp.Expr,
    bool,
    list[ResultItem],
    tuple[dict[str, Any], ...],
]:
    x0, x1 = x_int
    y0, y1 = y_int
    z0, z1 = z_int

    vol_val, ok_vol = safe_triple_integral(
        div_f, (Z, z0, z1), (Y, y0, y1), (X, x0, x1)
    )

    s = sp.Integer(orient)
    face_specs = [
        ("Cara x = x₁ (+i)", s * field_vec[0].subs(X, x1), Y, y0, y1, Z, z0, z1),
        ("Cara x = x₀ (-i)", -s * field_vec[0].subs(X, x0), Y, y0, y1, Z, z0, z1),
        ("Cara y = y₁ (+j)", s * field_vec[1].subs(Y, y1), X, x0, x1, Z, z0, z1),
        ("Cara y = y₀ (-j)", -s * field_vec[1].subs(Y, y0), X, x0, x1, Z, z0, z1),
        ("Cara z = z₁ (+k)", s * field_vec[2].subs(Z, z1), X, x0, x1, Y, y0, y1),
        ("Cara z = z₀ (-k)", -s * field_vec[2].subs(Z, z0), X, x0, x1, Y, y0, y1),
    ]

    flux_parts: list[sp.Expr] = []
    face_items: list[ResultItem] = []
    ok_surf = True
    for fname, integrand, u, u0, u1, v, v0, v1 in face_specs:
        f_val, ok_f = safe_double_integral(clean_expr(integrand), u, u0, u1, v, v0, v1)
        ok_surf = ok_surf and ok_f
        flux_parts.append(f_val)
        face_items.append(ResultItem(MathPayload(str(f_val), sp.latex(f_val)), fname))

    surf_val = clean_expr(sum(flux_parts, sp.Integer(0))) if ok_surf else sum(
        flux_parts, sp.Integer(0)
    )

    traces: list[dict[str, Any]] = []
    nums = [to_finite_float(val) for val in (x0, x1, y0, y1, z0, z1)]
    if all(n is not None for n in nums):
        x0f, x1f, y0f, y1f, z0f, z1f = (
            float(nums[0]),  # type: ignore[arg-type]
            float(nums[1]),  # type: ignore[arg-type]
            float(nums[2]),  # type: ignore[arg-type]
            float(nums[3]),  # type: ignore[arg-type]
            float(nums[4]),  # type: ignore[arg-type]
            float(nums[5]),  # type: ignore[arg-type]
        )
        active_f = None if (field_vec.free_symbols - {X, Y, Z}) else field_vec
        xyz_arg = (X, Y, Z) if active_f is not None else None
        # Caras orientadas: r_u × r_v coincide con normal exterior de cada cara.
        plot_faces = [
            ("x₁", sp.Matrix([x1, Y, Z]), Y, Z, (y0f, y1f), (z0f, z1f), orient),
            ("x₀", sp.Matrix([x0, Y, Z]), Y, Z, (y0f, y1f), (z0f, z1f), -orient),
            ("y₁", sp.Matrix([X, y1, Z]), X, Z, (x0f, x1f), (z0f, z1f), -orient),
            ("y₀", sp.Matrix([X, y0, Z]), X, Z, (x0f, x1f), (z0f, z1f), orient),
            ("z₁", sp.Matrix([X, Y, z1]), X, Y, (x0f, x1f), (y0f, y1f), orient),
            ("z₀", sp.Matrix([X, Y, z0]), X, Y, (x0f, x1f), (y0f, y1f), -orient),
        ]
        for idx, (tag, r_face, u, v, ur, vr, nsign) in enumerate(plot_faces):
            traces.extend(
                _retag_traces(
                    build_surface_plot(
                        r_face,
                        u,
                        v,
                        ur,
                        vr,
                        normal_sign=nsign,
                        field_vec=active_f,
                        xyz=xyz_arg,
                        grid_n=12,
                    ),
                    f"Cara {tag}",
                    keep_scale=(idx == 0),
                )
            )

    return vol_val, ok_vol, surf_val, ok_surf, face_items, tuple(traces)


def op_gauss_divergence(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Teorema de Gauss / Divergencia: ∬_{∂W} F·dS = ∭_W (∇·F) dV (SUP-06/07)."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [F, [R]] (esfera), [F, [R, H]] (cilindro) o "
            "[F, [[x0, x1], [y0, y1], [z0, z1]]] (caja), con orientación "
            "opcional 1 (exterior) o -1 (interior)."
        )

    field_vec = extract_vector(value[0], allowed_dims=(3,), name="campo vectorial F")
    solid_raw = value[1]
    if not isinstance(solid_raw, tuple) or len(solid_raw) not in (1, 2, 3):
        raise ValueError(
            "El sólido W debe ser [R] (esfera), [R, H] (cilindro) o "
            "[[x0, x1], [y0, y1], [z0, z1]] (caja)."
        )
    orient = extract_orientation(value[2]) if len(value) == 3 else 1

    warnings: list[str] = []
    if orient == -1:
        warnings.append(
            "El teorema de la divergencia de Gauss asume orientación exterior "
            "(+1). Con orientación interior (-1), el flujo superficial cambia "
            "de signo: ∬_{∂W} F·(-n̂) dS = -∭_W (∇·F) dV."
        )

    div_f = _divergence(field_vec)

    if len(solid_raw) == 1:
        radius = extract_scalar(solid_raw[0])
        warnings.extend(_require_positive_dim(radius, "radio R"))
        r_f = to_finite_float(radius)
        _check_field_singularities_in_solid(
            field_vec, "sphere", (r_f,) if r_f is not None else None
        )
        solid_desc = f"Esfera x² + y² + z² ≤ ({radius})²"
        vol_val, ok_vol, surf_val, ok_surf, face_items, traces = _gauss_sphere(
            field_vec, div_f, radius, orient
        )
    elif len(solid_raw) == 2:
        radius = extract_scalar(solid_raw[0])
        height = extract_scalar(solid_raw[1])
        warnings.extend(_require_positive_dim(radius, "radio R"))
        warnings.extend(_require_positive_dim(height, "altura H"))
        r_f, h_f = to_finite_float(radius), to_finite_float(height)
        num_p = (r_f, h_f) if (r_f is not None and h_f is not None) else None
        _check_field_singularities_in_solid(field_vec, "cylinder", num_p)
        solid_desc = f"Cilindro x² + y² ≤ ({radius})², 0 ≤ z ≤ {height}"
        vol_val, ok_vol, surf_val, ok_surf, face_items, traces = _gauss_cylinder(
            field_vec, div_f, radius, height, orient
        )
    else:
        x_int = extract_interval(solid_raw[0], name="intervalo en x")
        y_int = extract_interval(solid_raw[1], name="intervalo en y")
        z_int = extract_interval(solid_raw[2], name="intervalo en z")
        for b_expr in (*x_int, *y_int, *z_int):
            if b_expr.free_symbols & {X, Y, Z}:
                raise ValueError(
                    "Los límites de la caja en el Teorema de Gauss deben ser "
                    "constantes independientes de x, y, z."
                )
        validate_param_domain(X, x_int[0], x_int[1])
        validate_param_domain(Y, y_int[0], y_int[1])
        validate_param_domain(Z, z_int[0], z_int[1])
        nums = [to_finite_float(c) for c in (*x_int, *y_int, *z_int)]
        num_box = (
            tuple(float(n) for n in nums)  # type: ignore[arg-type]
            if all(n is not None for n in nums)
            else None
        )
        _check_field_singularities_in_solid(field_vec, "box", num_box)
        solid_desc = (
            f"Caja [{x_int[0]}, {x_int[1]}] × [{y_int[0]}, {y_int[1]}] "
            f"× [{z_int[0]}, {z_int[1]}]"
        )
        vol_val, ok_vol, surf_val, ok_surf, face_items, traces = _gauss_box(
            field_vec, div_f, x_int, y_int, z_int, orient
        )

    steps = (
        EducationalStep(
            "gauss_div",
            "Divergencia del campo ∇ · F",
            f"Calculamos ∇ · F sobre el sólido {solid_desc}.",
            r"\nabla \cdot \mathbf{F} = \frac{\partial P}{\partial x} + "
            r"\frac{\partial Q}{\partial y} + \frac{\partial R}{\partial z}",
            sp.latex(div_f),
        ),
        EducationalStep(
            "gauss_vol_side",
            "Lado 1 · Integral triple de volumen ∭_W (∇ · F) dV",
            "Integramos la divergencia en el volumen W usando coordenadas "
            "adaptadas a la geometría del sólido.",
            r"\iiint_W (\nabla \cdot \mathbf{F})\,dV",
            sp.latex(vol_val),
        ),
        EducationalStep(
            "gauss_surf_side",
            "Lado 2 · Flujo superficial directo sobre ∂W",
            "Sumamos de forma independiente el flujo a través de todas las "
            "caras que forman la frontera cerrada ∂W.",
            r"\iint_{\partial W} \mathbf{F} \cdot d\mathbf{S}",
            sp.latex(surf_val),
        ),
    )

    related: list[ResultItem] = [
        ResultItem(MathPayload(str(div_f), sp.latex(div_f)), "Divergencia ∇ · F"),
        ResultItem(
            MathPayload(str(vol_val), sp.latex(vol_val)),
            "Lado 1: Integral de volumen ∭_W (∇ · F) dV",
        ),
        ResultItem(
            MathPayload(str(surf_val), sp.latex(surf_val)),
            "Lado 2: Flujo cerrado ∬_{∂W} F · dS",
        ),
        *face_items,
    ]

    if not (ok_vol and ok_surf):
        warnings.append(
            "Al menos uno de los lados del teorema de Gauss no posee forma "
            "simbólica cerrada."
        )
        return VectorWorkedResult(
            canonical_text=str(surf_val if ok_surf else vol_val),
            latex=sp.latex(surf_val if ok_surf else vol_val),
            label="Teorema de Gauss / Divergencia",
            steps=steps,
            related=tuple(related),
            verification=None,
            warnings=tuple(warnings),
            coverage=StepCoverage.PARTIAL,
            status=ResolutionStatus.UNEVALUATED,
            graph_data=traces,
        )

    expected_surf = sp.Integer(orient) * vol_val
    match = exact_zero_check(surf_val - expected_surf) is True
    verification: str | None
    if match and orient == 1:
        verification = VERIFIED_OK
        related.append(
            ResultItem(
                MathPayload(
                    "Igualdad exacta verificada: ∬_{∂W} F·dS = ∭_W (∇·F) dV",
                    r"\iint_{\partial W}\mathbf{F}\cdot d\mathbf{S} = "
                    r"\iiint_W (\nabla\cdot\mathbf{F})\,dV",
                ),
                "Verificación de Gauss",
            )
        )
    elif match and orient == -1:
        verification = (
            "Verificado con signo invertido por orientación interior (-1)."
        )
        related.append(
            ResultItem(
                MathPayload(
                    "Flujo interior igual a -∭_W (∇·F) dV",
                    r"\iint_{\partial W}\mathbf{F}\cdot(-\hat{\mathbf{n}})\,dS = "
                    r"-\iiint_W (\nabla\cdot\mathbf{F})\,dV",
                ),
                "Verificación de Gauss",
            )
        )
    else:
        verification = None
        warnings.append(
            "La integral de volumen y el flujo superficial no coincidieron; "
            "revisa posibles singularidades de F dentro de W."
        )

    approx = numeric_approx_text(surf_val)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )

    return VectorWorkedResult(
        canonical_text=str(surf_val),
        latex=sp.latex(surf_val),
        label=(
            "Flujo cerrado (Teorema de Gauss)"
            if orient == 1
            else "Flujo cerrado interior (-1 · Teorema de Gauss)"
        ),
        steps=steps,
        related=tuple(related),
        verification=verification,
        warnings=tuple(warnings),
        graph_data=traces,
    )
