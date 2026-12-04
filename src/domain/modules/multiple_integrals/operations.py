"""Operaciones simbólicas y numéricas para integrales múltiples (INT-01 a INT-08).

Cubre:
- INT-01: Integrales dobles cartesianas (Tipo I / Tipo II).
- INT-02: Cambio de orden de integración con partición automática.
- INT-03: Integrales dobles en coordenadas polares (dA = r dr dθ).
- INT-04: Integrales triples cartesianas (las 6 permutaciones de dx, dy, dz).
- INT-05: Integrales triples en cilíndricas (r dz dr dθ) y esféricas (ρ² sinφ dρ dφ dθ).
- INT-06: Cambio de variables general y determinante jacobiano 2D/3D.
- INT-07: Masa, centroide y momentos de inercia (lámina 2D y sólido 3D).
- INT-08: Trazas Plotly 2D/3D acotadas y JSON-estrictas de regiones y volúmenes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import sympy as sp

from src.domain.math_types.plot_builders import (
    build_region_2d_plot,
    build_region_3d_plot,
)
from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_bound_spec,
    extract_scalar,
    extract_symbol,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
    require_items,
)
from src.domain.modules.integrals.definite import evaluate_definite_integral
from src.domain.modules.multiple_integrals.regions import (
    BoundSpec,
    Region2D,
    expr_to_finite_float,
    invert_region_2d,
    validate_iterated_bounds,
)
from src.domain.responses import MathPayload, ResolutionStatus, ResultItem
from src.domain.steps import EducationalStep, StepCoverage

X_SYM, Y_SYM, Z_SYM = sp.symbols("x y z", real=True)
VERIFIED_OK = "Verificado matemáticamente con éxito."


@dataclass(frozen=True)
class _IteratedEval:
    status: str  # "ok" | "unevaluated"
    value: sp.Expr | None
    steps: tuple[EducationalStep, ...]
    warnings: tuple[str, ...]
    intermediates: tuple[sp.Expr, ...]
    verified: bool


def _iterated_latex(integrand: sp.Expr, bounds: Sequence[BoundSpec]) -> str:
    """Formatea ∫...∫ integrand d(v_1)...d(v_n) en orden estándar externo→interno."""
    ints = " ".join(
        rf"\int_{{{sp.latex(b.lower)}}}^{{{sp.latex(b.upper)}}}"
        for b in reversed(bounds)
    )
    diffs = r"\,".join(rf"d{sp.latex(b.var)}" for b in bounds)
    return rf"{ints} \left({sp.latex(integrand)}\right)\,{diffs}"


def _simplify_expr(expr: sp.Expr) -> sp.Expr:
    try:
        simplified = sp.trigsimp(expr)
    except Exception:
        simplified = expr
    try:
        return sp.simplify(simplified)
    except Exception:
        return simplified


def _simplify_with_nonnegative(
    expr: sp.Expr,
    nonneg_vars: Sequence[sp.Symbol],
    unit_sin_vars: Sequence[sp.Symbol] = (),
) -> sp.Expr:
    """Simplifica expresiones asumiendo `v >= 0` (y `sin(f) >= 0` en `[0, pi]`)."""
    temp_map: dict[sp.Symbol, sp.Symbol] = {}
    back_map: dict[sp.Symbol, sp.Symbol] = {}
    for sym in nonneg_vars:
        pos_sym = sp.Symbol(f"_nn_{sym.name}", nonnegative=True)
        temp_map[sym] = pos_sym
        back_map[pos_sym] = sym

    work = expr.subs(temp_map)
    work = _simplify_expr(work)

    for phi in unit_sin_vars:
        s_phi = sp.sin(phi)
        s_pos = sp.Symbol(f"_sinpos_{phi.name}", nonnegative=True)
        work = work.subs(s_phi, s_pos)
        work = _simplify_expr(work)
        work = work.subs(s_pos, s_phi)

    work = work.subs(back_map)
    return _simplify_expr(work)


def _evaluate_iterated(
    integrand: sp.Expr,
    bounds: Sequence[BoundSpec],
    *,
    step_prefix: str,
) -> _IteratedEval:
    """Evalúa paso a paso una integral iterada 2D o 3D desde adentro hacia afuera."""
    current = _simplify_expr(integrand)
    steps: list[EducationalStep] = []
    warnings: list[str] = []
    intermediates: list[sp.Expr] = []
    all_verified = True
    n = len(bounds)

    stage_names_2d = ("Integral interior", "Integral exterior")
    stage_names_3d = (
        "Integral más interna",
        "Integral intermedia",
        "Integral exterior",
    )

    for idx, b in enumerate(bounds):
        if n == 2:
            stage_label = stage_names_2d[idx]
        elif n == 3:
            stage_label = stage_names_3d[idx]
        else:
            stage_label = f"Integral iterada paso {idx + 1}"

        remaining_vars = {other.var for other in bounds[idx + 1 :]}
        before_tex = (
            rf"\int_{{{sp.latex(b.lower)}}}^{{{sp.latex(b.upper)}}} "
            rf"\left({sp.latex(current)}\right)\, d{sp.latex(b.var)}"
        )

        # Intentar antiderivada simbólica para pasos educativos y verificación
        try:
            anti = sp.integrate(current, b.var)
        except Exception:
            anti = sp.Integral(current, b.var)
        has_anti = not anti.has(sp.Integral)

        is_final_numeric = (
            not remaining_vars
            and not (current.free_symbols - {b.var})
            and not b.lower.free_symbols
            and not b.upper.free_symbols
        )

        if is_final_numeric:
            ev = evaluate_definite_integral(current, b.var, b.lower, b.upper)
            if ev.status == "divergent":
                raise ValueError(
                    ev.reason or "La integral múltiple diverge en el dominio dado."
                )
            if ev.status == "unevaluated" or ev.value is None:
                warnings.extend(ev.warnings)
                uneval = sp.Integral(
                    integrand, *[(bd.var, bd.lower, bd.upper) for bd in bounds]
                )
                steps.append(
                    EducationalStep(
                        f"{step_prefix}_stage_{idx + 1}_uneval",
                        f"{stage_label} sin forma cerrada",
                        f"SymPy no encontró una antiderivada cerrada en {b.var.name}.",
                        before_tex,
                        sp.latex(uneval),
                    )
                )
                return _IteratedEval(
                    status="unevaluated",
                    value=None,
                    steps=tuple(steps),
                    warnings=tuple(warnings)
                    or (
                        "No se encontró una forma cerrada exacta para esta integral "
                        "múltiple; se devuelve sin evaluar.",
                    ),
                    intermediates=tuple(intermediates),
                    verified=False,
                )
            warnings.extend(ev.warnings)
            next_val = _simplify_expr(ev.value)
        else:
            try:
                raw = sp.integrate(current, (b.var, b.lower, b.upper))
            except Exception:
                raw = sp.Integral(current, (b.var, b.lower, b.upper))

            if raw.has(sp.Integral):
                uneval = sp.Integral(
                    integrand, *[(bd.var, bd.lower, bd.upper) for bd in bounds]
                )
                steps.append(
                    EducationalStep(
                        f"{step_prefix}_stage_{idx + 1}_uneval",
                        f"{stage_label} sin forma cerrada",
                        f"La integración simbólica respecto a {b.var.name} no tiene "
                        "forma cerrada elemental.",
                        before_tex,
                        sp.latex(uneval),
                    )
                )
                return _IteratedEval(
                    status="unevaluated",
                    value=None,
                    steps=tuple(steps),
                    warnings=tuple(warnings)
                    + (
                        "No se encontró una forma cerrada exacta para esta integral "
                        "múltiple; se devuelve sin evaluar.",
                    ),
                    intermediates=tuple(intermediates),
                    verified=False,
                )

            if raw.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                raise ValueError(
                    f"La {stage_label.lower()} respecto a '{b.var.name}' diverge "
                    "o no produce un valor finito."
                )
            next_val = _simplify_expr(raw)

        if has_anti:
            try:
                if sp.simplify(sp.diff(anti, b.var) - current) != 0:
                    all_verified = False
            except Exception:
                all_verified = False
            anti_clean = _simplify_expr(anti)
            after_tex = (
                rf"\left[{sp.latex(anti_clean)}\right]"
                rf"_{{{sp.latex(b.lower)}}}^{{{sp.latex(b.upper)}}} "
                rf"= {sp.latex(next_val)}"
            )
            explanation = (
                f"Integramos respecto a {b.var.name} obteniendo la antiderivada "
                f"y aplicamos la regla de Barrow entre {b.lower} y {b.upper}."
            )
        else:
            all_verified = False
            after_tex = sp.latex(next_val)
            explanation = (
                f"Evaluamos la integral definida respecto a {b.var.name} "
                f"entre {b.lower} y {b.upper}."
            )

        steps.append(
            EducationalStep(
                f"{step_prefix}_stage_{idx + 1}",
                f"{stage_label} (en {b.var.name})",
                explanation,
                before_tex,
                after_tex,
            )
        )
        intermediates.append(next_val)
        current = next_val

    return _IteratedEval(
        status="ok",
        value=current,
        steps=tuple(steps),
        warnings=tuple(warnings),
        intermediates=tuple(intermediates),
        verified=all_verified,
    )


def _unevaluated_result(
    integrand: sp.Expr,
    bounds: Sequence[BoundSpec],
    *,
    label: str,
    steps: list[EducationalStep],
    warnings: Sequence[str],
    graph_data: tuple[dict[str, Any], ...] = (),
) -> VectorWorkedResult:
    uneval = sp.Integral(integrand, *[(b.var, b.lower, b.upper) for b in bounds])
    return VectorWorkedResult(
        canonical_text=str(uneval),
        latex=sp.latex(uneval),
        label=label,
        steps=tuple(steps),
        warnings=tuple(warnings),
        coverage=StepCoverage.PARTIAL,
        status=ResolutionStatus.UNEVALUATED,
        graph_data=graph_data,
    )


def _extract_bounds_list(items: Sequence[Any]) -> tuple[BoundSpec, ...]:
    out: list[BoundSpec] = []
    for raw in items:
        var, lo, hi = extract_bound_spec(raw)
        out.append(BoundSpec(var=var, lower=lo, upper=hi))
    return tuple(out)


def _check_nonneg_bound(
    target: BoundSpec,
    outer_bounds: Sequence[BoundSpec],
    *,
    min_val: float | None = 0.0,
    max_val: float | None = None,
    var_label: str,
) -> None:
    """Verifica que las cotas de `target` permanezcan en `[min_val, max_val]`."""
    tol = 1e-9

    def _check_num(val: float, which: str) -> None:
        if min_val is not None and val < min_val - tol:
            raise ValueError(
                f"En {var_label} el límite {which} ({val:.4g}) incumple "
                f"{target.var.name} ≥ {min_val:.4g}."
            )
        if max_val is not None and val > max_val + tol:
            raise ValueError(
                f"En {var_label} el límite {which} ({val:.4g}) incumple "
                f"{target.var.name} ≤ {max_val:.4g}."
            )

    for which, expr in (("inferior", target.lower), ("superior", target.upper)):
        num = expr_to_finite_float(expr)
        if num is not None:
            _check_num(num, which)
            continue
        # Si depende de una sola variable exterior numérica, muestrear
        if len(outer_bounds) == 1:
            ob = outer_bounds[0]
            if expr.free_symbols <= {ob.var}:
                a = expr_to_finite_float(ob.lower)
                b = expr_to_finite_float(ob.upper)
                if a is not None and b is not None and a < b:
                    for s_val in np.linspace(a, b, 17):
                        ev = expr_to_finite_float(expr.subs(ob.var, sp.Float(s_val)))
                        if ev is not None:
                            _check_num(ev, which)


def _check_angular_span(
    theta_bound: BoundSpec,
) -> tuple[str, ...]:
    """Advierte si el barrido angular excede 2π."""
    lo = expr_to_finite_float(theta_bound.lower)
    hi = expr_to_finite_float(theta_bound.upper)
    if lo is not None and hi is not None:
        if abs(hi - lo) > 2.0 * math.pi + 1e-9:
            return (
                "El barrido angular supera 2π; la región puede solaparse y "
                "contabilizarse más de una vez.",
            )
    return ()


def _maybe_plot_2d(
    inner: BoundSpec,
    outer: BoundSpec,
    *,
    polar: bool = False,
) -> tuple[dict[str, Any], ...]:
    a = expr_to_finite_float(outer.lower)
    b = expr_to_finite_float(outer.upper)
    if a is None or b is None or a >= b:
        return ()
    if (inner.lower.free_symbols | inner.upper.free_symbols) - {outer.var}:
        return ()
    outer_is_x = not (outer.var.name == "y" and inner.var.name == "x")
    return build_region_2d_plot(
        outer.var,
        inner.var,
        a,
        b,
        inner.lower,
        inner.upper,
        outer_is_x=outer_is_x,
        polar=polar,
    )


def _maybe_plot_3d_cartesian(
    b1: BoundSpec,
    b2: BoundSpec,
    b3: BoundSpec,
) -> tuple[dict[str, Any], ...]:
    """Genera trazas 3D acotadas cuando z es la variable interna y x,y externas."""
    if b1.var.name != "z" or {b2.var.name, b3.var.name} != {"x", "y"}:
        return ()
    a3 = expr_to_finite_float(b3.lower)
    b3_hi = expr_to_finite_float(b3.upper)
    if a3 is None or b3_hi is None or a3 >= b3_hi:
        return ()
    traces = build_region_3d_plot(
        b3.var,
        b2.var,
        (a3, b3_hi),
        b2.lower,
        b2.upper,
        b1.lower,
        b1.upper,
    )
    if b3.var.name == "y":
        swapped: list[dict[str, Any]] = []
        for tr in traces:
            tr_copy = dict(tr)
            tr_copy["x"], tr_copy["y"] = tr["y"], tr["x"]
            swapped.append(tr_copy)
        return tuple(swapped)
    return traces


def _related_numeric(expr: sp.Expr) -> list[ResultItem]:
    approx = numeric_approx_text(expr)
    if approx is None or approx == str(expr):
        return []
    return [
        ResultItem(
            value=MathPayload(canonical_text=approx, latex=approx),
            label="Aproximación decimal",
        )
    ]


# === INT-01: Integrales dobles cartesianas ===


def op_double_cartesian(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Evalúa ∫∫ f(x, y) d(inner) d(outer) sobre una región Tipo I o Tipo II."""
    f_raw, b_in_raw, b_out_raw = require_items(
        value,
        3,
        "Usa [f, [var_interna, g1, g2], [var_externa, a, b]].",
    )
    f_expr = extract_scalar(f_raw)
    b_in, b_out = _extract_bounds_list((b_in_raw, b_out_raw))
    validate_iterated_bounds((b_in, b_out))

    region = Region2D(
        inner_var=b_in.var,
        outer_var=b_out.var,
        inner_lower=b_in.lower,
        inner_upper=b_in.upper,
        outer_lower=b_out.lower,
        outer_upper=b_out.upper,
    )
    kind_desc = {
        "type_1": "Tipo I (franjas verticales: dy dx)",
        "type_2": "Tipo II (franjas horizontales: dx dy)",
        "general": f"iterada (d{b_in.var.name} d{b_out.var.name})",
    }[region.kind]

    setup_step = EducationalStep(
        "dbl_cart_setup",
        "Planteamiento de la integral doble",
        f"Región {kind_desc} con límites válidos en orden interior → exterior.",
        region.inequality_latex(),
        _iterated_latex(f_expr, (b_in, b_out)),
    )

    graph_data = _maybe_plot_2d(b_in, b_out, polar=False)
    ev = _evaluate_iterated(f_expr, (b_in, b_out), step_prefix="dbl_cart")
    steps = [setup_step, *ev.steps]

    if ev.status == "unevaluated" or ev.value is None:
        return _unevaluated_result(
            f_expr,
            (b_in, b_out),
            label="Integral doble (sin forma cerrada)",
            steps=steps,
            warnings=ev.warnings,
            graph_data=graph_data,
        )

    related: list[ResultItem] = []
    if ev.intermediates:
        inner_val = ev.intermediates[0]
        related.append(
            ResultItem(
                value=MathPayload(
                    canonical_text=str(inner_val), latex=sp.latex(inner_val)
                ),
                label=f"Integral interior (respecto a {b_in.var.name})",
            )
        )
    related.extend(_related_numeric(ev.value))

    return VectorWorkedResult(
        canonical_text=str(ev.value),
        latex=sp.latex(ev.value),
        label="Integral doble cartesiana",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if ev.verified else None,
        warnings=ev.warnings,
        graph_data=graph_data,
    )


# === INT-02: Cambio de orden de integración ===


def op_change_order(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Invierte el orden de integración de una región 2D y verifica equivalencia."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [[var_interna, g1, g2], [var_externa, a, b]] o "
            "[f, [var_interna, g1, g2], [var_externa, a, b]]."
        )
    if len(value) == 2:
        f_expr: sp.Expr | None = None
        b_in, b_out = _extract_bounds_list(value)
    else:
        f_expr = extract_scalar(value[0])
        b_in, b_out = _extract_bounds_list(value[1:])

    validate_iterated_bounds((b_in, b_out))
    region = Region2D(
        inner_var=b_in.var,
        outer_var=b_out.var,
        inner_lower=b_in.lower,
        inner_upper=b_in.upper,
        outer_lower=b_out.lower,
        outer_upper=b_out.upper,
    )

    pieces = invert_region_2d(region)
    graph_data = _maybe_plot_2d(b_in, b_out, polar=False)

    # Verificación exacta: comparar área (1), momento lineal (u + 2v) y f si existe
    test_funcs: list[tuple[str, sp.Expr]] = [
        ("área (f = 1)", sp.Integer(1)),
        ("prueba lineal", region.outer_var + 2 * region.inner_var),
    ]
    if f_expr is not None:
        test_funcs.append(("f dado", f_expr))

    area_orig: sp.Expr | None = None
    f_orig_val: sp.Expr | None = None
    f_swap_val: sp.Expr | None = None
    all_match = True
    warnings: list[str] = []

    for test_name, test_fn in test_funcs:
        orig_ev = _evaluate_iterated(
            test_fn, (b_in, b_out), step_prefix="chg_orig"
        )
        if orig_ev.status != "ok" or orig_ev.value is None:
            if test_name == "f dado":
                warnings.append(
                    "El integrando f no tiene forma cerrada elemental; "
                    "la equivalencia de la región se verificó con área y momentos."
                )
                continue
            all_match = False
            continue

        swap_total = sp.Integer(0)
        swap_ok = True
        for piece in pieces:
            p_bounds = (
                BoundSpec(piece.inner_var, piece.inner_lower, piece.inner_upper),
                BoundSpec(piece.outer_var, piece.outer_lower, piece.outer_upper),
            )
            p_ev = _evaluate_iterated(test_fn, p_bounds, step_prefix="chg_swap")
            if p_ev.status != "ok" or p_ev.value is None:
                swap_ok = False
                break
            swap_total = _simplify_expr(swap_total + p_ev.value)

        if not swap_ok:
            if test_name == "f dado":
                warnings.append(
                    "No se pudo cerrar simbólicamente f en el orden invertido."
                )
                continue
            all_match = False
            continue

        diff = _simplify_expr(orig_ev.value - swap_total)
        if exact_zero_check(diff) is not True:
            raise ValueError(
                f"La verificación simbólica de {test_name} falló tras invertir "
                "el orden de integración."
            )
        if test_name == "área (f = 1)":
            area_orig = orig_ev.value
        elif test_name == "f dado":
            f_orig_val = orig_ev.value
            f_swap_val = swap_total

    if len(pieces) == 1:
        canonical_text = pieces[0].inequality_text()
        swapped_latex = pieces[0].integral_latex(f_expr)
    else:
        canonical_text = " U ".join(f"({p.inequality_text()})" for p in pieces)
        swapped_latex = " + ".join(p.integral_latex(f_expr) for p in pieces)

    steps = [
        EducationalStep(
            "chg_order_orig",
            "Región original",
            f"Partimos de {region.inequality_text()} "
            f"(orden d{region.inner_var.name} d{region.outer_var.name}).",
            region.inequality_latex(),
            region.integral_latex(f_expr),
        ),
        EducationalStep(
            "chg_order_invert",
            f"Inversión de fronteras ({len(pieces)} "
            f"{'subregión' if len(pieces) == 1 else 'subregiones'})",
            f"Proyectamos D sobre el eje {region.inner_var.name}, despejamos "
            f"{region.outer_var.name} en función de {region.inner_var.name} y "
            "dividimos en franjas donde cambian las curvas frontera.",
            region.integral_latex(f_expr),
            swapped_latex,
        ),
    ]
    if area_orig is not None:
        steps.append(
            EducationalStep(
                "chg_order_verify",
                "Verificación por doble integración",
                "Integramos f = 1 y una función lineal de prueba en ambos órdenes "
                "confirmando igualdad exacta.",
                rf"\text{{Área original}} = {sp.latex(area_orig)}",
                rf"\text{{Área invertida}} = {sp.latex(area_orig)}",
            )
        )

    related: list[ResultItem] = [
        ResultItem(
            value=MathPayload(
                canonical_text=str(len(pieces)), latex=str(len(pieces))
            ),
            label="Número de subregiones",
        )
    ]
    if area_orig is not None:
        related.append(
            ResultItem(
                value=MathPayload(
                    canonical_text=str(area_orig), latex=sp.latex(area_orig)
                ),
                label="Área verificada de la región",
            )
        )
    if f_orig_val is not None and f_swap_val is not None:
        related.append(
            ResultItem(
                value=MathPayload(
                    canonical_text=str(f_swap_val), latex=sp.latex(f_swap_val)
                ),
                label="Valor de la integral verificada",
            )
        )

    return VectorWorkedResult(
        canonical_text=canonical_text,
        latex=swapped_latex,
        label="Orden de integración invertido",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if all_match else None,
        warnings=tuple(warnings),
        graph_data=graph_data,
    )


# === INT-03: Integrales dobles en coordenadas polares ===


def op_double_polar(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Evalúa ∬ f(x, y) dA en coordenadas polares con dA = r dr dθ."""
    f_raw, b1_raw, b2_raw = require_items(
        value,
        3,
        "Usa [f, [r, r1, r2], [t, t1, t2]] con x = r cos(t), y = r sin(t).",
    )
    f_raw_expr = extract_scalar(f_raw)
    b1, b2 = _extract_bounds_list((b1_raw, b2_raw))

    if b1.var.name == "t" and b2.var.name == "r":
        r_sym, t_sym = b2.var, b1.var
        r_idx, t_idx = 1, 0
    else:
        r_sym, t_sym = b1.var, b2.var
        r_idx, t_idx = 0, 1

    polar_subs = {
        X_SYM: r_sym * sp.cos(t_sym),
        Y_SYM: r_sym * sp.sin(t_sym),
    }

    def _to_polar(expr: sp.Expr) -> sp.Expr:
        return _simplify_with_nonnegative(
            expr.subs(polar_subs, simultaneous=True), (r_sym,)
        )

    bounds_sub = (
        BoundSpec(b1.var, _to_polar(b1.lower), _to_polar(b1.upper)),
        BoundSpec(b2.var, _to_polar(b2.lower), _to_polar(b2.upper)),
    )
    validate_iterated_bounds(bounds_sub)

    r_bound = bounds_sub[r_idx]
    t_bound = bounds_sub[t_idx]
    outer_for_r = bounds_sub[r_idx + 1 :]
    _check_nonneg_bound(
        r_bound, outer_for_r, min_val=0.0, max_val=None, var_label="polares"
    )
    warnings = list(_check_angular_span(t_bound))

    f_polar = _to_polar(f_raw_expr)
    integrand = _simplify_with_nonnegative(f_polar * r_sym, (r_sym,))

    jac_step = EducationalStep(
        "dbl_polar_jacobian",
        "Cambio a polares y jacobiano dA = r dr dθ",
        "Sustituimos x = r cos(θ), y = r sin(θ) y multiplicamos por el "
        "determinante jacobiano |∂(x, y)/∂(r, θ)| = r (r ≥ 0).",
        rf"\iint_D {sp.latex(f_raw_expr)}\, dA",
        _iterated_latex(integrand, bounds_sub),
    )

    graph_data = (
        _maybe_plot_2d(bounds_sub[0], bounds_sub[1], polar=True)
        if r_idx == 0
        else ()
    )

    ev = _evaluate_iterated(integrand, bounds_sub, step_prefix="dbl_polar")
    steps = [jac_step, *ev.steps]
    warnings.extend(ev.warnings)

    if ev.status == "unevaluated" or ev.value is None:
        return _unevaluated_result(
            integrand,
            bounds_sub,
            label="Integral doble en polares (sin forma cerrada)",
            steps=steps,
            warnings=warnings,
            graph_data=graph_data,
        )

    related = [
        ResultItem(
            value=MathPayload(
                canonical_text=str(integrand), latex=sp.latex(integrand)
            ),
            label="Integrando polar f(r, θ)·r",
        ),
        *_related_numeric(ev.value),
    ]

    return VectorWorkedResult(
        canonical_text=str(ev.value),
        latex=sp.latex(ev.value),
        label="Integral doble en coordenadas polares",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if ev.verified else None,
        warnings=tuple(warnings),
        graph_data=graph_data,
    )


# === INT-04: Integrales triples cartesianas ===


def op_triple_cartesian(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Evalúa ∭ f(x, y, z) d(v1) d(v2) d(v3) en cualquiera de las 6 permutaciones."""
    f_raw, b1_raw, b2_raw, b3_raw = require_items(
        value,
        4,
        "Usa [f, [v1, a1, b1], [v2, a2, b2], [v3, a3, b3]] (interno → externo).",
    )
    f_expr = extract_scalar(f_raw)
    b1, b2, b3 = _extract_bounds_list((b1_raw, b2_raw, b3_raw))
    validate_iterated_bounds((b1, b2, b3))

    order_txt = f"d{b1.var.name} d{b2.var.name} d{b3.var.name}"
    setup_step = EducationalStep(
        "trp_cart_setup",
        f"Planteamiento de integral triple ({order_txt})",
        "Verificamos la dependencia triangular estricta: los límites internos "
        f"dependen a lo sumo de {{{b2.var.name}, {b3.var.name}}}, los intermedios "
        f"de {{{b3.var.name}}} y los exteriores son constantes.",
        rf"\iiint_W {sp.latex(f_expr)}\, dV",
        _iterated_latex(f_expr, (b1, b2, b3)),
    )

    graph_data = _maybe_plot_3d_cartesian(b1, b2, b3)
    ev = _evaluate_iterated(f_expr, (b1, b2, b3), step_prefix="trp_cart")
    steps = [setup_step, *ev.steps]

    if ev.status == "unevaluated" or ev.value is None:
        return _unevaluated_result(
            f_expr,
            (b1, b2, b3),
            label="Integral triple (sin forma cerrada)",
            steps=steps,
            warnings=ev.warnings,
            graph_data=graph_data,
        )

    related: list[ResultItem] = []
    if len(ev.intermediates) >= 2:
        related.append(
            ResultItem(
                value=MathPayload(
                    canonical_text=str(ev.intermediates[0]),
                    latex=sp.latex(ev.intermediates[0]),
                ),
                label=f"Tras integrar en {b1.var.name}",
            )
        )
        related.append(
            ResultItem(
                value=MathPayload(
                    canonical_text=str(ev.intermediates[1]),
                    latex=sp.latex(ev.intermediates[1]),
                ),
                label=f"Tras integrar en {b2.var.name}",
            )
        )
    related.extend(_related_numeric(ev.value))

    return VectorWorkedResult(
        canonical_text=str(ev.value),
        latex=sp.latex(ev.value),
        label="Integral triple cartesiana",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if ev.verified else None,
        warnings=ev.warnings,
        graph_data=graph_data,
    )


# === INT-05: Integrales triples cilíndricas y esféricas ===


def op_triple_cylindrical(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Evalúa ∭ f dV en coordenadas cilíndricas (r, t, z) con dV = r dz dr dt."""
    f_raw, b1_raw, b2_raw, b3_raw = require_items(
        value,
        4,
        "Usa [f, [v1, a1, b1], [v2, a2, b2], [v3, a3, b3]] con {r, t, z}.",
    )
    f_raw_expr = extract_scalar(f_raw)
    bounds_raw = _extract_bounds_list((b1_raw, b2_raw, b3_raw))

    names = {b.var.name for b in bounds_raw}
    if names != {"r", "t", "z"}:
        raise ValueError(
            "Las variables de integración en cilíndricas deben ser exactamente "
            "{r, t, z} (radio r, ángulo θ como t, altura z)."
        )

    by_name = {b.var.name: b.var for b in bounds_raw}
    r_sym, t_sym = by_name["r"], by_name["t"]
    cyl_subs = {
        X_SYM: r_sym * sp.cos(t_sym),
        Y_SYM: r_sym * sp.sin(t_sym),
    }

    def _to_cyl(expr: sp.Expr) -> sp.Expr:
        return _simplify_with_nonnegative(
            expr.subs(cyl_subs, simultaneous=True), (r_sym,)
        )

    bounds = tuple(
        BoundSpec(b.var, _to_cyl(b.lower), _to_cyl(b.upper)) for b in bounds_raw
    )
    validate_iterated_bounds(bounds)

    r_idx = next(i for i, b in enumerate(bounds) if b.var.name == "r")
    t_idx = next(i for i, b in enumerate(bounds) if b.var.name == "t")
    _check_nonneg_bound(
        bounds[r_idx],
        bounds[r_idx + 1 :],
        min_val=0.0,
        max_val=None,
        var_label="cilíndricas",
    )
    warnings = list(_check_angular_span(bounds[t_idx]))

    f_cyl = _to_cyl(f_raw_expr)
    integrand = _simplify_with_nonnegative(f_cyl * r_sym, (r_sym,))

    jac_step = EducationalStep(
        "trp_cyl_jacobian",
        "Cambio a cilíndricas y jacobiano dV = r dz dr dθ",
        "Sustituimos x = r cos(θ), y = r sin(θ), z = z y multiplicamos por "
        "el jacobiano cilíndrico |∂(x, y, z)/∂(r, θ, z)| = r (r ≥ 0).",
        rf"\iiint_W {sp.latex(f_raw_expr)}\, dV",
        _iterated_latex(integrand, bounds),
    )

    ev = _evaluate_iterated(integrand, bounds, step_prefix="trp_cyl")
    steps = [jac_step, *ev.steps]
    warnings.extend(ev.warnings)

    if ev.status == "unevaluated" or ev.value is None:
        return _unevaluated_result(
            integrand,
            bounds,
            label="Integral triple cilíndrica (sin forma cerrada)",
            steps=steps,
            warnings=warnings,
        )

    related = [
        ResultItem(
            value=MathPayload(
                canonical_text=str(integrand), latex=sp.latex(integrand)
            ),
            label="Integrando cilíndrico f·r",
        ),
        *_related_numeric(ev.value),
    ]

    return VectorWorkedResult(
        canonical_text=str(ev.value),
        latex=sp.latex(ev.value),
        label="Integral triple en coordenadas cilíndricas",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if ev.verified else None,
        warnings=tuple(warnings),
    )


def op_triple_spherical(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Evalúa ∭ f dV en esféricas (p/r, f, t) con φ desde +z y dV = ρ²sinφ dρ dφ dθ."""
    f_raw, b1_raw, b2_raw, b3_raw = require_items(
        value,
        4,
        "Usa [f, [v1, a1, b1], [v2, a2, b2], [v3, a3, b3]] con {p, f, t}.",
    )
    f_raw_expr = extract_scalar(f_raw)
    bounds_raw = _extract_bounds_list((b1_raw, b2_raw, b3_raw))

    names = {b.var.name for b in bounds_raw}
    if names == {"p", "f", "t"}:
        rho_name = "p"
    elif names == {"r", "f", "t"}:
        rho_name = "r"
    else:
        raise ValueError(
            "Las variables de integración en esféricas deben ser {p, f, t} "
            "(o {r, f, t}): radio ρ (p), colatitud φ desde +z (f), azimut θ (t)."
        )

    by_name = {b.var.name: b.var for b in bounds_raw}
    rho_sym = by_name[rho_name]
    phi_sym = by_name["f"]
    theta_sym = by_name["t"]

    sph_subs = {
        X_SYM: rho_sym * sp.sin(phi_sym) * sp.cos(theta_sym),
        Y_SYM: rho_sym * sp.sin(phi_sym) * sp.sin(theta_sym),
        Z_SYM: rho_sym * sp.cos(phi_sym),
    }

    def _to_sph(expr: sp.Expr) -> sp.Expr:
        return _simplify_with_nonnegative(
            expr.subs(sph_subs, simultaneous=True),
            (rho_sym,),
            unit_sin_vars=(phi_sym,),
        )

    bounds = tuple(
        BoundSpec(b.var, _to_sph(b.lower), _to_sph(b.upper)) for b in bounds_raw
    )
    validate_iterated_bounds(bounds)

    rho_idx = next(i for i, b in enumerate(bounds) if b.var.name == rho_name)
    phi_idx = next(i for i, b in enumerate(bounds) if b.var.name == "f")
    theta_idx = next(i for i, b in enumerate(bounds) if b.var.name == "t")

    _check_nonneg_bound(
        bounds[rho_idx],
        bounds[rho_idx + 1 :],
        min_val=0.0,
        max_val=None,
        var_label="esféricas (ρ ≥ 0)",
    )
    _check_nonneg_bound(
        bounds[phi_idx],
        bounds[phi_idx + 1 :],
        min_val=0.0,
        max_val=math.pi,
        var_label="esféricas (0 ≤ φ ≤ π)",
    )
    warnings = list(_check_angular_span(bounds[theta_idx]))

    f_sph = _to_sph(f_raw_expr)
    jacobian = rho_sym**2 * sp.sin(phi_sym)
    integrand = _simplify_with_nonnegative(
        f_sph * jacobian, (rho_sym,), unit_sin_vars=(phi_sym,)
    )

    jac_step = EducationalStep(
        "trp_sph_jacobian",
        "Cambio a esféricas y jacobiano dV = ρ² sin(φ) dρ dφ dθ",
        "Convención física (φ desde +z, 0 ≤ φ ≤ π, ρ ≥ 0): "
        "x = ρ sin(φ) cos(θ), y = ρ sin(φ) sin(θ), z = ρ cos(φ), "
        "con |det(J)| = ρ² sin(φ).",
        rf"\iiint_W {sp.latex(f_raw_expr)}\, dV",
        _iterated_latex(integrand, bounds),
    )

    ev = _evaluate_iterated(integrand, bounds, step_prefix="trp_sph")
    steps = [jac_step, *ev.steps]
    warnings.extend(ev.warnings)

    if ev.status == "unevaluated" or ev.value is None:
        return _unevaluated_result(
            integrand,
            bounds,
            label="Integral triple esférica (sin forma cerrada)",
            steps=steps,
            warnings=warnings,
        )

    related = [
        ResultItem(
            value=MathPayload(
                canonical_text=str(integrand), latex=sp.latex(integrand)
            ),
            label="Integrando esférico f·ρ² sin(φ)",
        ),
        *_related_numeric(ev.value),
    ]

    return VectorWorkedResult(
        canonical_text=str(ev.value),
        latex=sp.latex(ev.value),
        label="Integral triple en coordenadas esféricas",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if ev.verified else None,
        warnings=tuple(warnings),
    )


# === INT-06: Cambio de variables general y Jacobiano ===


def _sample_det_signs(
    det_expr: sp.Expr,
    vars_list: Sequence[sp.Symbol],
    bounds: Sequence[BoundSpec] | None = None,
) -> tuple[bool, bool]:
    """Devuelve `(has_positive, has_negative)` muestreando `det_expr`."""
    num = expr_to_finite_float(det_expr)
    if num is not None:
        return (num > 1e-12, num < -1e-12)

    has_pos = False
    has_neg = False
    if bounds is not None and len(bounds) == len(vars_list):
        # Si det_expr depende de una sola variable con cotas constantes, resolver raíces
        det_syms = det_expr.free_symbols & set(vars_list)
        if len(det_syms) == 1:
            only_var = next(iter(det_syms))
            for b in bounds:
                if b.var == only_var:
                    lo_c = expr_to_finite_float(b.lower)
                    hi_c = expr_to_finite_float(b.upper)
                    if lo_c is not None and hi_c is not None:
                        a_iv, b_iv = min(lo_c, hi_c), max(lo_c, hi_c)
                        try:
                            roots = sp.solve(det_expr, only_var)
                            for rt in roots:
                                r_val = expr_to_finite_float(rt)
                                if (
                                    r_val is not None
                                    and a_iv + 1e-9 < r_val < b_iv - 1e-9
                                ):
                                    # Hay raíz interior: comprobar cambio de signo
                                    eps = min(1e-4, (b_iv - a_iv) * 0.01)
                                    vl = expr_to_finite_float(
                                        det_expr.subs(only_var, r_val - eps)
                                    )
                                    vr = expr_to_finite_float(
                                        det_expr.subs(only_var, r_val + eps)
                                    )
                                    if vl is not None and vr is not None:
                                        if vl > 1e-12 or vr > 1e-12:
                                            has_pos = True
                                        if vl < -1e-12 or vr < -1e-12:
                                            has_neg = True
                        except Exception:
                            pass
                    break

        # Muestrear dominio iterado desde afuera hacia adentro (incluye cerca de bordes)
        samples: list[dict[sp.Symbol, float]] = [{}]
        for b in reversed(bounds):
            next_samples: list[dict[sp.Symbol, float]] = []
            for pt in samples:
                lo = expr_to_finite_float(b.lower.subs(pt))
                hi = expr_to_finite_float(b.upper.subs(pt))
                if lo is None or hi is None or abs(hi - lo) < 1e-12:
                    continue
                for frac in (0.02, 0.25, 0.5, 0.75, 0.98):
                    nxt = dict(pt)
                    nxt[b.var] = lo + frac * (hi - lo)
                    next_samples.append(nxt)
            samples = next_samples
        for pt in samples:
            val = expr_to_finite_float(det_expr.subs(pt))
            if val is None:
                continue
            if val > 1e-9:
                has_pos = True
            elif val < -1e-9:
                has_neg = True
        return (has_pos, has_neg)

    # Modo solo jacobiano: muestreo acotado en [-1.5, 1.5]^d
    grid_1d = (-1.5, -0.5, 0.5, 1.5)
    pts: list[dict[sp.Symbol, float]] = [{}]
    for sym in vars_list:
        pts = [{**p, sym: g} for p in pts for g in grid_1d]
    for pt in pts:
        val = expr_to_finite_float(det_expr.subs(pt))
        if val is None:
            continue
        if val > 1e-9:
            has_pos = True
        elif val < -1e-9:
            has_neg = True
    return (has_pos, has_neg)


def op_change_of_variables(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula el jacobiano 2D/3D y opcionalmente evalúa ∬/∭ f(T(u))|det(J)| du."""
    if not isinstance(value, tuple) or len(value) not in (2, 4, 5):
        raise ValueError(
            "Formatos válidos: [[x(u,v), y(u,v)], [u, v]] (solo jacobiano), "
            "[f, [x(u,v), y(u,v)], [u, u1, u2], [v, v1, v2]] (2D) o "
            "[f, [x, y, z], [u, u1, u2], [v, v1, v2], [w, w1, w2]] (3D)."
        )

    jacobian_only = len(value) == 2
    if jacobian_only:
        transform_raw, vars_raw = value
        if not isinstance(transform_raw, tuple) or len(transform_raw) not in (2, 3):
            raise ValueError("La transformación debe tener 2 o 3 componentes.")
        dim = len(transform_raw)
        vars_tuple_raw = require_items(
            vars_raw, dim, f"Indica {dim} variables de parámetros."
        )
        transform = tuple(extract_scalar(c) for c in transform_raw)
        vars_list = tuple(extract_symbol(v) for v in vars_tuple_raw)
        if len(set(vars_list)) != dim:
            raise ValueError("Las variables de parámetros deben ser distintas.")
        f_expr: sp.Expr | None = None
        bounds: tuple[BoundSpec, ...] | None = None
    else:
        dim = len(value) - 2
        f_expr = extract_scalar(value[0])
        transform_raw = require_items(
            value[1], dim, f"La transformación debe tener {dim} componentes."
        )
        transform = tuple(extract_scalar(c) for c in transform_raw)
        bounds = _extract_bounds_list(value[2:])
        validate_iterated_bounds(bounds)
        vars_list = tuple(b.var for b in bounds)

    jac_matrix = sp.Matrix(
        [[sp.diff(comp, var) for var in vars_list] for comp in transform]
    )
    det_j = _simplify_expr(jac_matrix.det())
    if exact_zero_check(det_j) is True:
        raise ValueError(
            "Transformación singular: det(J) = 0 idénticamente; el cambio de "
            "variables no es localmente invertible."
        )
    abs_det_j = _simplify_expr(sp.Abs(det_j))

    warnings: list[str] = []
    has_pos, has_neg = _sample_det_signs(det_j, vars_list, bounds)
    if has_pos and has_neg:
        warnings.append(
            "El determinante jacobiano cambia de signo en el dominio: "
            "la transformación se pliega en los puntos donde det(J) = 0."
        )

    jac_step = EducationalStep(
        "cov_jacobian",
        "Matriz y determinante jacobiano",
        "Calculamos la matriz de derivadas parciales J = ∂(x, y, ...)/∂(u, v, ...), "
        "su determinante det(J) y el factor de escala |det(J)|.",
        rf"J = {sp.latex(jac_matrix)}",
        rf"\det(J) = {sp.latex(det_j)},\quad |\det(J)| = {sp.latex(abs_det_j)}",
    )

    if jacobian_only:
        related = (
            ResultItem(
                value=MathPayload(
                    canonical_text=str(abs_det_j), latex=sp.latex(abs_det_j)
                ),
                label="Factor de escala |det(J)|",
            ),
            ResultItem(
                value=MathPayload(
                    canonical_text=str(jac_matrix.tolist()),
                    latex=sp.latex(jac_matrix),
                ),
                label="Matriz jacobiana J",
            ),
        )
        return VectorWorkedResult(
            canonical_text=str(det_j),
            latex=sp.latex(det_j),
            label="Determinante jacobiano det(J)",
            steps=(jac_step,),
            related=related,
            verification=VERIFIED_OK,
            warnings=tuple(warnings),
        )

    assert f_expr is not None and bounds is not None
    cart_vars = (X_SYM, Y_SYM) if dim == 2 else (X_SYM, Y_SYM, Z_SYM)
    sub_map = dict(zip(cart_vars, transform, strict=True))
    f_transformed = _simplify_expr(f_expr.subs(sub_map, simultaneous=True))

    if has_pos and not has_neg:
        eff_factor = det_j
    elif has_neg and not has_pos:
        eff_factor = _simplify_expr(-det_j)
    else:
        eff_factor = abs_det_j

    integrand = _simplify_expr(f_transformed * eff_factor)
    sub_step = EducationalStep(
        "cov_transform_integrand",
        "Sustitución en la integral transformada",
        "Evaluamos f en T(u, v, ...) y multiplicamos por |det(J)|.",
        rf"\int f\, dV = \int \left({sp.latex(f_transformed)}\right) "
        rf"\cdot \left|{sp.latex(det_j)}\right|\, dU",
        _iterated_latex(integrand, bounds),
    )

    ev = _evaluate_iterated(integrand, bounds, step_prefix="cov")
    steps = [jac_step, sub_step, *ev.steps]
    warnings.extend(ev.warnings)

    if ev.status == "unevaluated" or ev.value is None:
        return _unevaluated_result(
            integrand,
            bounds,
            label="Integral por cambio de variables (sin forma cerrada)",
            steps=steps,
            warnings=warnings,
        )

    related_int = [
        ResultItem(
            value=MathPayload(canonical_text=str(det_j), latex=sp.latex(det_j)),
            label="Determinante jacobiano det(J)",
        ),
        ResultItem(
            value=MathPayload(
                canonical_text=str(abs_det_j), latex=sp.latex(abs_det_j)
            ),
            label="Factor de escala |det(J)|",
        ),
        ResultItem(
            value=MathPayload(
                canonical_text=str(integrand), latex=sp.latex(integrand)
            ),
            label="Integrando transformado f(T)·|det(J)|",
        ),
        *_related_numeric(ev.value),
    ]

    return VectorWorkedResult(
        canonical_text=str(ev.value),
        latex=sp.latex(ev.value),
        label="Integral mediante cambio de variables",
        steps=tuple(steps),
        related=tuple(related_int),
        verification=VERIFIED_OK if ev.verified else None,
        warnings=tuple(warnings),
    )


# === INT-07: Masa, centroide y momentos de inercia ===


def _validate_nonnegative_density(
    rho: sp.Expr,
    bounds: Sequence[BoundSpec],
) -> None:
    """Rechaza densidades negativas tanto constantes como en puntos muestreados."""
    const_val = expr_to_finite_float(rho)
    if const_val is not None:
        if const_val < -1e-12:
            raise ValueError(
                "La densidad ρ debe ser no negativa (ρ ≥ 0) en toda la región."
            )
        return

    samples: list[dict[sp.Symbol, float]] = [{}]
    for b in reversed(bounds):
        next_samples: list[dict[sp.Symbol, float]] = []
        for pt in samples:
            lo = expr_to_finite_float(b.lower.subs(pt))
            hi = expr_to_finite_float(b.upper.subs(pt))
            if lo is None or hi is None or abs(hi - lo) < 1e-12:
                continue
            for frac in (0.1, 0.35, 0.5, 0.65, 0.9):
                nxt = dict(pt)
                nxt[b.var] = lo + frac * (hi - lo)
                next_samples.append(nxt)
        samples = next_samples

    for pt in samples:
        val = expr_to_finite_float(rho.subs(pt))
        if val is not None and val < -1e-9:
            raise ValueError(
                "La densidad ρ toma valores negativos dentro de la región; "
                "se requiere ρ ≥ 0."
            )


def _eval_moment_or_none(
    expr: sp.Expr,
    bounds: Sequence[BoundSpec],
    prefix: str,
) -> tuple[sp.Expr | None, tuple[str, ...]]:
    ev = _evaluate_iterated(expr, bounds, step_prefix=prefix)
    if ev.status != "ok" or ev.value is None:
        return None, ev.warnings
    return ev.value, ev.warnings


def op_mass_centroid_inertia(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    """Calcula masa M, centroide y momentos de inercia para lámina 2D o sólido 3D."""
    if not isinstance(value, tuple) or len(value) not in (3, 4):
        raise ValueError(
            "Usa [rho, [y, g1, g2], [x, a, b]] (2D) o "
            "[rho, [z, z1, z2], [y, y1, y2], [x, x1, x2]] (3D)."
        )
    rho = extract_scalar(value[0])
    bounds = _extract_bounds_list(value[1:])
    validate_iterated_bounds(bounds)
    _validate_nonnegative_density(rho, bounds)

    dim = len(bounds)
    by_name = {b.var.name: b.var for b in bounds}
    warnings: list[str] = []

    mass_ev = _evaluate_iterated(rho, bounds, step_prefix="mci_mass")
    warnings.extend(mass_ev.warnings)

    if dim == 2:
        graph_data_list = list(_maybe_plot_2d(bounds[0], bounds[1], polar=False))
    else:
        graph_data_list = list(
            _maybe_plot_3d_cartesian(bounds[0], bounds[1], bounds[2])
        )

    if mass_ev.status == "unevaluated" or mass_ev.value is None:
        return _unevaluated_result(
            rho,
            bounds,
            label="Masa total (sin forma cerrada)",
            steps=list(mass_ev.steps),
            warnings=warnings,
            graph_data=tuple(graph_data_list),
        )

    mass = mass_ev.value
    mass_num = expr_to_finite_float(mass)
    if exact_zero_check(mass) is True or (mass_num is not None and mass_num <= 1e-12):
        raise ValueError(
            "La masa total M debe ser estrictamente positiva (M > 0) para "
            "calcular el centroide y los momentos de inercia."
        )

    if dim == 2:
        if "x" in by_name and "y" in by_name:
            x_sym, y_sym = by_name["x"], by_name["y"]
        else:
            x_sym, y_sym = bounds[1].var, bounds[0].var

        my, w1 = _eval_moment_or_none(x_sym * rho, bounds, "mci_my")
        mx, w2 = _eval_moment_or_none(y_sym * rho, bounds, "mci_mx")
        ix, w3 = _eval_moment_or_none(y_sym**2 * rho, bounds, "mci_ix")
        iy, w4 = _eval_moment_or_none(x_sym**2 * rho, bounds, "mci_iy")
        warnings.extend((*w1, *w2, *w3, *w4))
        if my is None or mx is None or ix is None or iy is None:
            return _unevaluated_result(
                rho,
                bounds,
                label="Masa, centroide e inercia (sin forma cerrada)",
                steps=list(mass_ev.steps),
                warnings=warnings,
                graph_data=tuple(graph_data_list),
            )

        x_bar = _simplify_expr(my / mass)
        y_bar = _simplify_expr(mx / mass)
        i0 = _simplify_expr(ix + iy)
        centroid_vec = sp.Matrix([x_bar, y_bar])

        i0_direct, _ = _eval_moment_or_none(
            (x_sym**2 + y_sym**2) * rho, bounds, "mci_i0"
        )
        verified = (
            i0_direct is not None
            and exact_zero_check(i0 - i0_direct) is True
        )

        # Añadir marcador de centroide al gráfico 2D si es numérico
        xb_num = expr_to_finite_float(x_bar)
        yb_num = expr_to_finite_float(y_bar)
        if graph_data_list and xb_num is not None and yb_num is not None:
            graph_data_list.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": "Centroide (x̄, ȳ)",
                    "x": [xb_num],
                    "y": [yb_num],
                    "marker": {"size": 10, "color": "#DC2626", "symbol": "x"},
                }
            )

        steps = [
            *mass_ev.steps,
            EducationalStep(
                "mci_centroid_2d",
                "Primeros momentos y centroide (x̄, ȳ)",
                "Calculamos M_y = ∬ x·ρ dA, M_x = ∬ y·ρ dA y dividimos por M > 0. "
                "Consistencia dimensional: [M] = M, [x̄, ȳ] = L.",
                rf"M_y = {sp.latex(my)},\quad M_x = {sp.latex(mx)}",
                rf"(\bar{{x}}, \bar{{y}}) = {format_vector_latex(centroid_vec)}",
            ),
            EducationalStep(
                "mci_inertia_2d",
                "Momentos de inercia I_x, I_y e I_0",
                "Evaluamos I_x = ∬ y²·ρ dA, I_y = ∬ x²·ρ dA y el momento polar "
                "I_0 = I_x + I_y = ∬ (x² + y²)·ρ dA. Dimensión: [I] = M·L².",
                rf"I_x = {sp.latex(ix)},\quad I_y = {sp.latex(iy)}",
                rf"I_0 = I_x + I_y = {sp.latex(i0)}",
            ),
        ]

        related = (
            ResultItem(
                value=MathPayload(
                    canonical_text=format_vector_canonical(centroid_vec),
                    latex=format_vector_latex(centroid_vec),
                ),
                label="Centroide (x̄, ȳ)",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(my), latex=sp.latex(my)),
                label="Momento M_y (∬ x·ρ dA)",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(mx), latex=sp.latex(mx)),
                label="Momento M_x (∬ y·ρ dA)",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(ix), latex=sp.latex(ix)),
                label="Momento de inercia I_x",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(iy), latex=sp.latex(iy)),
                label="Momento de inercia I_y",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(i0), latex=sp.latex(i0)),
                label="Momento polar I_0 = I_x + I_y",
            ),
        )
    else:
        if {"x", "y", "z"} == set(by_name):
            x_sym, y_sym, z_sym = by_name["x"], by_name["y"], by_name["z"]
        else:
            x_sym, y_sym, z_sym = bounds[2].var, bounds[1].var, bounds[0].var

        myz, w1 = _eval_moment_or_none(x_sym * rho, bounds, "mci_myz")
        mxz, w2 = _eval_moment_or_none(y_sym * rho, bounds, "mci_mxz")
        mxy, w3 = _eval_moment_or_none(z_sym * rho, bounds, "mci_mxy")
        ix, w4 = _eval_moment_or_none((y_sym**2 + z_sym**2) * rho, bounds, "mci_ix3")
        iy, w5 = _eval_moment_or_none((x_sym**2 + z_sym**2) * rho, bounds, "mci_iy3")
        iz, w6 = _eval_moment_or_none((x_sym**2 + y_sym**2) * rho, bounds, "mci_iz3")
        warnings.extend((*w1, *w2, *w3, *w4, *w5, *w6))
        if None in (myz, mxz, mxy, ix, iy, iz):
            return _unevaluated_result(
                rho,
                bounds,
                label="Masa, centroide e inercia 3D (sin forma cerrada)",
                steps=list(mass_ev.steps),
                warnings=warnings,
                graph_data=tuple(graph_data_list),
            )
        assert myz is not None and mxz is not None and mxy is not None
        assert ix is not None and iy is not None and iz is not None

        x_bar = _simplify_expr(myz / mass)
        y_bar = _simplify_expr(mxz / mass)
        z_bar = _simplify_expr(mxy / mass)
        i0 = _simplify_expr((ix + iy + iz) / 2)
        centroid_vec = sp.Matrix([x_bar, y_bar, z_bar])

        i0_direct, _ = _eval_moment_or_none(
            (x_sym**2 + y_sym**2 + z_sym**2) * rho, bounds, "mci_i03"
        )
        verified = (
            i0_direct is not None
            and exact_zero_check(i0 - i0_direct) is True
        )

        xb_n = expr_to_finite_float(x_bar)
        yb_n = expr_to_finite_float(y_bar)
        zb_n = expr_to_finite_float(z_bar)
        if (
            graph_data_list
            and xb_n is not None
            and yb_n is not None
            and zb_n is not None
        ):
            graph_data_list.append(
                {
                    "type": "scatter3d",
                    "mode": "markers",
                    "name": "Centroide (x̄, ȳ, z̄)",
                    "x": [xb_n],
                    "y": [yb_n],
                    "z": [zb_n],
                    "marker": {"size": 7, "color": "#DC2626"},
                }
            )

        steps = [
            *mass_ev.steps,
            EducationalStep(
                "mci_centroid_3d",
                "Centroide tridimensional (x̄, ȳ, z̄)",
                "Dividimos los primeros momentos M_yz, M_xz, M_xy entre M > 0. "
                "Consistencia dimensional: [M] = M, [x̄, ȳ, z̄] = L.",
                rf"M_{{yz}}={sp.latex(myz)},\; M_{{xz}}={sp.latex(mxz)},\; "
                rf"M_{{xy}}={sp.latex(mxy)}",
                rf"(\bar{{x}}, \bar{{y}}, \bar{{z}}) = "
                rf"{format_vector_latex(centroid_vec)}",
            ),
            EducationalStep(
                "mci_inertia_3d",
                "Momentos de inercia I_x, I_y, I_z e I_0",
                "Evaluamos la inercia respecto a cada eje coordenado y el origen "
                "I_0 = (I_x + I_y + I_z)/2. Dimensión: [I] = M·L².",
                rf"I_x={sp.latex(ix)},\; I_y={sp.latex(iy)},\; I_z={sp.latex(iz)}",
                rf"I_0 = {sp.latex(i0)}",
            ),
        ]

        related = (
            ResultItem(
                value=MathPayload(
                    canonical_text=format_vector_canonical(centroid_vec),
                    latex=format_vector_latex(centroid_vec),
                ),
                label="Centroide (x̄, ȳ, z̄)",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(ix), latex=sp.latex(ix)),
                label="Momento de inercia I_x",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(iy), latex=sp.latex(iy)),
                label="Momento de inercia I_y",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(iz), latex=sp.latex(iz)),
                label="Momento de inercia I_z",
            ),
            ResultItem(
                value=MathPayload(canonical_text=str(i0), latex=sp.latex(i0)),
                label="Momento polar I_0",
            ),
        )

    return VectorWorkedResult(
        canonical_text=str(mass),
        latex=sp.latex(mass),
        label="Masa total M",
        steps=tuple(steps),
        related=related,
        verification=VERIFIED_OK if verified else None,
        warnings=tuple(warnings),
        graph_data=tuple(graph_data_list),
    )
