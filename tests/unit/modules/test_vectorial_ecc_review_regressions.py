"""Regresiones verificadas de los agentes ECC `code-reviewer` y `security-reviewer`."""

from __future__ import annotations

import json

import pytest
import sympy as sp

from src.application.build_math_runtime import build_math_runtime
from src.domain.errors import StructuredMathError
from src.domain.math_types.plot_builders import (
    build_curve_plot,
    build_surface_plot,
    build_vector_field_plot,
)
from src.domain.responses import ResolutionStatus
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


def test_security_blocks_chained_powers_symbolic_cancel_and_complex_power() -> None:
    parser = MathParser()
    adapter = SympyAdapter()

    for payload in (
        "((9^99)^99)^99",
        "2^(10^6 + x - x)",
        "99999999999999999999999999999999999999999999999999^100",
        "2^((-1)^((-2)^0.5))",
    ):
        with pytest.raises((StructuredMathError, ValueError)):
            ast = parser.parse(payload)
            adapter.ast_to_sympy(ast)


def test_security_enforces_max_structured_depth() -> None:
    parser = MathParser()
    with pytest.raises(StructuredMathError):
        parser.parse("[[[[[--------------x]]]]]", structured=True)


def test_plot_builders_never_emit_inf_or_nan_on_extreme_inputs() -> None:
    u, v = sp.symbols("u v", real=True)
    x, y = sp.symbols("x y", real=True)
    t = sp.Symbol("t", real=True)

    surf = build_surface_plot(
        sp.Matrix([u, v + 1e308, u**2]), u, v, (0.0, 1.0), (1.0, 1e308)
    )
    json.dumps(surf, allow_nan=False)

    vf = build_vector_field_plot(
        sp.Matrix([-y, x]), (x, y), ((-1e308, 1e308), (-1e308, 1e308))
    )
    json.dumps(vf, allow_nan=False)

    cur = build_curve_plot(
        sp.Matrix([1e308 * t, t]),
        t,
        0.0,
        1.0,
        t0=1.0,
        velocity=sp.Matrix([1e308, sp.Integer(1)]),
    )
    json.dumps(cur, allow_nan=False)


def test_cr1_absolute_extrema_rejects_interior_singularity() -> None:
    rt = build_math_runtime()
    res = rt.execute(
        "[1/(x^2 + y^2), [x, y], [[-1, 1], [-1, 1]]]",
        "multivariable_analysis",
        {"operation": "absolute_extrema"},
    )
    assert res.status == ResolutionStatus.INVALID_INPUT


def test_cr2_multivar_limit_does_not_falsely_prove_unsound_angular_denom() -> None:
    rt = build_math_runtime()
    res = rt.execute(
        "[x*(x^2 + y^2)/(2*(x^2 + y^2) - sqrt(x^2 + y^2)*abs(3*y + 4*x)), "
        "[x, y], [0, 0]]",
        "multivariable_analysis",
        {"operation": "multivar_limit"},
    )
    assert res.status != ResolutionStatus.SUCCESS or "0" not in (
        res.calculation.primary_result.value.canonical_text
        if res.calculation and res.calculation.primary_result
        else ""
    )


def test_cr3_change_of_variables_detects_near_boundary_jacobian_sign_flip() -> None:
    rt = build_math_runtime()
    res = rt.execute(
        "[1, [u*(u - 19/10), v], [u, 0, 1], [v, 0, 1]]",
        "multiple_integrals",
        {"operation": "change_of_variables"},
    )
    assert res.calculation is not None and res.calculation.primary_result is not None
    val = float(sp.sympify(res.calculation.primary_result.value.canonical_text))
    assert abs(val - 0.905) < 1e-6


def test_cr4_quadrics_float_zero_noise_classifies_as_cylinder_not_ellipsoid() -> None:
    rt = build_math_runtime()
    res = rt.execute(
        "(x + 2*y + 3*z)^2 + 0.0000000001*(x - y + z)^2 = 1",
        "quadrics",
        {"operation": "classify_quadric"},
    )
    assert res.calculation is not None and res.calculation.primary_result is not None
    assert "Cilindro" in res.calculation.primary_result.value.canonical_text


def test_cr5_and_cr10_frenet_nonregular_and_onesided_curve_limit() -> None:
    rt = build_math_runtime()
    frenet = rt.execute(
        "[[t^2, t^2], t]",
        "vector_functions",
        {"operation": "frenet_frame"},
    )
    assert frenet.status == ResolutionStatus.INVALID_INPUT

    lim = rt.execute(
        "[[sqrt(t), t], t, 0]",
        "vector_functions",
        {"operation": "curve_limit"},
    )
    assert lim.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert any("lateral" in w.lower() for w in lim.warnings)


def test_cr6_3d_vortex_around_x_axis_is_detected_as_non_conservative() -> None:
    rt = build_math_runtime()
    res = rt.execute(
        "[0, -z/(y^2 + z^2), y/(y^2 + z^2)]",
        "vector_fields",
        {"operation": "conservative_potential"},
    )
    assert res.calculation is not None and res.calculation.primary_result is not None
    assert "No globalmente conservativo" in (
        res.calculation.primary_result.value.canonical_text
    )


def test_cr7_and_cr9_gauss_box_and_singular_surface_pt() -> None:
    rt = build_math_runtime()
    gauss = rt.execute(
        "[[x, y, z], [[0, 1], [0, 1 - x], [0, 1]]]",
        "surface_integrals",
        {"operation": "gauss_divergence"},
    )
    assert gauss.status == ResolutionStatus.INVALID_INPUT

    surf = rt.execute(
        "[[u, v, 1/(u - 1)^2], [u, v], [1, 0]]",
        "surface_integrals",
        {"operation": "surface_analysis"},
    )
    assert surf.status == ResolutionStatus.INVALID_INPUT
