"""Pruebas unitarias e integración para PR14–PR15 (ADV-01 a ADV-03)."""

from __future__ import annotations

import pytest
import sympy as sp

from src.domain.modules.differential_forms import (
    CATALOG_OPS,
    DifferentialFormsModule,
)
from src.domain.modules.differential_forms.forms import (
    VERIFIED_OK,
    DifferentialForm,
    exterior_d,
    pullback,
    wedge,
)
from src.domain.modules.differential_forms.maxwell import SCOPE_DISCLAIMER
from src.domain.responses import ResolutionStatus
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


def _solve(expression: str, operation: str):
    parser = MathParser()
    adapter = SympyAdapter()
    module = DifferentialFormsModule(adapter)
    ast = parser.parse(expression, structured=True)
    return module.solve(ast, {"operation": operation})


# === ADV-01: Núcleo de álgebra exterior pura ===


def test_adv01_core_exterior_algebra_identities() -> None:
    x, y, z = (sp.Symbol(n, real=True) for n in ("x", "y", "z"))
    one, zero = sp.Integer(1), sp.Integer(0)
    dx = DifferentialForm.from_components(3, 1, [one, zero, zero])
    dy = DifferentialForm.from_components(3, 1, [zero, one, zero])
    dz = DifferentialForm.from_components(3, 1, [zero, zero, one])

    # Antisimetría dx∧dy = -dy∧dx y dx∧dx = 0
    assert wedge(dx, dy).equals(wedge(dy, dx).scale(sp.Integer(-1)))
    assert wedge(dx, dx).is_zero()
    assert wedge(wedge(dx, dy), dz).format_canonical() == "dx∧dy∧dz"

    # Orden cíclico de Hodge en R³: d(1-forma) = rotacional, d(2-forma) = divergencia
    omega1 = DifferentialForm.from_components(3, 1, [y * z, x * z + y, x * y + z**2])
    d_omega1 = exterior_d(omega1)
    assert d_omega1.to_components() == (
        sp.simplify(sp.diff(x * y + z**2, y) - sp.diff(x * z + y, z)),
        sp.simplify(sp.diff(y * z, z) - sp.diff(x * y + z**2, x)),
        sp.simplify(sp.diff(x * z + y, x) - sp.diff(y * z, y)),
    )
    assert exterior_d(d_omega1).is_zero()

    omega2 = DifferentialForm.from_components(3, 2, [x**2, y**3, x * z])
    d_omega2 = exterior_d(omega2)
    assert d_omega2.to_components() == (sp.simplify(2 * x + 3 * y**2 + x),)
    assert exterior_d(d_omega2).is_zero()

    # Pullback + naturalidad d(F*ω) = F*(dω)
    r, t = sp.Symbol("r", real=True), sp.Symbol("t", real=True)
    w_r2 = DifferentialForm.from_components(2, 1, [-y, x], (x, y))
    polar = (r * sp.cos(t), r * sp.sin(t))
    pb_w = pullback(w_r2, polar, (x, y), (r, t))
    assert pb_w.format_canonical() == "r**2 dt"
    assert exterior_d(pb_w).equals(pullback(exterior_d(w_r2), polar, (x, y), (r, t)))


def test_adv01_wedge_product_operations() -> None:
    # Abreviatura 1-formas en R²
    res_xy = _solve("[[1, 0], [0, 1]]", "wedge_product")
    assert res_xy.status == ResolutionStatus.SUCCESS
    assert res_xy.calculation and res_xy.calculation.primary_result
    assert res_xy.calculation.primary_result.value.canonical_text == "dx∧dy"
    assert res_xy.verification == VERIFIED_OK

    res_yx = _solve("[[0, 1], [1, 0]]", "wedge_product")
    assert res_yx.status == ResolutionStatus.SUCCESS
    assert res_yx.calculation and res_yx.calculation.primary_result
    assert res_yx.calculation.primary_result.value.canonical_text == "-dx∧dy"

    # α ∧ α = 0 para 1-forma
    res_self = _solve("[[x, y], [x, y]]", "wedge_product")
    assert res_self.status == ResolutionStatus.SUCCESS
    assert res_self.calculation and res_self.calculation.primary_result
    assert res_self.calculation.primary_result.value.canonical_text == "0"

    # Abreviatura 1-formas en R³ (base cíclica de Hodge)
    res_3d = _solve("[[0, 0, 1], [1, 0, 0]]", "wedge_product")
    assert res_3d.status == ResolutionStatus.SUCCESS
    assert res_3d.calculation and res_3d.calculation.primary_result
    assert res_3d.calculation.primary_result.value.canonical_text == "dz∧dx"

    # Explícito: 1-forma ∧ 2-forma en R³ -> producto punto * dx∧dy∧dz
    res_12 = _solve("[[1, 2, 3], [4, 5, 6], [3, 1, 2]]", "wedge_product")
    assert res_12.status == ResolutionStatus.SUCCESS
    assert res_12.calculation and res_12.calculation.primary_result
    assert res_12.calculation.primary_result.value.canonical_text == "32 dx∧dy∧dz"
    assert res_12.verification == VERIFIED_OK

    # Grado total > dim -> 0
    res_over = _solve("[[1, 2], [3], [2, 1, 2]]", "wedge_product")
    assert res_over.status == ResolutionStatus.SUCCESS
    assert res_over.calculation and res_over.calculation.primary_result
    assert res_over.calculation.primary_result.value.canonical_text == "0"


def test_adv01_exterior_derivative_and_poincare_d2_zero() -> None:
    # §13.2: ω = -y dx + x dy -> dω = 2 dx∧dy y d²ω = 0
    res_rot = _solve("[[-y, x], 1]", "exterior_derivative")
    assert res_rot.status == ResolutionStatus.SUCCESS
    assert res_rot.calculation and res_rot.calculation.primary_result
    assert res_rot.calculation.primary_result.value.canonical_text == "2 dx∧dy"
    assert res_rot.verification == VERIFIED_OK
    related_map = {
        item.label: item.value.canonical_text
        for item in res_rot.calculation.related_results
    }
    assert related_map["Identidad de Poincaré d(dω)"] == "0"

    # §13.2: 0-forma f = x^2*y + sin(x*y) -> d(df) = 0
    res_0 = _solve("[x^2*y + sin(x*y), 0]", "exterior_derivative")
    assert res_0.status == ResolutionStatus.SUCCESS
    assert res_0.calculation and res_0.calculation.primary_result
    assert "dx" in res_0.calculation.primary_result.value.canonical_text
    assert "dy" in res_0.calculation.primary_result.value.canonical_text
    assert res_0.verification == VERIFIED_OK
    related_0 = {
        item.label: item.value.canonical_text
        for item in res_0.calculation.related_results
    }
    assert related_0["Identidad de Poincaré d(dω)"] == "0"

    # §13.2: 1-forma [P, Q] -> (Q_x - P_y) dx∧dy
    res_pq = _solve("[[x*y, x^2], 1]", "exterior_derivative")
    assert res_pq.status == ResolutionStatus.SUCCESS
    assert res_pq.calculation and res_pq.calculation.primary_result
    assert res_pq.calculation.primary_result.value.canonical_text == "x dx∧dy"

    # 1-forma en R³ -> rotacional en base cíclica
    res_curl = _solve("[[-y, x, z^2], 1]", "exterior_derivative")
    assert res_curl.status == ResolutionStatus.SUCCESS
    assert res_curl.calculation and res_curl.calculation.primary_result
    assert res_curl.calculation.primary_result.value.canonical_text == "2 dx∧dy"

    # 2-forma en R³ -> divergencia * dx∧dy∧dz
    res_div = _solve("[[x^2, y^2, z^2], 3, 2]", "exterior_derivative")
    assert res_div.status == ResolutionStatus.SUCCESS
    assert res_div.calculation and res_div.calculation.primary_result
    assert (
        res_div.calculation.primary_result.value.canonical_text
        == "(2*x + 2*y + 2*z) dx∧dy∧dz"
    )


def test_adv01_pullback_form_examples() -> None:
    # Pullback de 1-forma [-y, x] bajo r(t) = [cos(t), sin(t)] -> 1 dt = dt
    pb_circle = _solve("[[-y, x], 1, [cos(t), sin(t)], [t]]", "pullback_form")
    assert pb_circle.status == ResolutionStatus.SUCCESS
    assert pb_circle.calculation and pb_circle.calculation.primary_result
    assert pb_circle.calculation.primary_result.value.canonical_text == "dt"
    assert pb_circle.verification == VERIFIED_OK
    comp_map = {
        item.label: item.value.canonical_text
        for item in pb_circle.calculation.related_results
    }
    assert comp_map["Componentes de F*ω"] == "(1)"

    # Pullback de 2-forma [1] bajo polares [r*cos(t), r*sin(t)] -> r dr∧dt
    pb_polar = _solve("[[1], 2, [r*cos(t), r*sin(t)], [r, t]]", "pullback_form")
    assert pb_polar.status == ResolutionStatus.SUCCESS
    assert pb_polar.calculation and pb_polar.calculation.primary_result
    assert pb_polar.calculation.primary_result.value.canonical_text == "r dr∧dt"
    assert pb_polar.verification == VERIFIED_OK

    # Pullback de 1-forma en R³ sobre hélice
    pb_helix = _solve("[[x, y, z], 1, [cos(t), sin(t), t], t]", "pullback_form")
    assert pb_helix.status == ResolutionStatus.SUCCESS
    assert pb_helix.calculation and pb_helix.calculation.primary_result
    assert pb_helix.calculation.primary_result.value.canonical_text == "t dt"


# === ADV-02: Teorema de Stokes generalizado ===


def test_adv02_generalized_stokes_0form_1form_2form() -> None:
    # 0-forma en intervalo 1D (FTC): f(x) = x^3 - 2*x en [1, 3] -> 22
    ftc = _solve("[x^3 - 2*x, [x, 1, 3]]", "generalized_stokes")
    assert ftc.status == ResolutionStatus.SUCCESS
    assert ftc.calculation and ftc.calculation.primary_result
    assert ftc.calculation.primary_result.value.canonical_text == "22"
    assert ftc.verification == VERIFIED_OK

    # 1-forma en disco 2D (Green): [-y, x] en disco centro (0, 0), radio 2 -> 8*pi
    green_disk = _solve("[[-y, x], [0, 0, 2]]", "generalized_stokes")
    assert green_disk.status == ResolutionStatus.SUCCESS
    assert green_disk.calculation and green_disk.calculation.primary_result
    assert green_disk.calculation.primary_result.value.canonical_text == "8*pi"
    assert green_disk.verification == VERIFIED_OK

    # 1-forma en disco desplazado con radio simbólico
    green_sym = _solve("[[-y, x], [1, -2, r]]", "generalized_stokes")
    assert green_sym.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert green_sym.calculation and green_sym.calculation.primary_result
    assert green_sym.calculation.primary_result.value.canonical_text == "2*pi*r**2"
    assert green_sym.verification == VERIFIED_OK

    # 1-forma en rectángulo 2D (Green): [x*y, x^2 + y] en [0, 2] x [0, 3] -> 6
    green_rect = _solve("[[x*y, x^2 + y], [[0, 2], [0, 3]]]", "generalized_stokes")
    assert green_rect.status == ResolutionStatus.SUCCESS
    assert green_rect.calculation and green_rect.calculation.primary_result
    assert green_rect.calculation.primary_result.value.canonical_text == "6"
    assert green_rect.verification == VERIFIED_OK

    # 2-forma en bola 3D (Gauss): [x, y, z] en bola R = 2 -> 32*pi
    gauss_ball = _solve("[[x, y, z], [2]]", "generalized_stokes")
    assert gauss_ball.status == ResolutionStatus.SUCCESS
    assert gauss_ball.calculation and gauss_ball.calculation.primary_result
    assert gauss_ball.calculation.primary_result.value.canonical_text == "32*pi"
    assert gauss_ball.verification == VERIFIED_OK

    # 2-forma en caja 3D (Gauss): [x^2, y^2, z^2] en [0,1]x[0,2]x[0,3] -> 36
    gauss_box = _solve(
        "[[x^2, y^2, z^2], [[0, 1], [0, 2], [0, 3]]]", "generalized_stokes"
    )
    assert gauss_box.status == ResolutionStatus.SUCCESS
    assert gauss_box.calculation and gauss_box.calculation.primary_result
    assert gauss_box.calculation.primary_result.value.canonical_text == "36"
    assert gauss_box.verification == VERIFIED_OK


def test_adv02_generalized_stokes_rejects_unsupported_and_invalid() -> None:
    # Dominio no soportado / no orientable para 1-forma
    bad_domain = _solve("[[-y, x], [1, 2]]", "generalized_stokes")
    assert bad_domain.status == ResolutionStatus.UNSUPPORTED
    assert bad_domain.error

    # Grado/dimensión no soportada (4 componentes)
    bad_dim = _solve("[[x, y, z, t], [1]]", "generalized_stokes")
    assert bad_dim.status == ResolutionStatus.UNSUPPORTED

    # Radio no positivo
    zero_r = _solve("[[-y, x], [0, 0, 0]]", "generalized_stokes")
    assert zero_r.status == ResolutionStatus.INVALID_INPUT

    neg_r = _solve("[[x, y, z], [-2]]", "generalized_stokes")
    assert neg_r.status == ResolutionStatus.INVALID_INPUT

    # Intervalo con orientación invertida en rectángulo
    inv_rect = _solve("[[-y, x], [[2, 0], [0, 1]]]", "generalized_stokes")
    assert inv_rect.status == ResolutionStatus.INVALID_INPUT


# === ADV-03: Inspector de identidades de Maxwell ===


def test_adv03_maxwell_constant_and_plane_wave() -> None:
    # Campos constantes: E = [1, 0, 0], B = [0, 1, 0] -> 4/4 satisfechas
    const_res = _solve("[[1, 0, 0], [0, 1, 0]]", "maxwell_inspector")
    assert const_res.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert SCOPE_DISCLAIMER in const_res.warnings
    assert const_res.calculation and const_res.calculation.primary_result
    assert "4/4" in const_res.calculation.primary_result.value.canonical_text
    assert const_res.verification == VERIFIED_OK

    # Onda electromagnética plana: E = [0, cos(x - c*t), 0], B = [0, 0, cos(x - c*t)/c]
    wave_res = _solve(
        "[[0, cos(x - c*t), 0], [0, 0, cos(x - c*t)/c]]", "maxwell_inspector"
    )
    assert wave_res.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert SCOPE_DISCLAIMER in wave_res.warnings
    assert wave_res.calculation and wave_res.calculation.primary_result
    assert "4/4" in wave_res.calculation.primary_result.value.canonical_text
    assert wave_res.verification == VERIFIED_OK
    related_wave = {
        item.label: item.value.canonical_text
        for item in wave_res.calculation.related_results
    }
    assert related_wave["Gauss eléctrica (∇·E − ρ/ε₀)"] == "0 (satisfecha)"
    assert related_wave["Gauss magnética (∇·B)"] == "0 (satisfecha)"
    assert related_wave["Faraday (∇×E + ∂B/∂t)"] == "(0, 0, 0) (satisfecha)"
    assert (
        related_wave["Ampère–Maxwell (∇×B − μ₀J − μ₀ε₀∂E/∂t)"]
        == "(0, 0, 0) (satisfecha)"
    )


def test_adv03_maxwell_monopole_violation_and_sources() -> None:
    # Monopolo magnético inválido: B = [x, y, z] -> div(B) = 3 != 0
    mono_res = _solve("[[0, 0, 0], [x, y, z]]", "maxwell_inspector")
    assert mono_res.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert SCOPE_DISCLAIMER in mono_res.warnings
    assert any("Gauss magnética" in w and "3" in w for w in mono_res.warnings)
    assert mono_res.calculation and mono_res.calculation.primary_result
    assert "Inconsistente" in mono_res.calculation.primary_result.value.canonical_text
    assert "Gauss magnética" in mono_res.calculation.primary_result.value.canonical_text
    related_mono = {
        item.label: item.value.canonical_text
        for item in mono_res.calculation.related_results
    }
    assert related_mono["Gauss magnética (∇·B)"] == "3 (violada)"

    # Campo electrostático en vacío infiere densidad de carga implícita ρ = 3*ε₀
    charge_res = _solve("[[x, y, z], [0, 0, 0]]", "maxwell_inspector")
    assert charge_res.calculation
    related_charge = {
        item.label: item.value.canonical_text
        for item in charge_res.calculation.related_results
    }
    assert related_charge["Densidad de carga implícita ρ = ε₀(∇·E)"] == "3*epsilon_0"

    # Modo con fuentes explícitas [E, B, rho, J]
    src_ok = _solve("[[0, 0, 0], [0, 0, 1], 0, [0, 0, 0]]", "maxwell_inspector")
    assert src_ok.calculation and src_ok.calculation.primary_result
    assert "4/4" in src_ok.calculation.primary_result.value.canonical_text

    # Dimensión inválida (vector 2D)
    bad_dim = _solve("[[1, 0], [0, 1]]", "maxwell_inspector")
    assert bad_dim.status == ResolutionStatus.INVALID_INPUT


# === Catálogo y seguridad ===


@pytest.mark.parametrize("op_id", list(CATALOG_OPS.keys()))
def test_catalog_ops_parse_and_execute(op_id: str) -> None:
    name, instruction, example = CATALOG_OPS[op_id]
    assert name and instruction and example
    parser = MathParser()
    adapter = SympyAdapter()
    module = DifferentialFormsModule(adapter)
    assert op_id in module.handlers
    ast = parser.parse(example, structured=True)
    resp = module.solve(ast, {"operation": op_id})
    assert resp.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert resp.calculation and resp.calculation.primary_result
    assert resp.calculation.primary_result.value.canonical_text
    assert resp.calculation.primary_result.value.latex
    assert resp.procedure and resp.procedure.steps
