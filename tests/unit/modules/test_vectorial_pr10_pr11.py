"""Pruebas unitarias exhaustivas para PR10–PR11 (CAM-01 a CAM-07)."""

from __future__ import annotations

import json

import pytest
import sympy as sp

from src.domain.errors import StructuredMathError
from src.domain.modules.vector_fields import CATALOG_OPS, VectorFieldsModule
from src.domain.responses import ResolutionStatus, SolutionResponse
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter

X, Y, Z = sp.symbols("x y z", real=True)


def _solve(expression: str, operation: str) -> SolutionResponse:
    parser = MathParser()
    adapter = SympyAdapter()
    module = VectorFieldsModule(adapter)
    ast_node = parser.parse(expression, structured=True)
    return module.solve(ast_node, {"operation": operation})


def _assert_json_strict(resp: SolutionResponse) -> None:
    dumped = json.dumps(resp.graph_data, allow_nan=False)
    assert isinstance(dumped, str)


def _related_map(resp: SolutionResponse) -> dict[str, str]:
    assert resp.calculation is not None
    return {
        item.label: item.value.canonical_text
        for item in resp.calculation.related_results
    }


def _expr_equal(canonical_text: str, expected: sp.Expr) -> bool:
    parser = MathParser()
    adapter = SympyAdapter()
    parsed = adapter.ast_to_sympy(parser.parse(canonical_text.replace("**", "^")))
    return sp.simplify(parsed - expected) == 0


# === CAM-01 (+ CAM-07): Análisis de campo vectorial ===


def test_cam01_divergence_and_curl_3d_mandatory() -> None:
    res_div = _solve("[x^2, y^2, z^2]", "field_analysis")
    assert res_div.status == ResolutionStatus.SUCCESS
    assert res_div.verification == "Verificado matemáticamente con éxito."
    rel = _related_map(res_div)
    assert _expr_equal(rel["Divergencia (div F)"], 2 * X + 2 * Y + 2 * Z)
    assert rel["Rotacional (rot F)"] == "(0, 0, 0)"
    assert res_div.graph_data
    assert any(tr.get("type") == "cone" for tr in res_div.graph_data)
    _assert_json_strict(res_div)

    res_curl = _solve("[-y, x, 0]", "field_analysis")
    assert res_curl.status == ResolutionStatus.SUCCESS
    assert res_curl.verification == "Verificado matemáticamente con éxito."
    rel_c = _related_map(res_curl)
    assert rel_c["Divergencia (div F)"] == "0"
    assert rel_c["Rotacional (rot F)"] == "(0, 0, 2)"
    assert "Localmente solenoidal" in rel_c["Clasificación del campo"]
    _assert_json_strict(res_curl)


def test_cam01_2d_with_point_and_punctured_warning() -> None:
    res_pt = _solve("[[x*y, y^2], [2, 3]]", "field_analysis")
    assert res_pt.status == ResolutionStatus.SUCCESS
    rel = _related_map(res_pt)
    assert _expr_equal(rel["Divergencia (div F)"], 3 * Y)
    assert _expr_equal(rel["Rotacional escalar (∂Q/∂x − ∂P/∂y)"], -X)
    assert rel["div F en (2, 3)"] == "9"
    assert rel["rot F en (2, 3)"] == "-2"
    assert rel["F en (2, 3)"] == "(6, 9)"
    _assert_json_strict(res_pt)

    # Campo vórtice perforado: rot F = 0 localmente,
    # NUNCA debe afirmar conservatividad global
    vortex = _solve("[-y/(x^2 + y^2), x/(x^2 + y^2)]", "field_analysis")
    assert vortex.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert vortex.warnings
    rel_v = _related_map(vortex)
    assert rel_v["Rotacional escalar (∂Q/∂x − ∂P/∂y)"] == "0"
    assert "sin garantía global" in rel_v["Clasificación del campo"]
    assert "Singularidades excluidas del dominio" in rel_v
    _assert_json_strict(vortex)

    # Evaluar en singularidad (0, 0) debe ser rechazado
    at_sing = _solve("[[-y/(x^2 + y^2), x/(x^2 + y^2)], [0, 0]]", "field_analysis")
    assert at_sing.status == ResolutionStatus.INVALID_INPUT


# === CAM-02 (+ CAM-07): Conservatividad y potencial escalar ===


def test_cam02_conservative_2d_and_3d_with_equipotentials() -> None:
    res2d = _solve("[2*x, 2*y]", "conservative_potential")
    assert res2d.status == ResolutionStatus.SUCCESS
    assert res2d.verification == "Verificado matemáticamente con éxito."
    assert res2d.calculation and res2d.calculation.primary_result
    text = res2d.calculation.primary_result.value.canonical_text
    assert text.endswith("+ C")
    phi_part = text[:-3].strip()
    assert _expr_equal(phi_part, X**2 + Y**2)
    trace_types = {tr.get("type") for tr in res2d.graph_data}
    assert {"contour", "scatter"}.issubset(trace_types)
    _assert_json_strict(res2d)

    res3d = _solve("[2*x*y, x^2 + z, y]", "conservative_potential")
    assert res3d.status == ResolutionStatus.SUCCESS
    assert res3d.verification == "Verificado matemáticamente con éxito."
    assert res3d.calculation and res3d.calculation.primary_result
    phi3_part = res3d.calculation.primary_result.value.canonical_text[:-3].strip()
    assert _expr_equal(phi3_part, X**2 * Y + Y * Z)
    _assert_json_strict(res3d)


def test_cam02_punctured_vortex_counterexample_and_non_conservative() -> None:
    # Contraejemplo §13.2: rot F = 0 en R^2\{0}, pero ∮ F·dr = 2*pi != 0
    vortex = _solve("[-y/(x^2 + y^2), x/(x^2 + y^2)]", "conservative_potential")
    assert vortex.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert vortex.verification == "Verificado matemáticamente con éxito."
    assert vortex.warnings
    assert vortex.calculation and vortex.calculation.primary_result
    primary = vortex.calculation.primary_result.value.canonical_text
    assert "No globalmente conservativo" in primary
    assert "2*pi" in primary
    rel = _related_map(vortex)
    assert rel["Rotacional en el dominio"] == "0"
    assert rel["Singularidad detectada"] == "(0, 0)"
    assert rel["Circulación ∮ F·dr alrededor de la singularidad"] == "2*pi"
    # No debe incluir contorno de potencial global inexistente
    assert all(tr.get("type") != "contour" for tr in vortex.graph_data)
    _assert_json_strict(vortex)

    # También detecta obstrucción en R^3 \ {eje z}
    vortex_3d = _solve(
        "[-y/(x^2 + y^2), x/(x^2 + y^2), 0]", "conservative_potential"
    )
    assert vortex_3d.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    rel_3d = _related_map(vortex_3d)
    assert rel_3d["Circulación ∮ F·dr alrededor de la singularidad"] == "2*pi"

    # Campo radial en dominio perforado SÍ tiene potencial global ln(x^2+y^2)/2 (∮ = 0)
    radial = _solve("[x/(x^2 + y^2), y/(x^2 + y^2)]", "conservative_potential")
    assert radial.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert radial.verification == "Verificado matemáticamente con éxito."
    assert radial.warnings
    assert radial.calculation and radial.calculation.primary_result
    assert "log" in radial.calculation.primary_result.value.canonical_text

    # Campo claramente no conservativo (rot != 0)
    non_cons = _solve("[-y, x]", "conservative_potential")
    assert non_cons.status == ResolutionStatus.SUCCESS
    assert non_cons.calculation and non_cons.calculation.primary_result
    assert "No conservativo" in non_cons.calculation.primary_result.value.canonical_text


# === CAM-03: Integral de línea escalar ===


def test_cam03_scalar_line_integral_and_orientation_invariance() -> None:
    circle = _solve("[1, [cos(t), sin(t)], [t, 0, 2*pi]]", "scalar_line_integral")
    assert circle.status == ResolutionStatus.SUCCESS
    assert circle.calculation and circle.calculation.primary_result
    assert circle.calculation.primary_result.value.canonical_text == "2*pi"
    assert circle.verification == "Verificado matemáticamente con éxito."
    assert circle.graph_data
    _assert_json_strict(circle)

    # Reversión de límites mantiene ds >= 0 (independiente de orientación)
    rev = _solve("[1, [cos(t), sin(t)], [t, 2*pi, 0]]", "scalar_line_integral")
    assert rev.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert rev.warnings
    assert rev.calculation and rev.calculation.primary_result
    assert rev.calculation.primary_result.value.canonical_text == "2*pi"

    seg = _solve("[x, [t, 0], [t, 0, 1]]", "scalar_line_integral")
    assert seg.status == ResolutionStatus.SUCCESS
    assert seg.calculation and seg.calculation.primary_result
    assert seg.calculation.primary_result.value.canonical_text == "1/2"
    rel_seg = _related_map(seg)
    assert "(2/3, 0)" in rel_seg.values()

    # Hélice 3D
    helix = _solve("[z, [cos(t), sin(t), t], [t, 0, 2*pi]]", "scalar_line_integral")
    assert helix.status == ResolutionStatus.SUCCESS
    assert helix.calculation and helix.calculation.primary_result
    assert _expr_equal(
        helix.calculation.primary_result.value.canonical_text,
        2 * sp.sqrt(2) * sp.pi**2,
    )
    _assert_json_strict(helix)

    # Singularidad sobre la curva rechazada
    bad = _solve("[1/x, [t, 0], [t, 0, 1]]", "scalar_line_integral")
    assert bad.status == ResolutionStatus.INVALID_INPUT


# === CAM-04: Integral de línea vectorial ===


def test_cam04_vector_line_integral_orientation_and_piecewise() -> None:
    ccw = _solve("[[-y, x], [cos(t), sin(t)], [t, 0, 2*pi]]", "vector_line_integral")
    assert ccw.status == ResolutionStatus.SUCCESS
    assert ccw.calculation and ccw.calculation.primary_result
    assert ccw.calculation.primary_result.value.canonical_text == "2*pi"
    assert ccw.verification == "Verificado matemáticamente con éxito."
    assert _related_map(ccw)["Curva cerrada"] == "Cerrada"
    _assert_json_strict(ccw)

    # Invertir límites invierte estrictamente el signo
    cw_limits = _solve(
        "[[-y, x], [cos(t), sin(t)], [t, 2*pi, 0]]", "vector_line_integral"
    )
    assert cw_limits.status == ResolutionStatus.SUCCESS
    assert cw_limits.calculation and cw_limits.calculation.primary_result
    assert cw_limits.calculation.primary_result.value.canonical_text == "-2*pi"

    # Invertir parametrización también invierte el signo
    cw_param = _solve(
        "[[-y, x], [cos(-t), sin(-t)], [t, 0, 2*pi]]", "vector_line_integral"
    )
    assert cw_param.status == ResolutionStatus.SUCCESS
    assert cw_param.calculation and cw_param.calculation.primary_result
    assert cw_param.calculation.primary_result.value.canonical_text == "-2*pi"

    # Curva por tramos: (0,0)->(1,0)->(1,1) para F=(x, y) da 1/2 + 1/2 = 1
    piecewise = _solve(
        "[[x, y], [[[t, 0], [t, 0, 1]], [[1, t], [t, 0, 1]]]]",
        "vector_line_integral",
    )
    assert piecewise.status == ResolutionStatus.SUCCESS
    assert piecewise.calculation and piecewise.calculation.primary_result
    assert piecewise.calculation.primary_result.value.canonical_text == "1"
    _assert_json_strict(piecewise)

    # 3D
    line3d = _solve(
        "[[y, x, z], [t, t^2, t], [t, 0, 1]]", "vector_line_integral"
    )
    assert line3d.status == ResolutionStatus.SUCCESS
    assert line3d.calculation and line3d.calculation.primary_result
    assert line3d.calculation.primary_result.value.canonical_text == "3/2"

    # Trayectoria que cruza singularidad en (0, 0)
    bad = _solve(
        "[[-y/(x^2 + y^2), x/(x^2 + y^2)], [t, 0], [t, -1, 1]]",
        "vector_line_integral",
    )
    assert bad.status == ResolutionStatus.INVALID_INPUT


# === CAM-05: Teorema Fundamental de Integrales de Línea (FTLI) ===


def test_cam05_ftli_endpoints_comparative_and_guards() -> None:
    res = _solve("[[2*x, 2*y], [0, 0], [1, 2]]", "ftli")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text == "5"
    _assert_json_strict(res)

    # Curva cerrada A == B -> 0
    closed = _solve("[[2*x, 2*y], [1, 2], [1, 2]]", "ftli")
    assert closed.status == ResolutionStatus.SUCCESS
    assert closed.calculation and closed.calculation.primary_result
    assert closed.calculation.primary_result.value.canonical_text == "0"

    # Modo comparativo [F, r(t), [t, a, b]]: coincide φ(B)-φ(A) con integral directa
    comp = _solve("[[2*x, 2*y], [t, 2*t], [t, 0, 1]]", "ftli")
    assert comp.status == ResolutionStatus.SUCCESS
    assert comp.verification == "Verificado matemáticamente con éxito."
    assert comp.calculation and comp.calculation.primary_result
    assert comp.calculation.primary_result.value.canonical_text == "5"
    assert _related_map(comp)["Integral de línea directa ∫ F·dr"] == "5"
    _assert_json_strict(comp)

    # 3D FTLI
    res3d = _solve("[[2*x, 2*y, 2*z], [0, 0, 0], [1, 2, 3]]", "ftli")
    assert res3d.status == ResolutionStatus.SUCCESS
    assert res3d.calculation and res3d.calculation.primary_result
    assert res3d.calculation.primary_result.value.canonical_text == "14"

    # Rechaza campos no conservativos y vórtice perforado
    assert _solve("[[-y, x], [0, 0], [1, 2]]", "ftli").status == (
        ResolutionStatus.INVALID_INPUT
    )
    assert (
        _solve("[[-y/(x^2 + y^2), x/(x^2 + y^2)], [1, 0], [0, 1]]", "ftli").status
        == ResolutionStatus.INVALID_INPUT
    )
    # Rechaza extremo sobre singularidad
    assert (
        _solve("[[x/(x^2 + y^2), y/(x^2 + y^2)], [0, 0], [1, 0]]", "ftli").status
        == ResolutionStatus.INVALID_INPUT
    )


# === CAM-06: Teorema de Green ===


def test_cam06_greens_theorem_disk_rectangle_type1_and_singularity_block() -> None:
    # §13.2 disco unitario con [-y/2, x/2] -> pi (doble integral + frontera directa)
    disk = _solve("[[-y/2, x/2], [0, 0, 1]]", "greens_theorem")
    assert disk.status == ResolutionStatus.SUCCESS
    assert disk.verification == "Verificado matemáticamente con éxito."
    assert disk.calculation and disk.calculation.primary_result
    assert disk.calculation.primary_result.value.canonical_text == "pi"
    rel = _related_map(disk)
    assert rel["Verificación directa sobre ∂D"] == "pi"
    assert rel["Flujo de Green ∮ (P dy − Q dx)"] == "0"
    assert disk.graph_data
    _assert_json_strict(disk)

    # Orientación horaria (-1) invierte signo
    disk_cw = _solve("[[-y/2, x/2], [0, 0, 1], -1]", "greens_theorem")
    assert disk_cw.status == ResolutionStatus.SUCCESS
    assert disk_cw.calculation and disk_cw.calculation.primary_result
    assert disk_cw.calculation.primary_result.value.canonical_text == "-pi"
    assert _related_map(disk_cw)["Verificación directa sobre ∂D"] == "-pi"

    # Rectángulo: circulación y flujo simultáneos
    rect = _solve("[[0, x^2], [[0, 1], [0, 2]]]", "greens_theorem")
    assert rect.status == ResolutionStatus.SUCCESS
    assert rect.verification == "Verificado matemáticamente con éxito."
    assert rect.calculation and rect.calculation.primary_result
    assert rect.calculation.primary_result.value.canonical_text == "2"
    assert _related_map(rect)["Verificación directa sobre ∂D"] == "2"

    rect_flux = _solve("[[x, y], [[0, 2], [0, 3]]]", "greens_theorem")
    assert rect_flux.status == ResolutionStatus.SUCCESS
    assert rect_flux.calculation and rect_flux.calculation.primary_result
    assert rect_flux.calculation.primary_result.value.canonical_text == "0"
    assert _related_map(rect_flux)["Flujo de Green ∮ (P dy − Q dx)"] == "12"
    _assert_json_strict(rect_flux)

    # Región Tipo I: triángulo 0 <= y <= x, 0 <= x <= 1
    tri = _solve("[[0, x], [[y, 0, x], [x, 0, 1]]]", "greens_theorem")
    assert tri.status == ResolutionStatus.SUCCESS
    assert tri.calculation and tri.calculation.primary_result
    assert tri.calculation.primary_result.value.canonical_text == "1/2"
    _assert_json_strict(tri)

    # CRÍTICO §13.2: vórtice sobre disco que contiene (0,0) DEBE ser rechazado
    blocked_disk = _solve(
        "[[-y/(x^2 + y^2), x/(x^2 + y^2)], [0, 0, 1]]", "greens_theorem"
    )
    assert blocked_disk.status == ResolutionStatus.INVALID_INPUT
    assert blocked_disk.error and "singularidad" in blocked_disk.error.lower()

    # Vórtice en rectángulo que contiene (0,0) también rechazado
    blocked_rect = _solve(
        "[[-y/(x^2 + y^2), x/(x^2 + y^2)], [[-1, 1], [-1, 1]]]", "greens_theorem"
    )
    assert blocked_rect.status == ResolutionStatus.INVALID_INPUT

    # Vórtice en disco ALEJADO del origen [3, 0, 1] SÍ es válido -> 0
    safe_disk = _solve(
        "[[-y/(x^2 + y^2), x/(x^2 + y^2)], [3, 0, 1]]", "greens_theorem"
    )
    assert safe_disk.status == ResolutionStatus.SUCCESS
    assert safe_disk.calculation and safe_disk.calculation.primary_result
    assert safe_disk.calculation.primary_result.value.canonical_text == "0"

    # Singularidad no aislada (1/x en disco con x=0) rechazada
    blocked_line = _solve("[[1/x, 0], [0, 0, 1]]", "greens_theorem")
    assert blocked_line.status == ResolutionStatus.INVALID_INPUT


# === CAM-07: Gráfico de campo vectorial 2D/3D ===


def test_cam07_field_plot_2d_3d_and_bounds() -> None:
    p2d = _solve("[2*x, 2*y]", "field_plot")
    assert p2d.status == ResolutionStatus.SUCCESS
    trace_types = {tr.get("type") for tr in p2d.graph_data}
    assert {"contour", "scatter"}.issubset(trace_types)
    _assert_json_strict(p2d)

    p2d_range = _solve("[[-y, x], [-2, 2]]", "field_plot")
    assert p2d_range.status == ResolutionStatus.SUCCESS
    assert any(tr.get("type") == "scatter" for tr in p2d_range.graph_data)
    _assert_json_strict(p2d_range)

    p3d = _solve("[x, y, z]", "field_plot")
    assert p3d.status == ResolutionStatus.SUCCESS
    assert any(tr.get("type") == "cone" for tr in p3d.graph_data)
    _assert_json_strict(p3d)

    bad_range = _solve("[[-y, x], [3, -3]]", "field_plot")
    assert bad_range.status == ResolutionStatus.INVALID_INPUT


# === Catálogo, MathParser y seguridad ===


@pytest.mark.parametrize(("op_name", "entry"), list(CATALOG_OPS.items()))
def test_catalog_ops_parse_and_execute_cleanly(
    op_name: str, entry: tuple[str, str, str]
) -> None:
    title, instruction, example = entry
    assert title and instruction and example
    parser = MathParser()
    adapter = SympyAdapter()
    module = VectorFieldsModule(adapter)
    ast_node = parser.parse(example, structured=True)
    resp = module.solve(ast_node, {"operation": op_name})
    assert resp.status in (
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    )
    assert resp.calculation and resp.calculation.primary_result
    assert resp.procedure and resp.procedure.steps
    assert resp.graph_data
    _assert_json_strict(resp)


def test_vector_fields_rejects_unsafe_input() -> None:
    parser = MathParser()
    with pytest.raises((StructuredMathError, ValueError)):
        parser.parse("[__import__('os').system('echo pwn'), 1]", structured=True)
