"""Pruebas unitarias para PR02 (VEC-06) y PR03-PR04 (CUR-01..CUR-07)."""

from __future__ import annotations

import json
import math

import pytest
import sympy as sp

from src.domain.modules.quadrics import CATALOG_OPS as QUADRICS_CATALOG
from src.domain.modules.quadrics import QuadricsModule
from src.domain.modules.vector_functions import (
    CATALOG_OPS as VECTOR_FUNCTIONS_CATALOG,
)
from src.domain.modules.vector_functions import VectorFunctionsModule
from src.domain.responses import ResolutionStatus, SolutionResponse
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


def _solve_quadric(expression: str, operation: str) -> SolutionResponse:
    parser = MathParser()
    adapter = SympyAdapter()
    mod = QuadricsModule(adapter)
    ast = parser.parse(
        expression, structured=mod.needs_structured_parse(operation)
    )
    return mod.solve(ast, {"operation": operation})


def _solve_vf(expression: str, operation: str) -> SolutionResponse:
    parser = MathParser()
    adapter = SympyAdapter()
    mod = VectorFunctionsModule(adapter)
    ast = parser.parse(expression, structured=True)
    return mod.solve(ast, {"operation": operation})


def _related_map(res: SolutionResponse) -> dict[str, str]:
    assert res.calculation is not None
    return {
        item.label: item.value.canonical_text
        for item in res.calculation.related_results
    }


def _assert_json_strict_graph(res: SolutionResponse) -> None:
    dumped = json.dumps(res.graph_data, ensure_ascii=False, allow_nan=False)
    assert isinstance(json.loads(dumped), list)


# =========================================================================
# PR02 (VEC-06): Cónicas 2D, Cuádricas 3D y Trazas
# =========================================================================


def test_vec06_section_13_2_quadrics_classification() -> None:
    # 1. Elipsoide
    ellip = _solve_quadric("x^2/4 + y^2/9 + z^2 = 1", "classify_quadric")
    assert ellip.status == ResolutionStatus.SUCCESS
    assert ellip.calculation and ellip.calculation.primary_result
    assert ellip.calculation.primary_result.value.canonical_text == "Elipsoide"
    assert ellip.verification == "Verificado matemáticamente con éxito."
    rel = _related_map(ellip)
    assert "Traza en x = 0 (plano yz)" in rel
    assert "Traza en y = 0 (plano xz)" in rel
    assert "Traza en z = 0 (plano xy)" in rel

    # 2. Paraboloide hiperbólico (silla de montar)
    saddle = _solve_quadric("z = x^2 - y^2", "classify_quadric")
    assert saddle.status == ResolutionStatus.SUCCESS
    assert saddle.calculation and saddle.calculation.primary_result
    txt = saddle.calculation.primary_result.value.canonical_text.lower()
    assert "paraboloide hiperbólico" in txt and "silla" in txt

    # 3. Cilindro circular (NO esfera)
    cyl = _solve_quadric("x^2 + y^2 = 9", "classify_quadric")
    assert cyl.status == ResolutionStatus.SUCCESS
    assert cyl.calculation and cyl.calculation.primary_result
    cyl_name = cyl.calculation.primary_result.value.canonical_text.lower()
    assert "cilindro circular" in cyl_name
    assert "esfera" not in cyl_name


@pytest.mark.parametrize(
    ("expr", "expected_fragment"),
    [
        ("x^2 + y^2 + z^2 = 9", "esfera"),
        ("x^2 + y^2 - z^2 = 1", "hiperboloide de una hoja"),
        ("z^2 - x^2 - y^2 = 1", "hiperboloide de dos hojas"),
        ("x^2 + y^2 - z^2 = 0", "cono"),
        ("z = x^2 + y^2", "paraboloide elíptico"),
        ("x^2/4 + y^2/9 = 1", "cilindro elíptico"),
        ("x^2 - y^2 = 1", "cilindro hiperbólico"),
        ("y = x^2", "cilindro parabólico"),
        ("x*y + z^2 = 1", "hiperboloide de una hoja"),
        ("x^2 + y^2 + z^2 = 0", "punto único"),
        ("x^2 + y^2 + z^2 = -1", "vacío"),
        ("x^2 = 4", "planos paralelos"),
    ],
)
def test_vec06_quadrics_families_and_degenerates(
    expr: str, expected_fragment: str
) -> None:
    res = _solve_quadric(expr, "classify_quadric")
    assert res.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert res.calculation and res.calculation.primary_result
    assert (
        expected_fragment
        in res.calculation.primary_result.value.canonical_text.lower()
    )


@pytest.mark.parametrize(
    ("expr", "expected_fragment"),
    [
        ("x^2 + y^2 = 9", "circunferencia"),
        ("x^2/4 + y^2/9 = 1", "elipse"),
        ("x^2/4 - y^2/9 = 1", "hipérbola"),
        ("y = x^2 - 2*x + 1", "parábola"),
        ("x*y = 1", "hipérbola"),
        ("x^2 + x*y + y^2 = 3", "elipse"),
        ("x^2 + y^2 = 0", "punto único"),
        ("x^2 + y^2 = -4", "vacío"),
        ("x^2 - y^2 = 0", "rectas secantes"),
        ("x^2 = 9", "rectas paralelas"),
    ],
)
def test_vec06_conics_2d_and_rotated(expr: str, expected_fragment: str) -> None:
    res = _solve_quadric(expr, "classify_conic")
    assert res.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert res.calculation and res.calculation.primary_result
    assert (
        expected_fragment
        in res.calculation.primary_result.value.canonical_text.lower()
    )


def test_vec06_rejects_non_polynomial_and_wrong_degree() -> None:
    non_poly = _solve_quadric("sin(x) + y = 0", "classify_conic")
    assert non_poly.status == ResolutionStatus.INVALID_INPUT

    non_poly_3d = _solve_quadric("sin(x) + y + z = 0", "classify_quadric")
    assert non_poly_3d.status == ResolutionStatus.INVALID_INPUT

    deg1 = _solve_quadric("x + 2*y = 3", "classify_conic")
    assert deg1.status == ResolutionStatus.INVALID_INPUT

    deg3 = _solve_quadric("x^3 + y^2 = 1", "classify_quadric")
    assert deg3.status == ResolutionStatus.INVALID_INPUT

    z_in_2d = _solve_quadric("x^2 + y^2 + z^2 = 1", "classify_conic")
    assert z_in_2d.status == ResolutionStatus.INVALID_INPUT


def test_vec06_quadric_traces_explicit() -> None:
    res = _solve_quadric("x^2/4 + y^2/9 + z^2 = 1", "quadric_traces")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.procedure and len(res.procedure.steps) == 4
    rel = _related_map(res)
    assert "Elipse" in rel["Traza en x = 0 (plano yz)"]
    assert "Elipse" in rel["Traza en y = 0 (plano xz)"]
    assert "Elipse" in rel["Traza en z = 0 (plano xy)"]
    assert "k" in rel["Secciones horizontales z = k"]


# =========================================================================
# PR03-PR04 (CUR-01..CUR-07): Funciones vectoriales r(t)
# =========================================================================


def test_cur01_domain_limit_and_surface_intersection() -> None:
    # §13.2 Dominio: [sqrt(6-t), ln(t+2), 1/(t-1)] -> (-2, 1) U (1, 6]
    dom = _solve_vf("[[sqrt(6-t), ln(t+2), 1/(t-1)], t]", "curve_domain")
    assert dom.status == ResolutionStatus.SUCCESS
    assert dom.calculation and dom.calculation.primary_result
    assert (
        dom.calculation.primary_result.value.canonical_text == "(-2, 1) U (1, 6]"
    )

    # Dominio vacío
    empty_dom = _solve_vf("[[sqrt(t - 5), sqrt(1 - t)], t]", "curve_domain")
    assert empty_dom.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert empty_dom.calculation and empty_dom.calculation.primary_result
    assert empty_dom.calculation.primary_result.value.canonical_text == "∅"

    # Límite con discontinuidad evitable en t=0
    lim = _solve_vf("[[sin(t)/t, t^2 + 1, cos(t)], t, 0]", "curve_limit")
    assert lim.status == ResolutionStatus.SUCCESS
    assert lim.calculation and lim.calculation.primary_result
    assert lim.calculation.primary_result.value.canonical_text == "(1, 1, 1)"
    rel_lim = _related_map(lim)
    assert "No continua" in rel_lim["Continuidad"]

    # Límite inexistente
    dne = _solve_vf("[[1/t, t], t, 0]", "curve_limit")
    assert dne.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert dne.calculation and dne.calculation.primary_result
    assert "no existe" in dne.calculation.primary_result.value.canonical_text.lower()

    # §13.2 Intersección de superficies: [x^2 + y^2 = 9, z = x^2 - y^2 + 2]
    inter = _solve_vf(
        "[x^2 + y^2 = 9, z = x^2 - y^2 + 2]", "surface_intersection"
    )
    assert inter.status == ResolutionStatus.SUCCESS
    assert inter.verification == "Verificado matemáticamente con éxito."
    assert inter.calculation and inter.calculation.primary_result
    t = sp.Symbol("t", real=True)
    parsed_vec = sp.sympify(
        inter.calculation.primary_result.value.canonical_text,
        locals={"t": t},
    )
    assert sp.simplify(parsed_vec[0] - 3 * sp.cos(t)) == 0
    assert sp.simplify(parsed_vec[1] - 3 * sp.sin(t)) == 0
    assert sp.simplify(sp.trigsimp(parsed_vec[2] - (9 * sp.cos(2 * t) + 2))) == 0
    rel_inter = _related_map(inter)
    assert rel_inter["Dominio del parámetro t"] == "0 <= t < 2*pi"
    assert len(inter.graph_data) >= 1
    _assert_json_strict_graph(inter)

    # Intersección de dos planos
    planes = _solve_vf("[x + y + z = 3, x - y = 0]", "surface_intersection")
    assert planes.status == ResolutionStatus.SUCCESS
    assert planes.verification == "Verificado matemáticamente con éxito."

    # Intersección general no soportada -> UNSUPPORTED
    unsup = _solve_vf(
        "[sin(x*y) + z^3 = 1, cos(y*z) + x^3 = 2]", "surface_intersection"
    )
    assert unsup.status == ResolutionStatus.UNSUPPORTED


def test_cur02_diff_and_integrate_ivp() -> None:
    # Derivada de orden 1 y 2
    d1 = _solve_vf("[[cos(t), sin(t), t^2], t]", "curve_diff")
    assert d1.status == ResolutionStatus.SUCCESS
    assert d1.calculation and d1.calculation.primary_result
    assert (
        d1.calculation.primary_result.value.canonical_text
        == "(-sin(t), cos(t), 2*t)"
    )

    d2 = _solve_vf("[[cos(t), sin(t), t^3], t, 2]", "curve_diff")
    assert d2.status == ResolutionStatus.SUCCESS
    assert d2.calculation and d2.calculation.primary_result
    assert (
        d2.calculation.primary_result.value.canonical_text
        == "(-cos(t), -sin(t), 6*t)"
    )

    # §13.2 PVI: [[2*t, cos(t), 3*t^2], t, [0, [1, 0, 2]]] -> (t^2 + 1, sin(t), t^3 + 2)
    ivp = _solve_vf(
        "[[2*t, cos(t), 3*t^2], t, [0, [1, 0, 2]]]", "curve_integrate"
    )
    assert ivp.status == ResolutionStatus.SUCCESS
    assert ivp.verification == "Verificado matemáticamente con éxito."
    assert ivp.calculation and ivp.calculation.primary_result
    assert (
        ivp.calculation.primary_result.value.canonical_text
        == "(t**2 + 1, sin(t), t**3 + 2)"
    )
    _assert_json_strict_graph(ivp)

    # Indefinida con constante vectorial (C1, C2)
    indef = _solve_vf("[[2*t, 1], t]", "curve_integrate")
    assert indef.status == ResolutionStatus.SUCCESS
    assert indef.calculation and indef.calculation.primary_result
    txt = indef.calculation.primary_result.value.canonical_text
    assert "C1" in txt and "C2" in txt

    # Integral definida vectorial
    defin = _solve_vf("[[2*t, 3*t^2], t, [0, 1]]", "curve_integrate")
    assert defin.status == ResolutionStatus.SUCCESS
    assert defin.calculation and defin.calculation.primary_result
    assert defin.calculation.primary_result.value.canonical_text == "(1, 1)"


def test_cur03_kinematics_nominal_and_zero_speed_guard() -> None:
    # §13.2: [[cos(t), sin(t)], t] -> speed=1, ||a||=1, v·a=0, a_T=0, a_N=1
    kin = _solve_vf("[[cos(t), sin(t)], t]", "kinematics")
    assert kin.status == ResolutionStatus.SUCCESS
    assert kin.verification == "Verificado matemáticamente con éxito."
    rel = _related_map(kin)
    assert rel["Rapidez ||v||"] == "1"
    assert rel["Magnitud ||a||"] == "1"
    assert rel["Producto v · a"] == "0"
    assert rel["Aceleración tangencial a_T"] == "0"
    assert rel["Aceleración normal a_N"] == "1"
    assert len(kin.graph_data) >= 1
    _assert_json_strict_graph(kin)

    # Guardia ||v|| = 0 sin división por cero
    zero_v = _solve_vf("[[1, 2, 3], t]", "kinematics")
    assert zero_v.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    rel_z = _related_map(zero_v)
    assert "Indefinida" in rel_z["Aceleración tangencial a_T"]
    assert "Indefinida" in rel_z["Aceleración normal a_N"]


def test_cur04_arc_length_exact_simpson_and_guards() -> None:
    # §13.2: [[t, t^2], t, [0, 1]] -> (2*sqrt(5) + asinh(2))/4
    arc_parab = _solve_vf("[[t, t^2], t, [0, 1]]", "arc_length")
    assert arc_parab.status == ResolutionStatus.SUCCESS
    assert arc_parab.calculation and arc_parab.calculation.primary_result
    exact_expr = sp.sympify(
        arc_parab.calculation.primary_result.value.canonical_text
    )
    expected = (2 * sp.sqrt(5) + sp.asinh(2)) / 4
    assert sp.simplify(exact_expr - expected) == 0
    _assert_json_strict_graph(arc_parab)

    # §13.2: [[3*cos(t), 3*sin(t)], t, [0, 2*pi]] -> 6*pi
    arc_circ = _solve_vf("[[3*cos(t), 3*sin(t)], t, [0, 2*pi]]", "arc_length")
    assert arc_circ.status == ResolutionStatus.SUCCESS
    assert arc_circ.calculation and arc_circ.calculation.primary_result
    assert (
        sp.simplify(
            sp.sympify(arc_circ.calculation.primary_result.value.canonical_text)
            - 6 * sp.pi
        )
        == 0
    )

    # §13.2: Simpson 1/3 compuesto con n = 10
    simp = _solve_vf("[[t, t^2], t, [0, 1], 10]", "arc_length")
    assert simp.status == ResolutionStatus.SUCCESS
    assert simp.calculation and simp.calculation.primary_result
    simp_val = float(simp.calculation.primary_result.value.canonical_text)
    exact_num = float(expected.evalf(20))
    assert math.isclose(simp_val, exact_num, rel_tol=1e-4, abs_tol=1e-4)
    assert simp.procedure and any(
        "Tabla de nodos" in s.rule_name for s in simp.procedure.steps
    )
    _assert_json_strict_graph(simp)

    # §13.2: n impar rechazado
    odd_n = _solve_vf("[[t, t^2], t, [0, 1], 3]", "arc_length")
    assert odd_n.status == ResolutionStatus.INVALID_INPUT

    # Intervalo invertido a >= b rechazado
    bad_iv = _solve_vf("[[t, t^2], t, [1, 0]]", "arc_length")
    assert bad_iv.status == ResolutionStatus.INVALID_INPUT

    # Respaldo automático a Simpson 1/3 en elipse (sin primitiva elemental)
    ellipse_arc = _solve_vf("[[2*cos(t), sin(t)], t, [0, pi/2]]", "arc_length")
    assert ellipse_arc.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert ellipse_arc.calculation and ellipse_arc.calculation.primary_result
    val_el = float(
        sp.sympify(
            ellipse_arc.calculation.primary_result.value.canonical_text
        ).evalf()
    )
    # Perímetro / 4 de elipse a=2, b=1 ≈ 2.422112055
    assert math.isclose(val_el, 2.422112055, rel_tol=1e-3)


def test_cur05_cur07_frenet_frame_helix_2d_and_degenerate() -> None:
    # §13.2: Hélice [[cos(t), sin(t), t], t] -> base ortonormal (T, N, B) + 3D plot
    helix = _solve_vf("[[cos(t), sin(t), t], t]", "frenet_frame")
    assert helix.status == ResolutionStatus.SUCCESS
    assert helix.verification == "Verificado matemáticamente con éxito."
    rel = _related_map(helix)
    t = sp.Symbol("t", real=True)
    T = sp.Matrix(sp.sympify(rel["Tangente unitario T"], locals={"t": t}))
    N = sp.Matrix(sp.sympify(rel["Normal principal N"], locals={"t": t}))
    B = sp.Matrix(sp.sympify(rel["Binormal unitario B"], locals={"t": t}))

    assert sp.simplify(sp.trigsimp(T.dot(T) - 1)) == 0
    assert sp.simplify(sp.trigsimp(N.dot(N) - 1)) == 0
    assert sp.simplify(sp.trigsimp(B.dot(B) - 1)) == 0
    assert sp.simplify(sp.trigsimp(T.dot(N))) == 0
    assert sp.simplify(sp.trigsimp(T.dot(B))) == 0
    assert sp.simplify(sp.trigsimp(N.dot(B))) == 0

    # CUR-07: trazas 3D incluyendo trayectoria, T, N, B y plano osculador
    trace_names = {tr["name"] for tr in helix.graph_data}
    assert "Trayectoria r(t)" in trace_names
    assert "T (tangente)" in trace_names
    assert "N (normal)" in trace_names
    assert "B (binormal)" in trace_names
    assert "Plano osculador" in trace_names
    _assert_json_strict_graph(helix)

    # 2D: distingue normal principal N de la normal rotada +90°
    f2d = _solve_vf("[[cos(t), -sin(t)], t, 0]", "frenet_frame")
    assert f2d.status == ResolutionStatus.SUCCESS
    rel_2d = _related_map(f2d)
    assert rel_2d["Normal principal N"] == "(-1, 0)"
    assert rel_2d["Normal rotada +90° (-T_y, T_x)"] == "(1, 0)"
    assert any(tr["type"] == "scatter" for tr in f2d.graph_data)
    _assert_json_strict_graph(f2d)

    # Recta (curvatura nula) rechazada para Frenet
    line = _solve_vf("[[t, 2*t, 3*t], t]", "frenet_frame")
    assert line.status == ResolutionStatus.INVALID_INPUT

    # Punto no regular ||v(0)|| = 0 rechazado
    cusp = _solve_vf("[[t^3, t^2], t, 0]", "frenet_frame")
    assert cusp.status == ResolutionStatus.INVALID_INPUT


def test_cur06_curvature_and_torsion() -> None:
    # §13.2: Circunferencia radio 3 -> kappa = 1/3, R = 3
    circ = _solve_vf("[[3*cos(t), 3*sin(t)], t]", "curvature_torsion")
    assert circ.status == ResolutionStatus.SUCCESS
    assert circ.calculation and circ.calculation.primary_result
    assert circ.calculation.primary_result.value.canonical_text == "1/3"
    assert _related_map(circ)["Radio de curvatura R = 1/κ"] == "3"

    # §13.2: Hélice (cos(t), sin(t), t) -> kappa = 1/2, tau = 1/2
    helix = _solve_vf("[[cos(t), sin(t), t], t]", "curvature_torsion")
    assert helix.status == ResolutionStatus.SUCCESS
    assert helix.calculation and helix.calculation.primary_result
    assert helix.calculation.primary_result.value.canonical_text == "1/2"
    rel_h = _related_map(helix)
    assert rel_h["Torsión τ"] == "1/2"
    assert rel_h["Radio de curvatura R = 1/κ"] == "2"

    # Curvatura cero -> R y tau NO finitos (advertencia clara)
    line = _solve_vf("[[t, 2*t, 3*t], t]", "curvature_torsion")
    assert line.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert line.calculation and line.calculation.primary_result
    assert line.calculation.primary_result.value.canonical_text == "0"
    rel_l = _related_map(line)
    assert "No definido" in rel_l["Radio de curvatura R"]
    assert "No definida" in rel_l["Torsión τ"]


# =========================================================================
# Catálogo completo: todos los ejemplos de CATALOG_OPS pasan por MathParser
# =========================================================================


@pytest.mark.parametrize(
    ("op_id", "spec"), list(QUADRICS_CATALOG.items())
)
def test_quadrics_catalog_examples_end_to_end(
    op_id: str, spec: tuple[str, str, str]
) -> None:
    _name, _instruction, example = spec
    res = _solve_quadric(example, op_id)
    assert res.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert res.calculation and res.calculation.primary_result
    _assert_json_strict_graph(res)


@pytest.mark.parametrize(
    ("op_id", "spec"), list(VECTOR_FUNCTIONS_CATALOG.items())
)
def test_vector_functions_catalog_examples_end_to_end(
    op_id: str, spec: tuple[str, str, str]
) -> None:
    _name, _instruction, example = spec
    res = _solve_vf(example, op_id)
    assert res.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert res.calculation and res.calculation.primary_result
    _assert_json_strict_graph(res)
