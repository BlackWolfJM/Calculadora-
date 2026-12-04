"""Pruebas unitarias para PR07–PR09: MultipleIntegralsModule (INT-01 a INT-08)."""

from __future__ import annotations

import json

import pytest
import sympy as sp

from src.domain.modules.multiple_integrals import CATALOG_OPS, MultipleIntegralsModule
from src.domain.responses import ResolutionStatus, SolutionResponse
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


def _solve(expression: str, operation: str) -> SolutionResponse:
    parser = MathParser()
    adapter = SympyAdapter()
    module = MultipleIntegralsModule(adapter)
    ast_node = parser.parse(expression, structured=True)
    return module.solve(ast_node, {"operation": operation})


def _related_map(res: SolutionResponse) -> dict[str, str]:
    assert res.calculation is not None
    return {
        item.label: item.value.canonical_text
        for item in res.calculation.related_results
    }


def _assert_expr_eq(text: str, expected: sp.Expr) -> None:
    parser = MathParser()
    adapter = SympyAdapter()
    parsed = adapter.ast_to_sympy(parser.parse(text))
    assert sp.simplify(parsed - expected) == 0


def _assert_json_strict_graph(res: SolutionResponse, *, min_traces: int = 1) -> None:
    assert len(res.graph_data) >= min_traces
    encoded = json.dumps(res.graph_data, allow_nan=False)
    decoded = json.loads(encoded)
    assert isinstance(decoded, list)
    assert len(decoded) >= min_traces


# === INT-01: Integrales dobles cartesianas ===


def test_int01_double_cartesian_nominal_and_both_types() -> None:
    # §13.2: [x + y, [y, 0, x], [x, 0, 1]] -> 1/2
    res = _solve("[x + y, [y, 0, x], [x, 0, 1]]", "double_cartesian")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text == "1/2"
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.procedure and len(res.procedure.steps) >= 3
    _assert_json_strict_graph(res, min_traces=3)

    # Tipo II equivalente sobre el mismo triángulo: y in [0, 1], x in [y, 1]
    res_t2 = _solve("[x + y, [x, y, 1], [y, 0, 1]]", "double_cartesian")
    assert res_t2.status == ResolutionStatus.SUCCESS
    assert res_t2.calculation and res_t2.calculation.primary_result
    assert res_t2.calculation.primary_result.value.canonical_text == "1/2"
    _assert_json_strict_graph(res_t2, min_traces=3)


def test_int01_double_cartesian_guards_and_unevaluated() -> None:
    # Límite exterior dependiente de variable interior -> INVALID_INPUT
    bad_outer = _solve("[x + y, [y, 0, x], [x, 0, y]]", "double_cartesian")
    assert bad_outer.status == ResolutionStatus.INVALID_INPUT

    # Límite dependiente de sí mismo -> INVALID_INPUT
    bad_self = _solve("[x + y, [y, 0, y], [x, 0, 1]]", "double_cartesian")
    assert bad_self.status == ResolutionStatus.INVALID_INPUT

    # Variable repetida -> INVALID_INPUT
    dup_var = _solve("[x, [x, 0, 1], [x, 0, 1]]", "double_cartesian")
    assert dup_var.status == ResolutionStatus.INVALID_INPUT

    # Integral sin forma cerrada -> UNEVALUATED honesto (nunca valor falso)
    uneval = _solve("[exp(sin(x)) + y, [y, 0, 1], [x, 0, 1]]", "double_cartesian")
    assert uneval.status == ResolutionStatus.UNEVALUATED
    assert uneval.calculation and uneval.calculation.primary_result
    assert "Integral" in uneval.calculation.primary_result.value.canonical_text
    assert uneval.warnings


# === INT-02: Cambio de orden de integración ===


def test_int02_change_order_single_and_parabola() -> None:
    # §13.2: triángulo [[y, 0, x], [x, 0, 1]] -> 0 <= y <= 1, y <= x <= 1, área 1/2
    res = _solve("[[y, 0, x], [x, 0, 1]]", "change_order")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text == (
        "0 <= y <= 1, y <= x <= 1"
    )
    rel = _related_map(res)
    assert rel["Número de subregiones"] == "1"
    assert rel["Área verificada de la región"] == "1/2"
    assert res.verification == "Verificado matemáticamente con éxito."
    _assert_json_strict_graph(res, min_traces=3)

    # Parábola [[y, x^2, 1], [x, -1, 1]] -> 0 <= y <= 1, -sqrt(y) <= x <= sqrt(y)
    par = _solve("[[y, x^2, 1], [x, -1, 1]]", "change_order")
    assert par.status == ResolutionStatus.SUCCESS
    assert par.calculation and par.calculation.primary_result
    assert par.calculation.primary_result.value.canonical_text == (
        "0 <= y <= 1, -sqrt(y) <= x <= sqrt(y)"
    )
    par_rel = _related_map(par)
    assert par_rel["Número de subregiones"] == "1"
    assert par_rel["Área verificada de la región"] == "4/3"
    assert par.verification == "Verificado matemáticamente con éxito."


def test_int02_change_order_multi_piece_splits() -> None:
    # Región triangular con cambio de frontera: 0<=x<=2, x/2<=y<=x -> 2 subregiones
    split1 = _solve("[[y, x/2, x], [x, 0, 2]]", "change_order")
    assert split1.status == ResolutionStatus.SUCCESS
    rel1 = _related_map(split1)
    assert int(rel1["Número de subregiones"]) == 2
    assert rel1["Área verificada de la región"] == "1"
    assert split1.verification == "Verificado matemáticamente con éxito."
    _assert_json_strict_graph(split1, min_traces=3)

    # Triángulo simétrico [[x, y, 2 - y], [y, 0, 1]] -> 2 subregiones en x
    split2 = _solve("[[x, y, 2 - y], [y, 0, 1]]", "change_order")
    assert split2.status == ResolutionStatus.SUCCESS
    rel2 = _related_map(split2)
    assert int(rel2["Número de subregiones"]) == 2
    assert rel2["Área verificada de la región"] == "1"
    assert split2.verification == "Verificado matemáticamente con éxito."

    # Parábola + recta con integrando f = x + y: [[y, x^2, x + 2], [x, -1, 2]] -> 2
    split3 = _solve("[x + y, [y, x^2, x + 2], [x, -1, 2]]", "change_order")
    assert split3.status == ResolutionStatus.SUCCESS
    rel3 = _related_map(split3)
    assert int(rel3["Número de subregiones"]) == 2
    assert rel3["Área verificada de la región"] == "9/2"
    assert rel3["Valor de la integral verificada"] == "189/20"
    assert split3.verification == "Verificado matemáticamente con éxito."

    # Frontera con abs: 0 <= y <= 1 - abs(x - 1) sobre [0, 2] -> 0<=y<=1, y<=x<=2-y
    abs_reg = _solve("[[y, 0, 1 - abs(x - 1)], [x, 0, 2]]", "change_order")
    assert abs_reg.status == ResolutionStatus.SUCCESS
    rel_abs = _related_map(abs_reg)
    assert rel_abs["Número de subregiones"] == "1"
    assert rel_abs["Área verificada de la región"] == "1"

    # Región no convexa (franja desconectada en x): 0 <= y <= x^2, -1 <= x <= 1 -> 2
    nonconvex = _solve("[[y, 0, x^2], [x, -1, 1]]", "change_order")
    assert nonconvex.status == ResolutionStatus.SUCCESS
    rel_nc = _related_map(nonconvex)
    assert int(rel_nc["Número de subregiones"]) == 2
    assert rel_nc["Área verificada de la región"] == "2/3"


# === INT-03: Integrales dobles en coordenadas polares ===


def test_int03_double_polar_nominal_and_guards() -> None:
    # §13.2: área del disco unitario -> pi
    area = _solve("[1, [r, 0, 1], [t, 0, 2*pi]]", "double_polar")
    assert area.status == ResolutionStatus.SUCCESS
    assert area.calculation and area.calculation.primary_result
    _assert_expr_eq(area.calculation.primary_result.value.canonical_text, sp.pi)
    assert area.verification == "Verificado matemáticamente con éxito."
    _assert_json_strict_graph(area, min_traces=3)

    # §13.2: ∬ (x^2 + y^2) dA sobre disco unitario -> pi/2
    moment = _solve("[x^2 + y^2, [r, 0, 1], [t, 0, 2*pi]]", "double_polar")
    assert moment.status == ResolutionStatus.SUCCESS
    assert moment.calculation and moment.calculation.primary_result
    _assert_expr_eq(
        moment.calculation.primary_result.value.canonical_text, sp.pi / 2
    )

    # Radical con simplificación r >= 0: ∬ sqrt(x^2 + y^2) dA -> 2*pi/3
    rad = _solve("[sqrt(x^2 + y^2), [r, 0, 1], [t, 0, 2*pi]]", "double_polar")
    assert rad.status == ResolutionStatus.SUCCESS
    assert rad.calculation and rad.calculation.primary_result
    _assert_expr_eq(
        rad.calculation.primary_result.value.canonical_text, 2 * sp.pi / 3
    )

    # Radio negativo rechazado
    neg_r = _solve("[1, [r, -1, 1], [t, 0, 2*pi]]", "double_polar")
    assert neg_r.status == ResolutionStatus.INVALID_INPUT

    # Barrido angular > 2*pi genera advertencia
    overlap = _solve("[1, [r, 0, 1], [t, 0, 4*pi]]", "double_polar")
    assert overlap.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert overlap.warnings


# === INT-04: Integrales triples cartesianas ===


def test_int04_triple_cartesian_all_permutations_and_volume() -> None:
    # §13.2: [x*y*z, [z, 0, 1], [y, 0, 1], [x, 0, 1]] -> 1/8
    res = _solve("[x*y*z, [z, 0, 1], [y, 0, 1], [x, 0, 1]]", "triple_cartesian")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text == "1/8"
    assert res.verification == "Verificado matemáticamente con éxito."
    _assert_json_strict_graph(res, min_traces=2)

    # Todas las 6 permutaciones de (x, y, z) sobre el cubo [0,1]x[0,2]x[0,3]
    perms = [
        "[x*y*z, [z, 0, 3], [y, 0, 2], [x, 0, 1]]",
        "[x*y*z, [z, 0, 3], [x, 0, 1], [y, 0, 2]]",
        "[x*y*z, [y, 0, 2], [z, 0, 3], [x, 0, 1]]",
        "[x*y*z, [y, 0, 2], [x, 0, 1], [z, 0, 3]]",
        "[x*y*z, [x, 0, 1], [z, 0, 3], [y, 0, 2]]",
        "[x*y*z, [x, 0, 1], [y, 0, 2], [z, 0, 3]]",
    ]
    for expr in perms:
        p_res = _solve(expr, "triple_cartesian")
        assert p_res.status == ResolutionStatus.SUCCESS
        assert p_res.calculation and p_res.calculation.primary_result
        assert p_res.calculation.primary_result.value.canonical_text == "9/2"

    # Volumen bajo z = 4 - x^2 - y^2 sobre el disco de radio 2 (en cartesianas) -> 8*pi
    vol_cart = _solve(
        "[1, [z, 0, 4 - x^2 - y^2], [y, -sqrt(4 - x^2), sqrt(4 - x^2)], [x, -2, 2]]",
        "triple_cartesian",
    )
    assert vol_cart.status == ResolutionStatus.SUCCESS
    assert vol_cart.calculation and vol_cart.calculation.primary_result
    _assert_expr_eq(
        vol_cart.calculation.primary_result.value.canonical_text, 8 * sp.pi
    )
    _assert_json_strict_graph(vol_cart, min_traces=2)

    # Dependencia triangular inválida (límite intermedio depende de variable interna z)
    bad_dep = _solve(
        "[x*y*z, [z, 0, 1], [y, 0, z], [x, 0, 1]]", "triple_cartesian"
    )
    assert bad_dep.status == ResolutionStatus.INVALID_INPUT


# === INT-05: Cilíndricas y esféricas ===


def test_int05_triple_cylindrical_and_spherical() -> None:
    # §13.2: cilindro radio 2, altura 5 -> 20*pi
    cyl = _solve("[1, [z, 0, 5], [r, 0, 2], [t, 0, 2*pi]]", "triple_cylindrical")
    assert cyl.status == ResolutionStatus.SUCCESS
    assert cyl.calculation and cyl.calculation.primary_result
    _assert_expr_eq(cyl.calculation.primary_result.value.canonical_text, 20 * sp.pi)

    # §13.2: volumen bajo z = 4 - x^2 - y^2 sobre disco radio 2 -> 8*pi
    paraboloid = _solve(
        "[1, [z, 0, 4 - x^2 - y^2], [r, 0, 2], [t, 0, 2*pi]]",
        "triple_cylindrical",
    )
    assert paraboloid.status == ResolutionStatus.SUCCESS
    assert paraboloid.calculation and paraboloid.calculation.primary_result
    _assert_expr_eq(
        paraboloid.calculation.primary_result.value.canonical_text, 8 * sp.pi
    )

    # §13.2: bola unitaria en esféricas -> 4*pi/3
    ball = _solve("[1, [p, 0, 1], [f, 0, pi], [t, 0, 2*pi]]", "triple_spherical")
    assert ball.status == ResolutionStatus.SUCCESS
    assert ball.calculation and ball.calculation.primary_result
    _assert_expr_eq(
        ball.calculation.primary_result.value.canonical_text, 4 * sp.pi / 3
    )

    # §13.2: hemisferio unitario -> 2*pi/3
    hemi = _solve("[1, [p, 0, 1], [f, 0, pi/2], [t, 0, 2*pi]]", "triple_spherical")
    assert hemi.status == ResolutionStatus.SUCCESS
    assert hemi.calculation and hemi.calculation.primary_result
    _assert_expr_eq(
        hemi.calculation.primary_result.value.canonical_text, 2 * sp.pi / 3
    )

    # Guardas esféricas: φ fuera de [0, pi] y ρ < 0 rechazados
    bad_phi = _solve("[1, [p, 0, 1], [f, 0, 3*pi/2], [t, 0, 2*pi]]", "triple_spherical")
    assert bad_phi.status == ResolutionStatus.INVALID_INPUT

    bad_rho = _solve("[1, [p, -1, 1], [f, 0, pi], [t, 0, 2*pi]]", "triple_spherical")
    assert bad_rho.status == ResolutionStatus.INVALID_INPUT


# === INT-06: Cambio de variables y jacobiano ===


def test_int06_change_of_variables_jacobian_and_integral() -> None:
    # §13.2: [[(u+v)/2, (u-v)/2], [u, v]] -> det(J) = -1/2, |J| = 1/2
    jac = _solve("[[(u + v)/2, (u - v)/2], [u, v]]", "change_of_variables")
    assert jac.status == ResolutionStatus.SUCCESS
    assert jac.calculation and jac.calculation.primary_result
    assert jac.calculation.primary_result.value.canonical_text == "-1/2"
    rel = _related_map(jac)
    assert rel["Factor de escala |det(J)|"] == "1/2"
    assert jac.verification == "Verificado matemáticamente con éxito."

    # Integral 2D completa usando la transformación: f = x + y = u, |J| = 1/2
    # ∫_0^2 ∫_0^2 u * (1/2) du dv = 2
    full_2d = _solve(
        "[x + y, [(u + v)/2, (u - v)/2], [u, 0, 2], [v, 0, 2]]",
        "change_of_variables",
    )
    assert full_2d.status == ResolutionStatus.SUCCESS
    assert full_2d.calculation and full_2d.calculation.primary_result
    assert full_2d.calculation.primary_result.value.canonical_text == "2"

    # Jacobiano 3D
    jac_3d = _solve("[[2*u, 3*v, 4*w], [u, v, w]]", "change_of_variables")
    assert jac_3d.status == ResolutionStatus.SUCCESS
    assert jac_3d.calculation and jac_3d.calculation.primary_result
    assert jac_3d.calculation.primary_result.value.canonical_text == "24"

    # Transformación singular det(J) == 0 rechazada
    singular = _solve("[[u + v, 2*u + 2*v], [u, v]]", "change_of_variables")
    assert singular.status == ResolutionStatus.INVALID_INPUT

    # Transformación que se pliega (det(J) = 2*u cambia de signo en [-1, 1])
    folding = _solve(
        "[1, [u^2, v], [u, -1, 1], [v, 0, 1]]", "change_of_variables"
    )
    assert folding.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert folding.warnings


# === INT-07 + INT-08: Masa, centroide, inercia y gráficas ===


def test_int07_mass_centroid_inertia_2d_3d_and_guards() -> None:
    # §13.2: lámina cuadrada [1, [y, 0, 1], [x, 0, 1]]
    sq = _solve("[1, [y, 0, 1], [x, 0, 1]]", "mass_centroid_inertia")
    assert sq.status == ResolutionStatus.SUCCESS
    assert sq.calculation and sq.calculation.primary_result
    assert sq.calculation.primary_result.value.canonical_text == "1"
    rel = _related_map(sq)
    assert rel["Centroide (x̄, ȳ)"] == "(1/2, 1/2)"
    assert rel["Momento de inercia I_x"] == "1/3"
    assert rel["Momento de inercia I_y"] == "1/3"
    assert rel["Momento polar I_0 = I_x + I_y"] == "2/3"
    assert sq.verification == "Verificado matemáticamente con éxito."
    _assert_json_strict_graph(sq, min_traces=4)

    # Sólido 3D unitario [1, [z, 0, 1], [y, 0, 1], [x, 0, 1]]
    cube = _solve("[1, [z, 0, 1], [y, 0, 1], [x, 0, 1]]", "mass_centroid_inertia")
    assert cube.status == ResolutionStatus.SUCCESS
    assert cube.calculation and cube.calculation.primary_result
    assert cube.calculation.primary_result.value.canonical_text == "1"
    c_rel = _related_map(cube)
    assert c_rel["Centroide (x̄, ȳ, z̄)"] == "(1/2, 1/2, 1/2)"
    assert c_rel["Momento de inercia I_x"] == "2/3"
    assert c_rel["Momento de inercia I_y"] == "2/3"
    assert c_rel["Momento de inercia I_z"] == "2/3"
    assert c_rel["Momento polar I_0"] == "1"
    assert cube.verification == "Verificado matemáticamente con éxito."
    _assert_json_strict_graph(cube, min_traces=3)

    # Densidad negativa rechazada (constante y variable)
    neg_const = _solve("[-1, [y, 0, 1], [x, 0, 1]]", "mass_centroid_inertia")
    assert neg_const.status == ResolutionStatus.INVALID_INPUT

    neg_var = _solve("[x - 1/2, [y, 0, 1], [x, 0, 1]]", "mass_centroid_inertia")
    assert neg_var.status == ResolutionStatus.INVALID_INPUT

    # Masa nula rechazada
    zero_mass = _solve("[0, [y, 0, 1], [x, 0, 1]]", "mass_centroid_inertia")
    assert zero_mass.status == ResolutionStatus.INVALID_INPUT


# === Catálogo completo CATALOG_OPS ===


@pytest.mark.parametrize("op_name,entry", list(CATALOG_OPS.items()))
def test_catalog_ops_parse_and_execute(
    op_name: str, entry: tuple[str, str, str]
) -> None:
    title, instruction, example = entry
    assert title and instruction and example
    res = _solve(example, op_name)
    assert res.status in (
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    )
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text
    if res.graph_data:
        json.dumps(res.graph_data, allow_nan=False)
