"""Pruebas unitarias para PR05–PR06 (`multivariable_analysis`, DIF-01 a DIF-09)."""

from __future__ import annotations

import pytest
import sympy as sp

from src.domain.errors import StructuredMathError
from src.domain.modules.multivariable_analysis import (
    CATALOG_OPS,
    MultivariableAnalysisModule,
)
from src.domain.responses import ResolutionStatus, SolutionResponse
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


def _solve(expression: str, operation: str) -> SolutionResponse:
    parser = MathParser()
    adapter = SympyAdapter()
    module = MultivariableAnalysisModule(adapter)
    ast = parser.parse(expression, structured=True)
    return module.solve(ast, {"operation": operation})


def _sym_equal(actual_text: str, expected_expr: sp.Expr) -> bool:
    parser = MathParser()
    adapter = SympyAdapter()
    normalized = actual_text.replace("**", "^")
    actual_expr = adapter.ast_to_sympy(parser.parse(normalized))
    return sp.simplify(sp.expand(actual_expr - expected_expr)) == 0


def _related_map(res: SolutionResponse) -> dict[str, str]:
    assert res.calculation is not None
    return {r.label: r.value.canonical_text for r in res.calculation.related_results}


# === DIF-01: Límites multivariables ===


def test_dif01_limit_refutes_nonexistent_ratio() -> None:
    # §13.2: x^2 / (x^2 + y^2) en (0, 0) -> refuta (y=0 da 1, x=0 da 0)
    res = _solve("[x^2/(x^2 + y^2), [x, y], [0, 0]]", "multivar_limit")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text == "No existe"
    assert res.verification == "Verificado matemáticamente con éxito."
    related_vals = {r.value.canonical_text for r in res.calculation.related_results}
    assert {"0", "1"}.issubset(related_vals)


def test_dif01_limit_continuous_and_uniform_polar_proof() -> None:
    # Continuidad directa: x^2 + y^2 en (1, 2) -> 5
    cont = _solve("[x^2 + y^2, [x, y], [1, 2]]", "multivar_limit")
    assert cont.status == ResolutionStatus.SUCCESS
    assert cont.calculation and cont.calculation.primary_result
    assert cont.calculation.primary_result.value.canonical_text == "5"
    assert cont.verification == "Verificado matemáticamente con éxito."

    # Prueba uniforme polar: x^3 / (x^2 + y^2) en (0, 0) -> 0
    polar = _solve("[x^3/(x^2 + y^2), [x, y], [0, 0]]", "multivar_limit")
    assert polar.status == ResolutionStatus.SUCCESS
    assert polar.calculation and polar.calculation.primary_result
    assert polar.calculation.primary_result.value.canonical_text == "0"
    assert polar.verification == "Verificado matemáticamente con éxito."

    # Prueba uniforme esférica 3D: x*y*z / (x^2 + y^2 + z^2) en (0, 0, 0) -> 0
    sph = _solve("[x*y*z/(x^2 + y^2 + z^2), [x, y, z], [0, 0, 0]]", "multivar_limit")
    assert sph.status == ResolutionStatus.SUCCESS
    assert sph.calculation and sph.calculation.primary_result
    assert sph.calculation.primary_result.value.canonical_text == "0"


def test_dif01_limit_parabola_refutation_and_inconclusive_rigor() -> None:
    # Todas las rectas dan 0, pero la parábola y = x^2 da 1/2 -> No existe
    parab = _solve("[x^2*y/(x^4 + y^2), [x, y], [0, 0]]", "multivar_limit")
    assert parab.status == ResolutionStatus.SUCCESS
    assert parab.calculation and parab.calculation.primary_result
    assert parab.calculation.primary_result.value.canonical_text == "No existe"

    # Rectas y parábolas dan 0, pero NO hay prueba uniforme (falla en y = x^4)
    inc = _solve("[x^4*y/(x^8 + y^2), [x, y], [0, 0]]", "multivar_limit")
    assert inc.status == ResolutionStatus.PARTIAL
    assert any(
        "La coincidencia en trayectorias no demuestra la existencia del límite." in w
        for w in inc.warnings
    )


    # Divergencia uniforme: 1 / (x^2 + y^2) en (0, 0) -> oo con advertencia
    div = _solve("[1/(x^2 + y^2), [x, y], [0, 0]]", "multivar_limit")
    assert div.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert div.calculation and div.calculation.primary_result
    assert div.calculation.primary_result.value.canonical_text == "oo"


# === DIF-02: Parciales mixtas, Clairaut y diferenciabilidad ===


def test_dif02_mixed_partials_clairaut_and_point_diff() -> None:
    res = _solve("[x^2*y + sin(x*y), [x, y]]", "mixed_partials_diff")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.calculation and res.calculation.primary_result

    x, y = sp.symbols("x y", real=True)
    expected = 2 * x + sp.cos(x * y) - x * y * sp.sin(x * y)
    by_label = _related_map(res)
    assert _sym_equal(by_label["Parcial mixta f_xy"], expected)
    assert _sym_equal(by_label["Parcial mixta f_yx"], expected)
    assert "Diferencial total" in by_label

    # Punto diferenciable C^1
    at_pt = _solve("[x^2*y + sin(x*y), [x, y], [1, 0]]", "mixed_partials_diff")
    assert at_pt.status == ResolutionStatus.SUCCESS
    assert at_pt.calculation
    assert any(
        "Diferenciable" in r.value.canonical_text
        for r in at_pt.calculation.related_results
    )

    # Punto donde fallan las parciales (cono sqrt(x^2 + y^2) en (0, 0))
    cone = _solve("[sqrt(x^2 + y^2), [x, y], [0, 0]]", "mixed_partials_diff")
    assert cone.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert any("no implica diferenciabilidad" in w for w in cone.warnings)


# === DIF-03: Regla de la cadena y derivación implícita ===


def test_dif03_chain_rule_one_and_two_params() -> None:
    # §13.2: [x^2 + y^2, [[x, t], [y, t^2]], t] -> 2*t + 4*t^3
    t = sp.Symbol("t", real=True)
    res1 = _solve("[x^2 + y^2, [[x, t], [y, t^2]], t]", "chain_rule")
    assert res1.status == ResolutionStatus.SUCCESS
    assert res1.verification == "Verificado matemáticamente con éxito."
    assert res1.calculation and res1.calculation.primary_result
    assert _sym_equal(
        res1.calculation.primary_result.value.canonical_text, 2 * t + 4 * t**3
    )

    # 2 parámetros [u, v] con Jacobiano
    u, v = sp.symbols("u v", real=True)
    res2 = _solve("[x*y, [[x, u + v], [y, u - v]], [u, v]]", "chain_rule")
    assert res2.status == ResolutionStatus.SUCCESS
    assert res2.verification == "Verificado matemáticamente con éxito."
    assert res2.calculation and res2.calculation.primary_result
    by_label = _related_map(res2)
    assert _sym_equal(by_label["Derivada parcial ∂f/∂u"], 2 * u)
    assert _sym_equal(by_label["Derivada parcial ∂f/∂v"], -2 * v)

    # 3 variables intermedias
    res3 = _solve(
        "[x + y*z, [[x, t], [y, t^2], [z, t^3]], t]",
        "chain_rule",
    )
    assert res3.status == ResolutionStatus.SUCCESS
    assert res3.calculation and res3.calculation.primary_result
    assert _sym_equal(
        res3.calculation.primary_result.value.canonical_text, 1 + 5 * t**4
    )


def test_dif03_implicit_diff_nominal_and_degenerate() -> None:
    res = _solve("[x^2 + y^2 + z^2 = 9, [x, y], z]", "implicit_diff")
    assert res.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert any("≠ 0" in w for w in res.warnings)
    assert res.calculation
    x, y, z = sp.symbols("x y z", real=True)
    by_label = _related_map(res)
    assert _sym_equal(by_label["Derivada implícita z_x"], -x / z)
    assert _sym_equal(by_label["Derivada implícita z_y"], -y / z)

    # Caso 2D
    res_2d = _solve("[x^2 + y^2 = 1, [x], y]", "implicit_diff")
    assert res_2d.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert res_2d.calculation and res_2d.calculation.primary_result
    assert _sym_equal(res_2d.calculation.primary_result.value.canonical_text, -x / y)

    # F_z == 0 idénticamente -> rechazado
    bad = _solve("[x^2 + y^2 = 9, [x, y], z]", "implicit_diff")
    assert bad.status == ResolutionStatus.INVALID_INPUT


# === DIF-04: Plano tangente y linealización ===


def test_dif04_tangent_plane_explicit_and_implicit_vertical() -> None:
    # §13.2: [x^2 + y^2, [x, y], [1, 2]] -> z = 2*x + 4*y - 5
    res = _solve("[x^2 + y^2, [x, y], [1, 2]]", "tangent_plane")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.calculation and res.calculation.primary_result
    primary = res.calculation.primary_result.value.canonical_text
    assert primary.startswith("z = ")
    x, y = sp.symbols("x y", real=True)
    assert _sym_equal(primary.removeprefix("z = "), 2 * x + 4 * y - 5)
    by_label = _related_map(res)
    assert "5 + 2*(x - 1) + 4*(y - 2)" in by_label["Forma punto-pendiente"]

    # Superficie implícita con plano tangente VERTICAL (F_z = 0 en (3, 0, 0))
    vert = _solve("[x^2 + y^2 + z^2 = 9, [x, y, z], [3, 0, 0]]", "tangent_plane")
    assert vert.status == ResolutionStatus.SUCCESS
    assert vert.calculation and vert.calculation.primary_result
    assert vert.calculation.primary_result.value.canonical_text == "x = 3"

    # Punto fuera de la superficie -> INVALID_INPUT
    off = _solve("[x^2 + y^2 + z^2 = 9, [x, y, z], [1, 1, 1]]", "tangent_plane")
    assert off.status == ResolutionStatus.INVALID_INPUT

    # Punto singular ∇F(P) = 0 -> INVALID_INPUT
    sing = _solve("[x^2 + y^2 - z^2 = 0, [x, y, z], [0, 0, 0]]", "tangent_plane")
    assert sing.status == ResolutionStatus.INVALID_INPUT


# === DIF-05: Análisis del gradiente ===


def test_dif05_gradient_analysis_nominal_and_zero_guard() -> None:
    # §13.2: [x^2 + y^2, [x, y], [3, 4]] -> (6, 8), max 10, dir (3/5, 4/5)
    res = _solve("[x^2 + y^2, [x, y], [3, 4]]", "gradient_analysis")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.calculation and res.calculation.primary_result
    assert res.calculation.primary_result.value.canonical_text == "(6, 8)"
    by_label = _related_map(res)
    assert by_label["Tasa máxima de crecimiento ||∇f(P)||"] == "10"
    assert by_label["Dirección unitaria de máximo ascenso"] == "(3/5, 4/5)"
    assert by_label["Tasa mínima de crecimiento -||∇f(P)||"] == "-10"

    # Guardia ∇f(P) = 0: no inventa dirección unitaria
    zero = _solve("[x^2 + y^2, [x, y], [0, 0]]", "gradient_analysis")
    assert zero.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert zero.calculation and zero.calculation.primary_result
    assert zero.calculation.primary_result.value.canonical_text == "(0, 0)"
    z_labels = {
        r.label: r.value.canonical_text for r in zero.calculation.related_results
    }
    assert "No definida" in z_labels["Dirección unitaria de máximo ascenso"]


# === DIF-06: Taylor y matriz hessiana ===


def test_dif06_taylor_hessian_exp_and_bounds() -> None:
    # §13.2: [exp(x + y), [x, y], [0, 0], 2] -> 1 + x + y + (x + y)^2/2
    x, y = sp.symbols("x y", real=True)
    res = _solve("[exp(x + y), [x, y], [0, 0], 2]", "taylor_hessian")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.calculation and res.calculation.primary_result
    expected = 1 + x + y + (x + y) ** 2 / 2
    assert _sym_equal(res.calculation.primary_result.value.canonical_text, expected)
    by_label = _related_map(res)
    assert by_label["Matriz hessiana H_f(0, 0)"] == "[[1, 1], [1, 1]]"

    # Orden por defecto (= 2) sin cuarto argumento
    default_ord = _solve("[x^2 + y^2, [x, y], [1, 2]]", "taylor_hessian")
    assert default_ord.status == ResolutionStatus.SUCCESS
    assert default_ord.calculation and default_ord.calculation.primary_result
    assert _sym_equal(
        default_ord.calculation.primary_result.value.canonical_text, x**2 + y**2
    )

    # Orden fuera de [1, 4] -> rechazado
    bad_ord = _solve("[exp(x + y), [x, y], [0, 0], 5]", "taylor_hessian")
    assert bad_ord.status == ResolutionStatus.INVALID_INPUT


# === DIF-07: Extremos locales ===


def test_dif07_local_extrema_all_classes_and_degenerate() -> None:
    # §13.2 mínimo: x^2 + y^2
    res_min = _solve("[x^2 + y^2, [x, y]]", "local_extrema")
    assert res_min.status == ResolutionStatus.SUCCESS
    assert res_min.calculation and res_min.calculation.primary_result
    txt_min = res_min.calculation.primary_result.value.canonical_text
    assert "Mínimo local" in txt_min and "(0, 0)" in txt_min

    # §13.2 máximo: -x^2 - y^2
    res_max = _solve("[-x^2 - y^2, [x, y]]", "local_extrema")
    assert res_max.status == ResolutionStatus.SUCCESS
    assert res_max.calculation and res_max.calculation.primary_result
    txt_max = res_max.calculation.primary_result.value.canonical_text
    assert "Máximo local" in txt_max and "(0, 0)" in txt_max

    # §13.2 silla: x^2 - y^2
    res_sad = _solve("[x^2 - y^2, [x, y]]", "local_extrema")
    assert res_sad.status == ResolutionStatus.SUCCESS
    assert res_sad.calculation and res_sad.calculation.primary_result
    txt_sad = res_sad.calculation.primary_result.value.canonical_text
    assert "Punto de silla" in txt_sad and "(0, 0)" in txt_sad

    # §13.2 degenerado con mínimo demostrable: x^4 + y^4
    res_deg = _solve("[x^4 + y^4, [x, y]]", "local_extrema")
    assert res_deg.status == ResolutionStatus.SUCCESS
    assert res_deg.calculation and res_deg.calculation.primary_result
    txt_deg = res_deg.calculation.primary_result.value.canonical_text
    assert "Mínimo local" in txt_deg and "(0, 0)" in txt_deg

    # Superficie de Peano: (x - y^2)(x - 2*y^2) -> D = 0, todas las rectas > 0
    # Debe marcarse honestamente como Inconcluso (sin afirmar mínimo falso)
    peano = _solve("[x^2 - 3*x*y^2 + 2*y^4, [x, y]]", "local_extrema")
    assert peano.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert peano.calculation and peano.calculation.primary_result
    assert "Inconcluso" in peano.calculation.primary_result.value.canonical_text

    # 3D mínimo local
    res_3d = _solve("[x^2 + y^2 + z^2, [x, y, z]]", "local_extrema")
    assert res_3d.status == ResolutionStatus.SUCCESS
    assert res_3d.calculation and res_3d.calculation.primary_result
    assert "Mínimo local" in res_3d.calculation.primary_result.value.canonical_text


# === DIF-08: Extremos absolutos en región compacta ===


def test_dif08_absolute_extrema_disk_constant_boundary_and_rectangle() -> None:
    # §13.2: x^2 + y^2 en disco unitario -> min 0 en (0, 0), max 1 en TODA la frontera
    disk = _solve("[x^2 + y^2, [x, y], [0, 0, 1]]", "absolute_extrema")
    assert disk.status == ResolutionStatus.SUCCESS
    assert disk.verification == "Verificado matemáticamente con éxito."
    assert disk.calculation and disk.calculation.primary_result
    by_label = {
        r.label: r.value.canonical_text for r in disk.calculation.related_results
    }
    assert by_label["Mínimo absoluto"] == "0 en (0, 0)"
    assert "1 en toda la frontera" in by_label["Máximo absoluto"]
    assert "x**2 + y**2 = 1" in by_label["Máximo absoluto"]

    # Rectángulo: f = x^2 + y^2 - 2*x en [0, 3] x [-1, 1] -> min -1 en (1, 0), max 4
    rect = _solve("[x^2 + y^2 - 2*x, [x, y], [[0, 3], [-1, 1]]]", "absolute_extrema")
    assert rect.status == ResolutionStatus.SUCCESS
    assert rect.calculation
    r_labels = {
        r.label: r.value.canonical_text for r in rect.calculation.related_results
    }
    assert "-1 en (1, 0)" == r_labels["Mínimo absoluto"]
    assert r_labels["Máximo absoluto"].startswith("4 en ")
    assert "(3, -1)" in r_labels["Máximo absoluto"]
    assert "(3, 1)" in r_labels["Máximo absoluto"]

    # Disco con frontera no constante: x + y en disco unitario -> ±sqrt(2)
    disk_nc = _solve("[x + y, [x, y], [0, 0, 1]]", "absolute_extrema")
    assert disk_nc.status == ResolutionStatus.SUCCESS
    dnc = _related_map(disk_nc)
    assert dnc["Mínimo absoluto"].startswith("-sqrt(2) en ")
    assert dnc["Máximo absoluto"].startswith("sqrt(2) en ")

    # Radio no positivo rechazado
    bad_disk = _solve("[x^2 + y^2, [x, y], [0, 0, 0]]", "absolute_extrema")
    assert bad_disk.status == ResolutionStatus.INVALID_INPUT


# === DIF-09: Multiplicadores de Lagrange ===


def test_dif09_lagrange_single_double_and_degenerate_constraint() -> None:
    # §13.2: [x + y, x^2 + y^2 = 1, [x, y]] -> ±sqrt(2) en ±(sqrt(2)/2, sqrt(2)/2)
    res = _solve("[x + y, x^2 + y^2 = 1, [x, y]]", "lagrange_multipliers")
    assert res.status == ResolutionStatus.SUCCESS
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.calculation
    by_label = _related_map(res)
    assert "sqrt(2)" in by_label["Máximo restringido"]
    assert "(sqrt(2)/2, sqrt(2)/2)" in by_label["Máximo restringido"]
    assert "-sqrt(2)" in by_label["Mínimo restringido"]
    assert "(-sqrt(2)/2, -sqrt(2)/2)" in by_label["Mínimo restringido"]

    # 2 restricciones en R³: minimizar/maximizar x + y + z en z = x + y y x^2 + y^2 = 1
    res2 = _solve(
        "[x + y + z, [z = x + y, x^2 + y^2 = 1], [x, y, z]]",
        "lagrange_multipliers",
    )
    assert res2.status == ResolutionStatus.SUCCESS
    assert res2.calculation
    l2 = {r.label: r.value.canonical_text for r in res2.calculation.related_results}
    assert "2*sqrt(2)" in l2["Máximo restringido"]
    assert "-2*sqrt(2)" in l2["Mínimo restringido"]

    # Punto degenerado de la restricción (cúspide y^2 - x^3 = 0 en (0, 0))
    cusp = _solve("[x, y^2 - x^3 = 0, [x, y]]", "lagrange_multipliers")
    assert cusp.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert any("degenerados" in w for w in cusp.warnings)
    assert cusp.calculation and cusp.calculation.primary_result
    assert "(0, 0)" in cusp.calculation.primary_result.value.canonical_text

    # Demasiadas restricciones (>= número de variables) -> rechazado
    too_many = _solve(
        "[x + y, [x + y = 1, x - y = 0], [x, y]]", "lagrange_multipliers"
    )
    assert too_many.status == ResolutionStatus.INVALID_INPUT


# === Contrato de CATALOG_OPS y Seguridad ===


def test_catalog_ops_all_examples_parse_and_execute() -> None:
    parser = MathParser()
    adapter = SympyAdapter()
    module = MultivariableAnalysisModule(adapter)

    assert set(CATALOG_OPS.keys()) == set(module.handlers.keys())
    for op_id, (name, instruction, example) in CATALOG_OPS.items():
        assert name and instruction and example
        ast = parser.parse(example, structured=True)
        resp = module.solve(ast, {"operation": op_id})
        assert resp.status in (
            ResolutionStatus.SUCCESS,
            ResolutionStatus.SUCCESS_WITH_WARNINGS,
        ), f"Falló ejemplo de {op_id}: {resp.error}"
        assert resp.calculation and resp.calculation.primary_result
        assert resp.procedure and resp.procedure.steps


def test_rejects_unsafe_input_cleanly() -> None:
    parser = MathParser()
    with pytest.raises((StructuredMathError, ValueError)):
        parser.parse("[__import__('os').system('echo pwn'), [x, y]]", structured=True)
