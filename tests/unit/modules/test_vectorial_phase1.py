"""Pruebas unitarias e integración para PR00 + PR01 (VEC-01 a VEC-05)."""

from __future__ import annotations

import json

import pytest
import sympy as sp

from src.application.build_math_runtime import build_math_runtime
from src.domain.responses import ResolutionStatus
from src.web_bridge import catalog_json, solve_json


def _solve(module_id: str, expression: str, operation: str):
    use_case = build_math_runtime()
    return use_case.execute(expression, module_id, {"operation": operation})


# === VEC-01: Álgebra vectorial R2 / R3 ===


def test_vec01_algebra_nominal_and_identities() -> None:
    dot_res = _solve("vectors", "[[1, 2, 3], [4, 5, 6]]", "dot")
    assert dot_res.status == ResolutionStatus.SUCCESS
    assert dot_res.calculation and dot_res.calculation.primary_result
    assert dot_res.calculation.primary_result.value.canonical_text == "32"

    cross_res = _solve("vectors", "[[1, 0, 0], [0, 1, 0]]", "cross")
    assert cross_res.status == ResolutionStatus.SUCCESS
    assert cross_res.calculation and cross_res.calculation.primary_result
    assert cross_res.calculation.primary_result.value.canonical_text == "(0, 0, 1)"
    assert cross_res.verification == "Verificado matemáticamente con éxito."

    # Antisimetría u x v = -(v x u)
    rev_cross = _solve("vectors", "[[0, 1, 0], [1, 0, 0]]", "cross")
    assert rev_cross.calculation and rev_cross.calculation.primary_result
    assert rev_cross.calculation.primary_result.value.canonical_text == "(0, 0, -1)"

    add_res = _solve("vectors", "[[1, -2], [3, 5]]", "add")
    assert add_res.calculation and add_res.calculation.primary_result
    assert add_res.calculation.primary_result.value.canonical_text == "(4, 3)"

    norm_res = _solve("vectors", "[3, 4]", "norm")
    assert norm_res.calculation and norm_res.calculation.primary_result
    assert norm_res.calculation.primary_result.value.canonical_text == "5"

    unit_res = _solve("vectors", "[3, 4, 0]", "unit")
    assert unit_res.calculation and unit_res.calculation.primary_result
    assert unit_res.calculation.primary_result.value.canonical_text == "(3/5, 4/5, 0)"

    triple_res = _solve("vectors", "[[1, 0, 0], [0, 2, 0], [0, 0, 3]]", "triple_scalar")
    assert triple_res.calculation and triple_res.calculation.primary_result
    assert triple_res.calculation.primary_result.value.canonical_text == "6"


def test_vec01_degenerate_and_dimension_guards() -> None:
    # No normalizar vector nulo
    zero_unit = _solve("vectors", "[0, 0, 0]", "unit")
    assert zero_unit.status == ResolutionStatus.INVALID_INPUT

    # Producto cruz no aplica a R2
    r2_cross = _solve("vectors", "[[1, 2], [3, 4]]", "cross")
    assert r2_cross.status == ResolutionStatus.INVALID_INPUT

    # Dimensiones incompatibles
    mismatch = _solve("vectors", "[[1, 2], [1, 2, 3]]", "dot")
    assert mismatch.status == ResolutionStatus.INVALID_INPUT


# === VEC-02: Proyecciones y ángulos ===


def test_vec02_projection_angle_and_direction_cosines() -> None:
    proj = _solve("vectors", "[[3, 4], [1, 0]]", "projection")
    assert proj.status == ResolutionStatus.SUCCESS
    assert proj.calculation and proj.calculation.primary_result
    assert proj.calculation.primary_result.value.canonical_text == "(3, 0)"
    assert proj.verification == "Verificado matemáticamente con éxito."
    related_texts = [r.value.canonical_text for r in proj.calculation.related_results]
    assert "(0, 4)" in related_texts

    # Proyección sobre vector cero rechazada
    proj_zero = _solve("vectors", "[[3, 4], [0, 0]]", "projection")
    assert proj_zero.status == ResolutionStatus.INVALID_INPUT

    ang = _solve("vectors", "[[1, 0], [0, 1]]", "angle")
    assert ang.status == ResolutionStatus.SUCCESS
    assert ang.calculation and ang.calculation.primary_result
    assert (
        sp.simplify(
            sp.sympify(ang.calculation.primary_result.value.canonical_text)
            - sp.pi / 2
        )
        == 0
    )

    dircos = _solve("vectors", "[1, 2, 2]", "direction_cosines")
    assert dircos.status == ResolutionStatus.SUCCESS
    assert dircos.calculation and dircos.calculation.primary_result
    assert (
        dircos.calculation.primary_result.value.canonical_text == "(1/3, 2/3, 2/3)"
    )


# === VEC-03: Rectas y planos en R3 ===


def test_vec03_lines_and_planes_3d() -> None:
    plane = _solve(
        "analytic_geometry_3d",
        "[[0, 0, 0], [1, 0, 0], [0, 1, 0]]",
        "plane_three_points",
    )
    assert plane.status == ResolutionStatus.SUCCESS
    assert plane.calculation and plane.calculation.primary_result
    assert plane.calculation.primary_result.value.canonical_text == "z = 0"
    assert plane.verification == "Verificado matemáticamente con éxito."

    # Puntos colineales rechazados
    collinear = _solve(
        "analytic_geometry_3d",
        "[[0, 0, 0], [1, 1, 1], [2, 2, 2]]",
        "plane_three_points",
    )
    assert collinear.status == ResolutionStatus.INVALID_INPUT

    # Recta con componente nula en vector director (no debe dividir por 0)
    line = _solve(
        "analytic_geometry_3d",
        "[[1, 2, 3], [0, 1, 2]]",
        "line_point_dir",
    )
    assert line.status == ResolutionStatus.SUCCESS
    assert line.calculation and line.calculation.primary_result
    assert "(1, t + 2, 2*t + 3)" in line.calculation.primary_result.value.canonical_text

    # Intersección de planos x + y + z - 3 = 0 y x - y = 0
    inter = _solve(
        "analytic_geometry_3d",
        "[[1, 1, 1, -3], [1, -1, 0, 0]]",
        "planes_intersection",
    )
    assert inter.status == ResolutionStatus.SUCCESS
    assert inter.verification == "Verificado matemáticamente con éxito."

    # Planos paralelos disjuntos
    parallel = _solve(
        "analytic_geometry_3d",
        "[[1, 0, 0, -1], [2, 0, 0, -5]]",
        "planes_intersection",
    )
    assert parallel.status == ResolutionStatus.SUCCESS
    assert parallel.calculation and parallel.calculation.primary_result
    assert (
        "Sin intersección"
        in parallel.calculation.primary_result.value.canonical_text
    )


# === VEC-04: Distancias y ángulos 3D ===


def test_vec04_distances_and_angles_3d() -> None:
    d_pp = _solve(
        "analytic_geometry_3d",
        "[[0, 0, 3], [0, 0, 0], [0, 0, 1]]",
        "dist_point_plane",
    )
    assert d_pp.status == ResolutionStatus.SUCCESS
    assert d_pp.calculation and d_pp.calculation.primary_result
    assert d_pp.calculation.primary_result.value.canonical_text == "3"

    d_pl = _solve(
        "analytic_geometry_3d",
        "[[0, 3, 4], [0, 0, 0], [1, 0, 0]]",
        "dist_point_line",
    )
    assert d_pl.status == ResolutionStatus.SUCCESS
    assert d_pl.calculation and d_pl.calculation.primary_result
    assert d_pl.calculation.primary_result.value.canonical_text == "5"

    # Rectas alabeadas: eje x y recta paralela a eje y en z = 2 -> d = 2
    d_skew = _solve(
        "analytic_geometry_3d",
        "[[0, 0, 0], [1, 0, 0], [0, 0, 2], [0, 1, 0]]",
        "dist_lines",
    )
    assert d_skew.status == ResolutionStatus.SUCCESS
    assert d_skew.calculation and d_skew.calculation.primary_result
    assert d_skew.calculation.primary_result.value.canonical_text == "2"

    # Rectas paralelas (no deben caer en división por cero de u x v)
    d_par = _solve(
        "analytic_geometry_3d",
        "[[0, 0, 0], [1, 0, 0], [0, 0, 4], [2, 0, 0]]",
        "dist_lines",
    )
    assert d_par.status == ResolutionStatus.SUCCESS
    assert d_par.calculation and d_par.calculation.primary_result
    assert d_par.calculation.primary_result.value.canonical_text == "4"

    ang_lp = _solve(
        "analytic_geometry_3d",
        "[[0, 0, 1], [0, 0, 1]]",
        "angle_line_plane",
    )
    assert ang_lp.status == ResolutionStatus.SUCCESS
    assert ang_lp.calculation and ang_lp.calculation.primary_result
    assert (
        sp.simplify(
            sp.sympify(ang_lp.calculation.primary_result.value.canonical_text)
            - sp.pi / 2
        )
        == 0
    )


# === VEC-05: Coordenadas polares, cilíndricas y esféricas ===


def test_vec05_coordinates_points_origin_and_surfaces() -> None:
    # Caso obligatorio: (-4, 4*sqrt(3), 6) -> (8, 2*pi/3, 6)
    cyl = _solve("coordinates", "[-4, 4*sqrt(3), 6]", "cart_to_cylindrical")
    assert cyl.status == ResolutionStatus.SUCCESS
    assert cyl.calculation and cyl.calculation.primary_result
    assert cyl.calculation.primary_result.value.canonical_text == "(8, 2*pi/3, 6)"
    assert cyl.verification == "Verificado matemáticamente con éxito."

    # Origen en esféricas NO debe inventar ángulos únicos
    orig = _solve("coordinates", "[0, 0, 0]", "cart_to_spherical")
    assert orig.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert orig.warnings
    assert orig.calculation and orig.calculation.primary_result
    assert "arbitrario" in orig.calculation.primary_result.value.canonical_text

    # Superficie x^2 + y^2 + 2*z = 18 -> r^2 + 2*z = 18
    surf_cyl = _solve(
        "coordinates", "x^2 + y^2 + 2*z = 18", "surface_to_cylindrical"
    )
    assert surf_cyl.status == ResolutionStatus.SUCCESS
    assert surf_cyl.calculation and surf_cyl.calculation.primary_result
    assert surf_cyl.calculation.primary_result.value.canonical_text == "r**2 + 2*z = 18"

    # Superficie x^2 + y^2 + z^2 = 25 -> rho = 5
    surf_sph = _solve(
        "coordinates", "x^2 + y^2 + z^2 = 25", "surface_to_spherical"
    )
    assert surf_sph.status == ResolutionStatus.SUCCESS
    assert surf_sph.calculation and surf_sph.calculation.primary_result
    assert surf_sph.calculation.primary_result.value.canonical_text == "rho = 5"


# === Puente Web JSON y Seguridad ===


@pytest.mark.parametrize(
    ("module_id", "expr", "op", "expected"),
    [
        ("vectors", "[[1, 0, 0], [0, 1, 0]]", "cross", "(0, 0, 1)"),
        (
            "analytic_geometry_3d",
            "[[0, 0, 3], [0, 0, 0], [0, 0, 1]]",
            "dist_point_plane",
            "3",
        ),
        ("coordinates", "[-4, 4*sqrt(3), 6]", "cart_to_cylindrical", "(8, 2*pi/3, 6)"),
    ],
)
def test_web_bridge_serializes_pr01_modules(
    module_id: str, expr: str, op: str, expected: str
) -> None:
    cat = json.loads(catalog_json())
    ids = {m["id"] for m in cat["data"]["modules"]}
    assert {"vectors", "analytic_geometry_3d", "coordinates"}.issubset(ids)

    raw = solve_json(
        json.dumps(
            {
                "expression": expr,
                "module_id": module_id,
                "parameters": {"operation": op},
            }
        )
    )
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["data"]["status"] == "success"
    assert (
        payload["data"]["calculation"]["primary_result"]["value"]["canonical_text"]
        == expected
    )


def test_pr01_rejects_unsafe_input_cleanly() -> None:
    unsafe = _solve("vectors", "[__import__('os').system('echo pwn'), 1]", "norm")
    assert unsafe.status == ResolutionStatus.INVALID_INPUT
