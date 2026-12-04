"""Pruebas unitarias e integración para PR12–PR13 (SUP-01 a SUP-07)."""

from __future__ import annotations

import json

import pytest
import sympy as sp

from src.domain.modules.surface_integrals import CATALOG_OPS, SurfaceIntegralsModule
from src.domain.responses import ResolutionStatus, SolutionResponse
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter

VERIFIED_OK = "Verificado matemáticamente con éxito."


def _solve(operation: str, expression: str) -> SolutionResponse:
    parser = MathParser()
    adapter = SympyAdapter()
    module = SurfaceIntegralsModule(adapter)
    ast_node = parser.parse(expression, structured=True)
    return module.solve(ast_node, {"operation": operation})


def _assert_expr_eq(canonical_text: str, expected: sp.Expr) -> None:
    sym_locals = {s.name: s for s in expected.free_symbols}
    expr = sp.sympify(canonical_text, locals=sym_locals)
    assert sp.simplify(sp.trigsimp(expr - expected)) == 0, (
        f"Esperado {expected}, obtenido {canonical_text}"
    )


def _assert_vec_eq(canonical_text: str, expected: tuple[sp.Expr, ...]) -> None:
    sym_locals: dict[str, sp.Symbol] = {}
    for item in expected:
        for sym in item.free_symbols:
            sym_locals[sym.name] = sym
    parsed = sp.sympify(canonical_text, locals=sym_locals)
    assert isinstance(parsed, tuple) and len(parsed) == len(expected)
    for got, exp in zip(parsed, expected, strict=True):
        assert sp.simplify(sp.trigsimp(got - exp)) == 0, (
            f"Vector esperado {expected}, obtenido {canonical_text}"
        )


def _related_map(res: SolutionResponse) -> dict[str, str]:
    assert res.calculation is not None
    return {
        item.label: item.value.canonical_text
        for item in res.calculation.related_results
    }


def _assert_json_strict_graph(res: SolutionResponse, *, require_nonempty: bool) -> None:
    if require_nonempty:
        assert len(res.graph_data) >= 1
    dumped = json.dumps(res.graph_data, allow_nan=False)
    assert isinstance(dumped, str)


# === SUP-01 & SUP-02: Superficie paramétrica, normales, EFG y plano tangente ===


def test_sup01_paraboloid_cylinder_plane_and_orientation_swap() -> None:
    u, v = sp.symbols("u v", real=True)

    # §13.2 Paraboloide: r_u x r_v = (-2*u, -2*v, 1)
    parab = _solve("surface_analysis", "[[u, v, u^2 + v^2], [u, v]]")
    assert parab.status == ResolutionStatus.SUCCESS
    assert parab.calculation and parab.calculation.primary_result
    _assert_vec_eq(
        parab.calculation.primary_result.value.canonical_text,
        (-2 * u, -2 * v, sp.Integer(1)),
    )
    assert parab.verification == VERIFIED_OK
    rel = _related_map(parab)
    _assert_vec_eq(
        rel["Primera forma fundamental (E, F, G)"],
        (4 * u**2 + 1, 4 * u * v, 4 * v**2 + 1),
    )

    # §13.2 Cilindro de radio 2: ||r_u x r_v|| = 2
    cyl = _solve("surface_analysis", "[[2*cos(u), 2*sin(u), v], [u, v]]")
    assert cyl.status == ResolutionStatus.SUCCESS
    assert cyl.verification == VERIFIED_OK
    cyl_rel = _related_map(cyl)
    _assert_expr_eq(cyl_rel["Elemento de área ||r_u × r_v||"], sp.Integer(2))

    # §13.2 Plano: [u, v] -> normal unitaria (0, 0, 1); [v, u] -> (0, 0, -1)
    plane_pos = _solve("surface_analysis", "[[u, v, 0], [u, v]]")
    assert plane_pos.status == ResolutionStatus.SUCCESS
    plane_pos_rel = _related_map(plane_pos)
    _assert_vec_eq(
        plane_pos_rel["Vector normal unitario n̂"],
        (sp.Integer(0), sp.Integer(0), sp.Integer(1)),
    )

    plane_swapped = _solve("surface_analysis", "[[u, v, 0], [v, u]]")
    assert plane_swapped.status == ResolutionStatus.SUCCESS
    assert plane_swapped.calculation and plane_swapped.calculation.primary_result
    _assert_vec_eq(
        plane_swapped.calculation.primary_result.value.canonical_text,
        (sp.Integer(0), sp.Integer(0), sp.Integer(-1)),
    )
    swapped_rel = _related_map(plane_swapped)
    _assert_vec_eq(
        swapped_rel["Vector normal unitario n̂"],
        (sp.Integer(0), sp.Integer(0), sp.Integer(-1)),
    )

    # Orientación explícita -1 también invierte la normal
    plane_neg = _solve("surface_analysis", "[[u, v, 0], [u, v], -1]")
    assert plane_neg.status == ResolutionStatus.SUCCESS
    assert plane_neg.calculation and plane_neg.calculation.primary_result
    _assert_vec_eq(
        plane_neg.calculation.primary_result.value.canonical_text,
        (sp.Integer(0), sp.Integer(0), sp.Integer(-1)),
    )


def test_sup02_tangent_plane_plot_and_singular_surfaces() -> None:
    # Plano tangente al paraboloide en (u, v) = (1, 2): P0 = (1, 2, 5), N0 = (-2, -4, 1)
    # Ecuación: -2x - 4y + z = -5
    res = _solve(
        "surface_analysis",
        "[[u, v, u^2 + v^2], [u, -2, 2], [v, -2, 2], [1, 2]]",
    )
    assert res.status == ResolutionStatus.SUCCESS
    rel = _related_map(res)
    _assert_vec_eq(
        rel["Punto P₀ = r(1, 2)"], (sp.Integer(1), sp.Integer(2), sp.Integer(5))
    )
    lhs_str, rhs_str = rel["Plano tangente en P₀"].split("=")
    x, y, z = sp.symbols("x y z", real=True)
    xyz_locals = {"x": x, "y": y, "z": z}
    lhs_expr = sp.sympify(lhs_str, locals=xyz_locals)
    rhs_expr = sp.sympify(rhs_str, locals=xyz_locals)
    plane_diff = sp.simplify((lhs_expr - rhs_expr) - (-2 * x - 4 * y + z + 5))
    assert plane_diff == 0
    _assert_json_strict_graph(res, require_nonempty=True)
    trace_types = {t["type"] for t in res.graph_data}
    assert "surface" in trace_types and "scatter3d" in trace_types

    # Superficie idénticamente singular r_u x r_v = 0 -> INVALID_INPUT
    sing = _solve("surface_analysis", "[[u + v, 2*(u + v), 0], [u, v]]")
    assert sing.status == ResolutionStatus.INVALID_INPUT

    # Punto singular (polo norte de la esfera en u = 0) -> INVALID_INPUT
    pole = _solve(
        "surface_analysis",
        "[[sin(u)*cos(v), sin(u)*sin(v), cos(u)], [u, v], [0, 0]]",
    )
    assert pole.status == ResolutionStatus.INVALID_INPUT


# === SUP-03: Área e integral de superficie escalar ===


def test_sup03_surface_area_canonical_and_orientation_invariance() -> None:
    # §13.2 Esfera unitaria -> 4*pi
    sphere = _solve(
        "surface_area_scalar",
        "[1, [sin(u)*cos(v), sin(u)*sin(v), cos(u)], [u, 0, pi], [v, 0, 2*pi]]",
    )
    assert sphere.status == ResolutionStatus.SUCCESS
    assert sphere.calculation and sphere.calculation.primary_result
    _assert_expr_eq(sphere.calculation.primary_result.value.canonical_text, 4 * sp.pi)
    assert sphere.verification == VERIFIED_OK
    _assert_json_strict_graph(sphere, require_nonempty=True)

    # Intercambio de parámetros (v, u) no cambia el área escalar positiva
    sphere_swap = _solve(
        "surface_area_scalar",
        "[1, [sin(u)*cos(v), sin(u)*sin(v), cos(u)], [v, 0, 2*pi], [u, 0, pi]]",
    )
    assert sphere_swap.status == ResolutionStatus.SUCCESS
    assert sphere_swap.calculation and sphere_swap.calculation.primary_result
    _assert_expr_eq(
        sphere_swap.calculation.primary_result.value.canonical_text, 4 * sp.pi
    )

    # Orientación -1 en integral escalar conserva +4*pi y avisa
    sphere_neg = _solve(
        "surface_area_scalar",
        "[1, [sin(u)*cos(v), sin(u)*sin(v), cos(u)], [u, 0, pi], [v, 0, 2*pi], -1]",
    )
    assert sphere_neg.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert sphere_neg.calculation and sphere_neg.calculation.primary_result
    _assert_expr_eq(
        sphere_neg.calculation.primary_result.value.canonical_text, 4 * sp.pi
    )

    # §13.2 Disco unitario -> pi (usando forma abreviada sin f)
    disk = _solve(
        "surface_area_scalar",
        "[[r*cos(t), r*sin(t), 0], [r, 0, 1], [t, 0, 2*pi]]",
    )
    assert disk.status == ResolutionStatus.SUCCESS
    assert disk.calculation and disk.calculation.primary_result
    _assert_expr_eq(disk.calculation.primary_result.value.canonical_text, sp.pi)

    # §13.2 Cilindro lateral radio 2 altura 5 -> 20*pi
    cyl = _solve(
        "surface_area_scalar",
        "[1, [2*cos(t), 2*sin(t), z], [t, 0, 2*pi], [z, 0, 5]]",
    )
    assert cyl.status == ResolutionStatus.SUCCESS
    assert cyl.calculation and cyl.calculation.primary_result
    _assert_expr_eq(cyl.calculation.primary_result.value.canonical_text, 20 * sp.pi)

    # Integral escalar con f(x, y, z) = z sobre el mismo cilindro -> 50*pi
    cyl_z = _solve(
        "surface_area_scalar",
        "[z, [2*cos(t), 2*sin(t), z], [t, 0, 2*pi], [z, 0, 5]]",
    )
    assert cyl_z.status == ResolutionStatus.SUCCESS
    assert cyl_z.calculation and cyl_z.calculation.primary_result
    _assert_expr_eq(cyl_z.calculation.primary_result.value.canonical_text, 50 * sp.pi)


def test_sup03_unevaluated_and_singular_surface_guards() -> None:
    # Integral sin antiderivada cerrada elemental -> UNEVALUATED honesto
    uneval = _solve(
        "surface_area_scalar",
        "[exp(-u^2)*sqrt(1 + u^4), [u, v, 0], [u, 0, 1], [v, 0, 1]]",
    )
    assert uneval.status == ResolutionStatus.UNEVALUATED
    assert uneval.warnings
    _assert_json_strict_graph(uneval, require_nonempty=True)

    # Superficie degenerada -> INVALID_INPUT
    deg = _solve(
        "surface_area_scalar",
        "[1, [u, u, 0], [u, 0, 1], [v, 0, 1]]",
    )
    assert deg.status == ResolutionStatus.INVALID_INPUT


# === SUP-04: Flujo superficial paramétrico y sobre grafo ===


def test_sup04_flux_sphere_disk_and_graph_modes() -> None:
    # §13.2 F = [x, y, z] en esfera unitaria exterior -> 4*pi
    sph_out = _solve(
        "surface_flux",
        "[[x, y, z], [sin(u)*cos(v), sin(u)*sin(v), cos(u)], "
        "[u, 0, pi], [v, 0, 2*pi]]",
    )
    assert sph_out.status == ResolutionStatus.SUCCESS
    assert sph_out.calculation and sph_out.calculation.primary_result
    _assert_expr_eq(sph_out.calculation.primary_result.value.canonical_text, 4 * sp.pi)
    assert sph_out.verification == VERIFIED_OK
    _assert_json_strict_graph(sph_out, require_nonempty=True)
    surf_traces = [t for t in sph_out.graph_data if t["type"] == "surface"]
    assert surf_traces and "surfacecolor" in surf_traces[0]

    # Orientación invertida en esfera -> -4*pi
    sph_in = _solve(
        "surface_flux",
        "[[x, y, z], [sin(u)*cos(v), sin(u)*sin(v), cos(u)], "
        "[u, 0, pi], [v, 0, 2*pi], -1]",
    )
    assert sph_in.status == ResolutionStatus.SUCCESS
    assert sph_in.calculation and sph_in.calculation.primary_result
    _assert_expr_eq(sph_in.calculation.primary_result.value.canonical_text, -4 * sp.pi)

    # §13.2 F = [0, 0, 1] en disco unitario z = 0 (+k -> pi, -k -> -pi)
    disk_up = _solve(
        "surface_flux",
        "[[0, 0, 1], [r*cos(t), r*sin(t), 0], [r, 0, 1], [t, 0, 2*pi]]",
    )
    assert disk_up.status == ResolutionStatus.SUCCESS
    assert disk_up.calculation and disk_up.calculation.primary_result
    _assert_expr_eq(disk_up.calculation.primary_result.value.canonical_text, sp.pi)

    disk_down = _solve(
        "surface_flux",
        "[[0, 0, 1], [r*cos(t), r*sin(t), 0], [r, 0, 1], [t, 0, 2*pi], -1]",
    )
    assert disk_down.status == ResolutionStatus.SUCCESS
    assert disk_down.calculation and disk_down.calculation.primary_result
    _assert_expr_eq(disk_down.calculation.primary_result.value.canonical_text, -sp.pi)

    # Modo grafo z = g(x, y): disco unitario z = 0 con límites dependientes
    graph_up = _solve(
        "surface_flux",
        "[[0, 0, 1], 0, [x, -1, 1], [y, -sqrt(1 - x^2), sqrt(1 - x^2)]]",
    )
    assert graph_up.status == ResolutionStatus.SUCCESS
    assert graph_up.calculation and graph_up.calculation.primary_result
    _assert_expr_eq(graph_up.calculation.primary_result.value.canonical_text, sp.pi)
    _assert_json_strict_graph(graph_up, require_nonempty=True)

    graph_down = _solve(
        "surface_flux",
        "[[0, 0, 1], 0, [x, -1, 1], [y, -sqrt(1 - x^2), sqrt(1 - x^2)], -1]",
    )
    assert graph_down.status == ResolutionStatus.SUCCESS
    assert graph_down.calculation and graph_down.calculation.primary_result
    _assert_expr_eq(graph_down.calculation.primary_result.value.canonical_text, -sp.pi)

    # Comprobar que NO se multiplica dos veces por ||r_x × r_y||:
    # Para z = x^2 + y^2 y F = (0, 0, 1) sobre [-1, 1]x[-1, 1],
    # F · (-2x, -2y, 1) = 1 -> flujo exacto = 4 (no ∬ sqrt(1 + 4x^2 + 4y^2)).
    graph_parab = _solve(
        "surface_flux",
        "[[0, 0, 1], x^2 + y^2, [x, -1, 1], [y, -1, 1]]",
    )
    assert graph_parab.status == ResolutionStatus.SUCCESS
    assert graph_parab.calculation and graph_parab.calculation.primary_result
    _assert_expr_eq(
        graph_parab.calculation.primary_result.value.canonical_text, sp.Integer(4)
    )


# === SUP-05: Teorema de Stokes ===


def test_sup05_stokes_disk_shorthand_full_and_mismatch() -> None:
    # §13.2 F = [-y/2, x/2, 0] en disco unitario z = 0 (+k, CCW) -> ambos lados pi
    pos = _solve("stokes_theorem", "[[-y/2, x/2, 0], [0, 0, 0, 1]]")
    assert pos.status == ResolutionStatus.SUCCESS
    assert pos.verification == VERIFIED_OK
    assert pos.calculation and pos.calculation.primary_result
    _assert_expr_eq(pos.calculation.primary_result.value.canonical_text, sp.pi)
    rel_pos = _related_map(pos)
    _assert_expr_eq(rel_pos["Lado 1: Flujo ∬_S (∇ × F) · dS"], sp.pi)
    _assert_expr_eq(rel_pos["Lado 2: Circulación ∮_{∂S} F · dr"], sp.pi)
    _assert_json_strict_graph(pos, require_nonempty=True)

    # §13.2 Orientación invertida (-k y CW) -> ambos lados -pi
    neg = _solve("stokes_theorem", "[[-y/2, x/2, 0], [0, 0, 0, 1], -1]")
    assert neg.status == ResolutionStatus.SUCCESS
    assert neg.verification == VERIFIED_OK
    assert neg.calculation and neg.calculation.primary_result
    _assert_expr_eq(neg.calculation.primary_result.value.canonical_text, -sp.pi)
    rel_neg = _related_map(neg)
    _assert_expr_eq(rel_neg["Lado 1: Flujo ∬_S (∇ × F) · dS"], -sp.pi)
    _assert_expr_eq(rel_neg["Lado 2: Circulación ∮_{∂S} F · dr"], -sp.pi)

    # Forma explícita completa en cúpula parabólica z = 1 - r^2
    dome = _solve(
        "stokes_theorem",
        "[[-y, x, z^2], [r*cos(t), r*sin(t), 1 - r^2], [r, 0, 1], [t, 0, 2*pi], "
        "[cos(t), sin(t), 0], [t, 0, 2*pi]]",
    )
    assert dome.status == ResolutionStatus.SUCCESS
    assert dome.verification == VERIFIED_OK
    rel_dome = _related_map(dome)
    _assert_expr_eq(rel_dome["Lado 1: Flujo ∬_S (∇ × F) · dS"], 2 * sp.pi)
    _assert_expr_eq(rel_dome["Lado 2: Circulación ∮_{∂S} F · dr"], 2 * sp.pi)
    _assert_json_strict_graph(dome, require_nonempty=True)

    # Discrepancia de orientación: normal +k con frontera horaria (CW)
    mismatch = _solve(
        "stokes_theorem",
        "[[-y/2, x/2, 0], [r*cos(t), r*sin(t), 0], [r, 0, 1], [t, 0, 2*pi], "
        "[cos(t), -sin(t), 0], [t, 0, 2*pi]]",
    )
    assert mismatch.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert any("orientación" in w.lower() for w in mismatch.warnings)
    rel_mm = _related_map(mismatch)
    _assert_expr_eq(rel_mm["Lado 1: Flujo ∬_S (∇ × F) · dS"], sp.pi)
    _assert_expr_eq(rel_mm["Lado 2: Circulación ∮_{∂S} F · dr"], -sp.pi)

    # Frontera abierta rechazada
    open_curve = _solve(
        "stokes_theorem",
        "[[-y/2, x/2, 0], [r*cos(t), r*sin(t), 0], [r, 0, 1], [t, 0, 2*pi], "
        "[cos(t), sin(t), 0], [t, 0, pi]]",
    )
    assert open_curve.status == ResolutionStatus.INVALID_INPUT


# === SUP-06: Teorema de Gauss / Divergencia ===


def test_sup06_gauss_sphere_cylinder_box_and_guards() -> None:
    # §13.2 Esfera unitaria: F = [x, y, z] -> div = 3, ambos lados 4*pi
    sph = _solve("gauss_divergence", "[[x, y, z], [1]]")
    assert sph.status == ResolutionStatus.SUCCESS
    assert sph.verification == VERIFIED_OK
    assert sph.calculation and sph.calculation.primary_result
    _assert_expr_eq(sph.calculation.primary_result.value.canonical_text, 4 * sp.pi)
    rel_sph = _related_map(sph)
    _assert_expr_eq(rel_sph["Divergencia ∇ · F"], sp.Integer(3))
    _assert_expr_eq(rel_sph["Lado 1: Integral de volumen ∭_W (∇ · F) dV"], 4 * sp.pi)
    _assert_expr_eq(rel_sph["Lado 2: Flujo cerrado ∬_{∂W} F · dS"], 4 * sp.pi)
    _assert_json_strict_graph(sph, require_nonempty=True)

    # §13.2 Cilindro R = 2, H = 5: F = [y, y*z, z^2] -> div = 3*z, ambos lados 150*pi
    cyl = _solve("gauss_divergence", "[[y, y*z, z^2], [2, 5]]")
    assert cyl.status == ResolutionStatus.SUCCESS
    assert cyl.verification == VERIFIED_OK
    assert cyl.calculation and cyl.calculation.primary_result
    _assert_expr_eq(cyl.calculation.primary_result.value.canonical_text, 150 * sp.pi)
    rel_cyl = _related_map(cyl)
    z = sp.Symbol("z", real=True)
    _assert_expr_eq(rel_cyl["Divergencia ∇ · F"], 3 * z)
    _assert_expr_eq(
        rel_cyl["Lado 1: Integral de volumen ∭_W (∇ · F) dV"], 150 * sp.pi
    )
    _assert_expr_eq(rel_cyl["Lado 2: Flujo cerrado ∬_{∂W} F · dS"], 150 * sp.pi)
    _assert_expr_eq(rel_cyl["Flujo lateral"], 50 * sp.pi)
    _assert_expr_eq(rel_cyl["Flujo tapa superior"], 100 * sp.pi)
    _assert_expr_eq(rel_cyl["Flujo base inferior"], sp.Integer(0))
    _assert_json_strict_graph(cyl, require_nonempty=True)

    # Caja [0, 1] x [0, 2] x [0, 3], F = [x^2, y^2, z^2] -> div = 2x+2y+2z, flujo = 36
    box = _solve("gauss_divergence", "[[x^2, y^2, z^2], [[0, 1], [0, 2], [0, 3]]]")
    assert box.status == ResolutionStatus.SUCCESS
    assert box.verification == VERIFIED_OK
    assert box.calculation and box.calculation.primary_result
    _assert_expr_eq(
        box.calculation.primary_result.value.canonical_text, sp.Integer(36)
    )
    rel_box = _related_map(box)
    _assert_expr_eq(
        rel_box["Lado 1: Integral de volumen ∭_W (∇ · F) dV"], sp.Integer(36)
    )
    _assert_expr_eq(rel_box["Lado 2: Flujo cerrado ∬_{∂W} F · dS"], sp.Integer(36))
    _assert_json_strict_graph(box, require_nonempty=True)

    # Orientación interior (-1) advierte y niega el flujo
    sph_in = _solve("gauss_divergence", "[[x, y, z], [1], -1]")
    assert sph_in.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert any("exterior" in w.lower() for w in sph_in.warnings)
    assert sph_in.calculation and sph_in.calculation.primary_result
    _assert_expr_eq(
        sph_in.calculation.primary_result.value.canonical_text, -4 * sp.pi
    )

    # Singularidad interior en (0, 0, 0) (campo de Coulomb) rechazada
    coulomb = _solve(
        "gauss_divergence",
        "[[x/(x^2 + y^2 + z^2)^(3/2), y/(x^2 + y^2 + z^2)^(3/2), "
        "z/(x^2 + y^2 + z^2)^(3/2)], [1]]",
    )
    assert coulomb.status == ResolutionStatus.INVALID_INPUT

    # Singularidad en caja (1/x con x = 0 dentro) rechazada
    pole_box = _solve(
        "gauss_divergence",
        "[[1/x, 0, 0], [[-1, 1], [0, 1], [0, 1]]]",
    )
    assert pole_box.status == ResolutionStatus.INVALID_INPUT


# === Catálogo y paridad estricta con MathParser ===


@pytest.mark.parametrize("op_id", list(CATALOG_OPS.keys()))
def test_catalog_examples_parse_solve_and_serialize_json(op_id: str) -> None:
    title, instruction, example = CATALOG_OPS[op_id]
    assert title and instruction and example
    res = _solve(op_id, example)
    assert res.status == ResolutionStatus.SUCCESS, (
        f"Falló {op_id} con ejemplo {example!r}: {res.error}"
    )
    assert res.calculation is not None and res.calculation.primary_result is not None
    assert res.procedure is not None and len(res.procedure.steps) >= 2
    _assert_json_strict_graph(res, require_nonempty=True)
