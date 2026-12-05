"""Pruebas de regresión para procedimientos minuciosos de ecuaciones lineales.

Cubre los 20 casos de referencia técnica y la matriz completa T01-T26 de la
especificación 01_ESPECIFICACION_PROCEDIMIENTOS_ECUACIONES_LINEALES.md.
"""

from __future__ import annotations

import json

import pytest
import sympy as sp

from src.domain.expressions.ast_nodes import (
    Add,
    Equals,
    Multiply,
    NumberLiteral,
    Subtract,
    Symbol,
)
from src.domain.modules.equations.linear_ast import original_sides
from src.domain.modules.equations.linear_steps import build_linear_trace
from src.domain.modules.equations.module import EquationsModule
from src.domain.responses import ResolutionStatus
from src.domain.steps import EducationalStep, StepCoverage
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter
from src.web_bridge import preview_latex_json, serialize_solution, solve_json

x, a, b, y = sp.symbols("x a b y", real=True)


def _flatten_steps(steps: list[EducationalStep]) -> list[EducationalStep]:
    flat: list[EducationalStep] = []
    for step in steps:
        flat.append(step)
        flat.extend(_flatten_steps(step.sub_steps))
    return flat


def _solve(expr_text: str, variable: str = "x"):
    parser = MathParser()
    adapter = SympyAdapter()
    module = EquationsModule(adapter)
    return module.solve(parser.parse(expr_text), {"variable": variable})


# ---------------------------------------------------------------------------
# 1. Pruebas de referencia directa sobre build_linear_trace y original_sides
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (2 * x + 3, sp.S(11), sp.S(4)),
        (3 * x, 2 * x + 5, sp.S(5)),
        (4 * (x - 2) + 3, 2 * (x + 5) - 1, sp.S(7)),
        (-(2 * x - 3) + 5, 3 * (x - 1) - 2, sp.Rational(13, 5)),
        (x / 3 + sp.Rational(1, 2), sp.Rational(5, 6), sp.S.One),
        ((x - 1) / 2 + (x + 2) / 3, sp.Rational(5, 6), sp.Rational(4, 5)),
        (-3 * x + 4, sp.S(16), sp.S(-4)),
        (sp.Rational(1, 5) * x + sp.Rational(1, 2), sp.Rational(11, 10), sp.S(3)),
        (x + y, sp.S(3), 3 - y),
    ],
)
def test_linear_finite(left: sp.Expr, right: sp.Expr, expected: sp.Expr) -> None:
    solutions = sp.solveset(left - right, x, domain=sp.S.Reals)
    tr = build_linear_trace(left, right, x, sp.S.Reals, solutions)
    assert tr is not None
    assert [v.rule_name for v in tr.steps] == [
        "Forma estándar",
        "Coeficientes de la ecuación lineal",
        "Despeje de la incógnita",
    ]
    assert any(s.step_id == "lineal_balance_division" for s in tr.steps[-1].sub_steps)
    assert sp.simplify((left - right).subs(x, expected)) == 0
    assert tr.coverage == StepCoverage.COMPLETE


@pytest.mark.parametrize(
    "left,right,want",
    [
        (2 * (x + 1), 2 * x + 2, "identity"),
        (2 * (x + 1), 2 * x + 3, "none"),
        (sp.S.Zero, sp.S.Zero, "identity"),
        (sp.S.Zero, sp.S(3), "none"),
    ],
)
def test_degenerate_cases(left: sp.Expr, right: sp.Expr, want: str) -> None:
    solutions = sp.solveset(left - right, x, domain=sp.S.Reals)
    tr = build_linear_trace(left, right, x, sp.S.Reals, solutions)
    assert tr is not None
    assert (r"S=\varnothing" in tr.steps[-1].after_latex) == (want == "none")
    assert not any(
        q.step_id == "lineal_balance_division" for q in tr.steps[-1].sub_steps
    )


def test_parametric_cases() -> None:
    tr = build_linear_trace(a * x + b, sp.S.Zero, x, sp.S.Reals, sp.S.Reals)
    assert tr is not None
    assert tr.coverage == StepCoverage.PARTIAL
    assert tr.conditional_latex is not None
    assert r"a\neq0" in tr.conditional_latex
    assert r"b\neq0" in tr.conditional_latex
    assert r"\varnothing" in tr.conditional_latex


def test_excluded_candidate() -> None:
    dom = sp.Complement(sp.S.Reals, sp.FiniteSet(1))
    tr = build_linear_trace((x**2 - 1) / (x - 1), sp.S(2), x, dom, sp.S.EmptySet)
    assert tr is not None
    assert "lineal_excluded" in [k.step_id for k in tr.steps[2].sub_steps]
    assert any("dominio" in k.rule_name.lower() for k in tr.steps[0].sub_steps)


def test_domain_identity() -> None:
    dom = sp.Complement(sp.S.Reals, sp.FiniteSet(0))
    tr = build_linear_trace(sp.S.One, sp.S.One, x, dom, dom)
    assert tr is not None
    assert tr.coverage == StepCoverage.COMPLETE
    assert sp.latex(dom) in tr.steps[2].after_latex


def test_balanced_operations() -> None:
    tr = build_linear_trace(3 * x, 2 * x + 5, x, sp.S.Reals, sp.FiniteSet(5))
    assert tr is not None
    names = [v.rule_name for v in tr.steps[0].sub_steps]
    assert "Restar el término variable en ambos miembros" in names
    assert "Restar la constante en ambos miembros" in names
    assert any("3 x-(2 x)" in q.before_latex for q in tr.steps[0].sub_steps)


def test_source_ast_preserves_parentheses() -> None:
    ast = Equals(
        Add(
            Multiply(NumberLiteral(4), Subtract(Symbol("x"), NumberLiteral(2))),
            NumberLiteral(3),
        ),
        NumberLiteral(9),
    )
    left, right = original_sides(ast, SympyAdapter())
    assert "x - 2" in sp.latex(left)
    tr = build_linear_trace(left, right, x, sp.S.Reals, sp.FiniteSet(sp.Rational(7, 2)))
    assert tr is not None
    assert any("distributiva" in q.rule_name.lower() for q in tr.steps[0].sub_steps)


def test_no_quadratic_hijack() -> None:
    assert build_linear_trace(x**2, sp.S(4), x, sp.S.Reals, sp.FiniteSet(-2, 2)) is None


def test_step_ids_unique() -> None:
    tr = build_linear_trace(3 * x, 2 * x + 5, x, sp.S.Reals, sp.FiniteSet(5))
    assert tr is not None
    nodes = _flatten_steps(list(tr.steps))
    assert len({s.step_id for s in nodes}) == len(nodes)


# ---------------------------------------------------------------------------
# 2. Matriz completa T01-T26 a través de EquationsModule.solve()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_id,expr_text,expected_token,expected_sub_ids",
    [
        (
            "T01",
            "2*x+3=11",
            "x = 4",
            (
                "lineal_balance_subtraction",
                "lineal_balance_division",
                "lineal_verify",
            ),
        ),
        (
            "T02",
            "3*x=2*x+5",
            "x = 5",
            ("lineal_move_variable", "lineal_move_constant", "lineal_verify"),
        ),
        (
            "T03",
            "4*(x-2)+3=2*(x+5)-1",
            "x = 7",
            (
                "lineal_dist_izquierdo_1",
                "lineal_dist_derecho_1",
                "lineal_verify",
            ),
        ),
        (
            "T04",
            "-(2*x-3)+5=3*(x-1)-2",
            "13/5",
            (
                "lineal_dist_izquierdo_1",
                "lineal_dist_derecho_1",
                "lineal_verify",
            ),
        ),
        (
            "T05",
            "x/3+1/2=5/6",
            "x = 1",
            ("lineal_clear_denominator", "lineal_verify"),
        ),
        (
            "T06",
            "(x-1)/2+(x+2)/3=5/6",
            "4/5",
            ("lineal_clear_denominator", "lineal_verify"),
        ),
        ("T07", "-3*x+4=16", "x = -4", ("lineal_balance_division", "lineal_verify")),
        ("T08", "0.2*x+0.5=1.1", "3", ("lineal_balance_division", "lineal_verify")),
        (
            "T17",
            "x^2-x^2+x=4",
            "x = 4",
            ("lineal_cancel_higher_degree", "lineal_verify"),
        ),
    ],
)
def test_matrix_finite_linear_cases(
    case_id: str,
    expr_text: str,
    expected_token: str,
    expected_sub_ids: tuple[str, ...],
) -> None:
    response = _solve(expr_text)
    assert response.status == ResolutionStatus.SUCCESS, case_id
    assert response.calculation is not None
    assert expected_token in response.calculation.primary_result.value.canonical_text

    procedure = response.procedure
    assert procedure is not None
    assert procedure.coverage == StepCoverage.COMPLETE, case_id
    root = procedure.steps[0]
    assert [s.rule_name for s in root.sub_steps] == [
        "Forma estándar",
        "Coeficientes de la ecuación lineal",
        "Despeje de la incógnita",
    ]
    all_nodes = _flatten_steps(procedure.steps)
    all_ids = {s.step_id for s in all_nodes}
    assert len(all_ids) == len(all_nodes), f"{case_id}: step_ids duplicados"
    for required_id in expected_sub_ids:
        assert required_id in all_ids, f"{case_id}: falta {required_id} en {all_ids}"


def test_t05_t06_fractions_mention_mcm() -> None:
    for expr_text in ("x/3+1/2=5/6", "(x-1)/2+(x+2)/3=5/6"):
        response = _solve(expr_text)
        assert response.procedure is not None
        all_nodes = _flatten_steps(response.procedure.steps)
        clear_steps = [s for s in all_nodes if s.step_id == "lineal_clear_denominator"]
        assert clear_steps
        explanation = clear_steps[0].explanation.lower()
        assert "m.c.m." in explanation or "6" in explanation


@pytest.mark.parametrize(
    "case_id,expr_text,expected_kind,forbidden_before",
    [
        ("T09", "2*(x+1)=2*x+2", "reals", "True"),
        ("T10", "2*(x+1)=2*x+3", "empty", "False"),
        ("T11", "0*x=0", "reals", "True"),
        ("T12", "0*x=3", "empty", "False"),
        ("T14", "a*x+2=a*x+4", "empty", "False"),
        ("T21", "x=x", "reals", "True"),
        ("T22", "x=x+1", "empty", "False"),
        ("T23", "3*x=3*x", "reals", "True"),
        ("T24", "3*x=3*x+2", "empty", "False"),
    ],
)
def test_matrix_identities_and_contradictions(
    case_id: str,
    expr_text: str,
    expected_kind: str,
    forbidden_before: str,
) -> None:
    response = _solve(expr_text)
    assert response.status == ResolutionStatus.SUCCESS, case_id
    assert response.calculation is not None
    text = response.calculation.primary_result.value.canonical_text
    if expected_kind == "reals":
        assert "Todos los números reales" in text or "Reals" in text, case_id
    else:
        assert "No existe solución real" in text or "EmptySet" in text, case_id

    procedure = response.procedure
    assert procedure is not None
    assert procedure.coverage == StepCoverage.COMPLETE, case_id
    root = procedure.steps[0]
    assert forbidden_before not in root.before_latex, f"{case_id}: before colapsado"
    all_nodes = _flatten_steps(procedure.steps)
    all_ids = {s.step_id for s in all_nodes}
    assert "lineal_balance_division" not in all_ids, f"{case_id}: división por 0"
    assert "lineal_degenerate" in all_ids, case_id
    assert len(all_ids) == len(all_nodes)


def test_t13_parametric_ax_plus_b_branches() -> None:
    response = _solve("a*x+b=0")
    assert response.status == ResolutionStatus.PARTIAL
    assert response.calculation is not None
    latex = response.calculation.primary_result.value.latex
    assert r"a\neq0" in latex
    assert r"b\neq0" in latex
    assert r"\varnothing" in latex
    assert response.procedure is not None
    assert response.procedure.coverage == StepCoverage.PARTIAL
    all_ids = {s.step_id for s in _flatten_steps(response.procedure.steps)}
    assert "lineal_parameter_branches" in all_ids
    assert "lineal_balance_division" not in all_ids


def test_t15_x_over_x_equals_1_preserves_domain() -> None:
    response = _solve("x/x=1")
    assert response.status == ResolutionStatus.SUCCESS
    assert response.calculation is not None
    text = response.calculation.primary_result.value.canonical_text
    assert "Interval.open(-oo, 0)" in text and "Interval.open(0, oo)" in text
    assert response.procedure is not None
    all_nodes = _flatten_steps(response.procedure.steps)
    all_ids = {s.step_id for s in all_nodes}
    assert "lineal_original_domain" in all_ids
    assert "lineal_balance_division" not in all_ids


def test_t16_excluded_candidate_end_to_end() -> None:
    response = _solve("(x^2-1)/(x-1)=2")
    assert response.status == ResolutionStatus.SUCCESS
    assert response.calculation is not None
    result_text = response.calculation.primary_result.value.canonical_text
    assert "No existe solución real" in result_text
    assert response.procedure is not None
    all_ids = {s.step_id for s in _flatten_steps(response.procedure.steps)}
    assert "lineal_original_domain" in all_ids
    assert "lineal_excluded" in all_ids


def test_t18_t19_non_linear_regression_protection() -> None:
    # T18: cuadrática intacta
    quad = _solve("x^2=4")
    assert quad.status == ResolutionStatus.SUCCESS
    assert quad.procedure is not None
    quad_rules = [s.rule_name for s in quad.procedure.steps[0].sub_steps]
    assert "Discriminante" in quad_rules
    assert "Fórmula general" in quad_rules

    # T19: trascendente intacta
    trig = _solve("sin(x)=0")
    assert trig.status == ResolutionStatus.SUCCESS
    assert trig.procedure is not None
    assert trig.procedure.coverage == StepCoverage.PARTIAL
    trig_ids = {s.step_id for s in _flatten_steps(trig.procedure.steps)}
    assert "lineal_balance_division" not in trig_ids


def test_t20_two_symbols_explicit_variable() -> None:
    response = _solve("x+y=3", variable="x")
    assert response.status == ResolutionStatus.SUCCESS
    assert response.calculation is not None
    assert "3 - y" in response.calculation.primary_result.value.canonical_text
    assert response.procedure is not None
    assert response.procedure.coverage == StepCoverage.COMPLETE
    all_nodes = _flatten_steps(response.procedure.steps)
    assert any("parámetro" in node.explanation.lower() for node in all_nodes)
    assert any(node.step_id == "lineal_verify" for node in all_nodes)


def test_t25_t26_rational_reducible_domain_preserved() -> None:
    # T25: x/(x-1) = 1 -> EmptySet, dominio R\{1}
    r25 = _solve("x/(x-1)=1")
    assert r25.status == ResolutionStatus.SUCCESS
    assert r25.calculation is not None
    r25_text = r25.calculation.primary_result.value.canonical_text
    assert "No existe solución real" in r25_text
    assert r25.procedure is not None
    ids25 = {s.step_id for s in _flatten_steps(r25.procedure.steps)}
    assert "lineal_original_domain" in ids25
    assert "lineal_balance_division" not in ids25

    # T26: 1/(x-2) = 1/(x-2) -> Reals \ {2}
    r26 = _solve("1/(x-2)=1/(x-2)")
    assert r26.status == ResolutionStatus.SUCCESS
    assert r26.calculation is not None
    text26 = r26.calculation.primary_result.value.canonical_text
    assert "Interval.open(-oo, 2)" in text26 and "Interval.open(2, oo)" in text26
    assert r26.procedure is not None
    ids26 = {s.step_id for s in _flatten_steps(r26.procedure.steps)}
    assert "lineal_original_domain" in ids26


def test_web_bridge_serialization_and_preview_preserve_equations() -> None:
    # Preview no debe colapsar x=x ni x=x+1 a True/False
    prev_id = json.loads(
        preview_latex_json(
            json.dumps({"expression": "x = x", "module_id": "equations"})
        )
    )
    assert prev_id["ok"] is True
    assert prev_id["valid"] is True
    assert "True" not in prev_id["latex"]
    assert "=" in prev_id["latex"]

    prev_contra = json.loads(
        preview_latex_json(
            json.dumps({"expression": "x = x + 1", "module_id": "equations"})
        )
    )
    assert prev_contra["ok"] is True
    assert prev_contra["valid"] is True
    assert "False" not in prev_contra["latex"]
    assert "=" in prev_contra["latex"]

    # solve_json serializa recursivamente los 3 pasos y sus subpasos
    raw = json.loads(
        solve_json(
            json.dumps(
                {
                    "expression": "3*x = 2*x + 5",
                    "module_id": "equations",
                    "parameters": {"variable": "x"},
                }
            )
        )
    )
    assert raw["ok"] is True
    steps = raw["data"]["procedure"]["steps"]
    assert len(steps) == 1
    assert len(steps[0]["sub_steps"]) == 3
    assert len(steps[0]["sub_steps"][0]["sub_steps"]) >= 2
    assert len(steps[0]["sub_steps"][2]["sub_steps"]) >= 4

    # Verificar que serialize_solution sobre caso paramétrico conserva status partial
    param_serialized = serialize_solution(_solve("a*x+b=0"))
    assert param_serialized["status"] == "partial"
    assert param_serialized["procedure"]["coverage"] == "partial"
