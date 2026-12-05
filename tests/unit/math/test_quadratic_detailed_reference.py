"""Suite de referencia aislada para el generador cuadrático determinista (25 casos)."""

from __future__ import annotations

import pytest
import sympy as sp

from src.domain.modules.equations.quadratic_steps import build_quadratic_worked_steps
from src.domain.steps import EducationalStep, StepCoverage

x = sp.Symbol("x", real=True)

CASES = [
    (x**2 - 5 * x + 6, sp.S.Zero, sp.FiniteSet(2, 3)),
    (2 * x**2 - 3 * x - 2, sp.S.Zero, sp.FiniteSet(-sp.Rational(1, 2), 2)),
    (x**2 - 4, sp.S.Zero, sp.FiniteSet(-2, 2)),
    (x**2 + 4 * x + 4, sp.S.Zero, sp.FiniteSet(-2)),
    (x**2 + 1, sp.S.Zero, sp.EmptySet),
    (x**2 - 2, sp.S.Zero, sp.FiniteSet(-sp.sqrt(2), sp.sqrt(2))),
    (4 * x**2 - 12 * x + 9, sp.S.Zero, sp.FiniteSet(sp.Rational(3, 2))),
    (-((x - 2) ** 2) + 1, sp.S.Zero, sp.FiniteSet(1, 3)),
    ((x - 1) * (x - 2), sp.S.Zero, sp.FiniteSet(1, 2)),
    (2 * (x + 1) * (x - 3), sp.S.Zero, sp.FiniteSet(-1, 3)),
    (x**2, sp.S.Zero, sp.FiniteSet(0)),
    (x**2 + 2 * x + 1, 4, sp.FiniteSet(-3, 1)),
]


def flatten(tree: list[EducationalStep]):
    for step in tree:
        yield step
        yield from flatten(step.sub_steps)


@pytest.mark.parametrize("lhs,rhs,expected", CASES)
def test_complete_quadratic_and_verification(
    lhs: sp.Expr, rhs: sp.Expr | int, expected: sp.Set
) -> None:
    actual = sp.solveset(lhs - rhs, x, domain=sp.S.Reals)
    assert actual == expected
    trace = build_quadratic_worked_steps(lhs, rhs, x, sp.S.Reals, actual)
    assert trace is not None
    assert trace.coverage == StepCoverage.COMPLETE
    titles = [s.rule_name for s in trace.steps]
    assert "Forma estándar" in titles
    assert "Discriminante" in titles
    assert "Fórmula general" in titles
    assert "Comprobación en la ecuación original" in titles
    all_steps = list(flatten(trace.steps))
    assert len(all_steps) >= 12
    ids = [s.step_id for s in all_steps]
    assert len(set(ids)) == len(ids)
    assert all(s.before_latex and s.after_latex and s.explanation for s in all_steps)
    assert "\\Delta=" in trace.steps[1].after_latex


@pytest.mark.parametrize(
    "lhs,rhs",
    [(x + 1, 2), (sp.S.Zero * x**2 + 2 * x, 4), (x**3, 1), (sp.sin(x), 0)],
)
def test_not_quadratic_delegates(lhs: sp.Expr, rhs: sp.Expr | int) -> None:
    assert build_quadratic_worked_steps(lhs, rhs, x, sp.S.Reals, sp.S.EmptySet) is None


def test_domain_protects_cancellation_of_root() -> None:
    lhs = x**2 - 1
    rhs = 0
    domain = sp.Complement(sp.S.Reals, sp.FiniteSet(1))
    actual = sp.solveset(lhs, x, domain=sp.S.Reals).intersect(domain)
    assert actual == sp.FiniteSet(-1)
    trace = build_quadratic_worked_steps(lhs, rhs, x, domain, actual)
    assert trace is not None
    assert trace.coverage == StepCoverage.COMPLETE
    verifs = [
        s for s in flatten(trace.steps) if "Verificación de igualdad" in s.rule_name
    ]
    assert len(verifs) == 1


def test_parameterized_leading_coefficient_declared_conditional() -> None:
    a = sp.Symbol("a", real=True)
    lhs = a * x**2 + 2 * x + 1
    result = sp.FiniteSet((-1 + sp.sqrt(1 - a)) / a, (-1 - sp.sqrt(1 - a)) / a)
    trace = build_quadratic_worked_steps(lhs, sp.S.Zero, x, sp.S.Reals, result)
    assert trace is not None
    assert trace.coverage == StepCoverage.PARTIAL
    assert any("a=0" in warning for warning in trace.warnings)


def test_symbolic_discriminant_declared_conditional() -> None:
    b = sp.Symbol("b", real=True)
    lhs = x**2 + b * x + 1
    trace = build_quadratic_worked_steps(
        lhs, sp.S.Zero, x, sp.S.Reals, sp.ConditionSet(x, sp.Eq(lhs, 0), sp.S.Reals)
    )
    assert trace is not None
    assert trace.coverage == StepCoverage.PARTIAL
    assert any("Signo" in w for w in trace.warnings)


@pytest.mark.parametrize(
    "polynomial", [x**2 - 5 * x + 6, x**2 + 4 * x + 4, 2 * x**2 - 3 * x - 2]
)
def test_exact_factoring_alternative(polynomial: sp.Expr) -> None:
    roots = sp.solveset(polynomial, x, domain=sp.S.Reals)
    trace = build_quadratic_worked_steps(polynomial, sp.S.Zero, x, sp.S.Reals, roots)
    assert trace is not None
    assert any("Factorización" in s.rule_name for s in trace.steps)


def test_no_fake_rational_factoring_for_irrational_roots() -> None:
    lhs = x**2 - 2
    roots = sp.FiniteSet(-sp.sqrt(2), sp.sqrt(2))
    trace = build_quadratic_worked_steps(lhs, sp.S.Zero, x, sp.S.Reals, roots)
    assert trace is not None
    assert not any("Factorización" in s.rule_name for s in trace.steps)


def test_all_real_polynomial_candidates_excluded_by_domain() -> None:
    lhs = x**2 - 1
    domain = sp.S.Reals - sp.FiniteSet(-1, 1)
    trace = build_quadratic_worked_steps(lhs, sp.S.Zero, x, domain, sp.S.EmptySet)
    assert trace is not None
    assert trace.coverage == StepCoverage.COMPLETE
    excluded = [
        s
        for s in flatten(trace.steps)
        if s.rule_name == "Descartar candidata fuera del dominio"
    ]
    assert len(excluded) == 2


def test_inconsistent_reference_set_not_marked_complete() -> None:
    trace = build_quadratic_worked_steps(
        x**2 - 4, sp.S.Zero, x, sp.S.Reals, sp.S.EmptySet
    )
    assert trace is not None
    assert trace.coverage == StepCoverage.PARTIAL
    assert any("no coincide" in w for w in trace.warnings)
