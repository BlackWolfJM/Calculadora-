"""Pruebas de regresión para los hallazgos de code-reviewer y security-reviewer."""

from __future__ import annotations

import json

from src.application.build_math_runtime import build_math_runtime
from src.domain.responses import ResolutionStatus
from src.domain.steps import EducationalStep, StepCoverage
from src.web_bridge import preview_latex_json


def _flatten(steps: list[EducationalStep]) -> list[EducationalStep]:
    out: list[EducationalStep] = []
    for step in steps:
        out.append(step)
        out.extend(_flatten(step.sub_steps))
    return out


def test_cr1_decimal_exactness_consistent_between_solver_and_steps() -> None:
    rt = build_math_runtime()

    r1 = rt.execute("0.1*x+0.2*x=0.3*x", "equations", {"variable": "x"})
    assert r1.status == ResolutionStatus.SUCCESS
    assert r1.calculation is not None
    r1_text = r1.calculation.primary_result.value.canonical_text
    assert "Todos los números reales" in r1_text
    assert r1.procedure is not None
    assert r1.procedure.coverage == StepCoverage.COMPLETE

    r2 = rt.execute("0.1+0.2=0.3", "equations", {"variable": "x"})
    assert r2.status == ResolutionStatus.SUCCESS
    assert r2.calculation is not None
    r2_text = r2.calculation.primary_result.value.canonical_text
    assert "Todos los números reales" in r2_text

    r3 = rt.execute("0.1*x^2+0.2*x-0.3=0", "equations", {"variable": "x"})
    assert r3.status == ResolutionStatus.SUCCESS
    assert r3.warnings == []
    assert r3.calculation is not None
    ans3 = r3.calculation.primary_result.value.canonical_text
    assert "-3" in ans3 and "1" in ans3
    assert r3.procedure is not None
    assert r3.procedure.coverage == StepCoverage.COMPLETE


def test_cr2_parameter_denominator_not_dropped_silently() -> None:
    r = build_math_runtime().execute("x/a=1", "equations", {"variable": "x"})
    assert r.status == ResolutionStatus.PARTIAL
    assert r.procedure is not None
    assert r.procedure.coverage == StepCoverage.PARTIAL
    assert r.calculation is not None
    assert r"\neq 0" in r.calculation.primary_result.value.latex
    ids = {s.step_id for s in _flatten(r.procedure.steps)}
    assert "lineal_param_denom_condition" in ids


def test_cr3_domain_fallback_and_unsimplified_zero_quadratic_coeff() -> None:
    rt = build_math_runtime()

    # Dominio con denominador variable en grado 2 nunca reclama COMPLETE sin dominio
    r_dom = rt.execute("x^2+1/(x-2)=4+1/(x-2)", "equations", {"variable": "x"})
    assert r_dom.procedure is not None
    assert r_dom.procedure.coverage == StepCoverage.PARTIAL
    assert r_dom.calculation is not None
    assert "x = -2" in r_dom.calculation.primary_result.value.canonical_text

    r_param_dom = rt.execute("x^2+1/(x-y)=4+1/(x-y)", "equations", {"variable": "x"})
    assert r_param_dom.procedure is not None
    assert r_param_dom.procedure.coverage == StepCoverage.PARTIAL

    # Coeficiente cuadrático simbólicamente nulo -> lineal, sin discriminante
    r_lin = rt.execute(
        "(sin(1)^2+cos(1)^2-1)*x^2+x=1", "equations", {"variable": "x"}
    )
    assert r_lin.procedure is not None
    all_steps = _flatten(r_lin.procedure.steps)
    assert all("Discriminante" not in s.rule_name for s in all_steps)
    assert r_lin.calculation is not None
    assert "x = 1" in r_lin.calculation.primary_result.value.canonical_text


def test_cr4_quadratic_partial_exclusion_and_non_real_coefficients() -> None:
    rt = build_math_runtime()

    # Una de dos raíces excluida por dominio ln(x-2) -> debe emitir quad_excluded_1
    r_ln = rt.execute(
        "x^2-5*x+6+ln(x-2)-ln(x-2)=0", "equations", {"variable": "x"}
    )
    assert r_ln.procedure is not None
    ids = {s.step_id for s in _flatten(r_ln.procedure.steps)}
    assert "quad_excluded_1" in ids

    # Coeficientes complejos (sqrt(-1)) no deben emitir S_R = EmptySet sobre S = {0}
    r_c = rt.execute("x^2+sqrt(-1)*x=0", "equations", {"variable": "x"})
    assert r_c.procedure is not None
    ids_c = {s.step_id for s in _flatten(r_c.procedure.steps)}
    assert "quad_complex" not in ids_c


def test_cr5_partial_linear_coverage_sets_partial_status() -> None:
    r = build_math_runtime().execute(
        "1/(x-y)+x=1/(x-y)+2", "equations", {"variable": "x"}
    )
    assert r.procedure is not None
    assert r.procedure.coverage == StepCoverage.PARTIAL
    assert r.status == ResolutionStatus.PARTIAL


def test_cr7_quadratic_uses_selected_variable_symbol_in_latex() -> None:
    r = build_math_runtime().execute("t^2-5*t+6=0", "equations", {"variable": "t"})
    assert r.procedure is not None
    steps = _flatten(r.procedure.steps)
    formula_step = next(s for s in steps if s.step_id == "quad_formula_general")
    signs_step = next(s for s in steps if s.step_id == "quad_formula_signs")
    assert formula_step.after_latex.startswith("t=")
    assert "t_+" in signs_step.after_latex and "t_-" in signs_step.after_latex


def test_cr8_non_finite_division_by_zero_and_preview_power_guard() -> None:
    r = build_math_runtime().execute("1/0=x", "equations", {"variable": "x"})
    assert r.procedure is not None
    all_latex = " ".join(
        f"{s.before_latex} {s.after_latex}" for s in _flatten(r.procedure.steps)
    )
    assert r"\tilde{\infty}" not in all_latex

    # preview_latex_json no debe eludir la guarda de potencias en igualdades
    prev = json.loads(
        preview_latex_json(
            json.dumps({"expression": "2^(10^6)=x", "module_id": "equations"})
        )
    )
    assert prev["ok"] is True
    assert prev["valid"] is False


def test_sec1_variable_parameter_injection_blocked() -> None:
    rt = build_math_runtime()
    for mod in ("integrals", "derivatives", "equations"):
        res = rt.execute("1", mod, {"variable": "(lambda: 42)()"})
        assert res.status == ResolutionStatus.INVALID_INPUT
        assert res.calculation is None


def test_sec2_nested_and_additive_symbolic_power_dos_blocked() -> None:
    rt = build_math_runtime()
    for payload in (
        "((x+1)^100)^100 = 0",
        "(x+y+z+1)^100 = 0",
        "(a+b+c+1)^20*x = 1",
        "(a+b+c+1)^15*x^2 - 1 = 0",
    ):
        res = rt.execute(payload, "equations", {"variable": "x"})
        assert res.status == ResolutionStatus.INVALID_INPUT

