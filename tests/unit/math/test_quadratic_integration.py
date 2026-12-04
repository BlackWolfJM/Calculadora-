"""Pruebas de integración runtime/AST/web para ecuaciones cuadráticas (Q01-Q32)."""

from __future__ import annotations

import json

import pytest

from src.application.build_math_runtime import build_math_runtime
from src.domain.responses import ResolutionStatus
from src.domain.steps import EducationalStep, StepCoverage
from src.web_bridge import solve_json


def flatten(steps: list[EducationalStep]):
    for step in steps:
        yield step
        yield from flatten(step.sub_steps)


# ---------------------------------------------------------------------------
# 1. Matriz Q01-Q12, Q15-Q25 (cuadráticas puras/completas sobre R)
# ---------------------------------------------------------------------------

QUADRATIC_CASES = [
    ("Q01", "x^2-5*x+6=0", ("2", "3"), True),
    ("Q02", "2*x^2-3*x-2=0", ("-1/2", "2"), True),
    ("Q03", "x^2-4=0", ("-2", "2"), True),
    ("Q04", "x^2+4*x+4=0", ("-2",), True),
    ("Q05", "x^2+1=0", (), False),
    ("Q06", "x^2-2=0", ("sqrt(2)",), False),
    ("Q07", "4*x^2-12*x+9=0", ("3/2",), True),
    ("Q08", "-(x-2)^2+1=0", ("1", "3"), True),
    ("Q09", "(x-1)*(x-2)=0", ("1", "2"), True),
    ("Q10", "2*(x+1)*(x-3)=0", ("-1", "3"), True),
    ("Q11", "x^2=0", ("0",), True),
    ("Q12", "x^2+2*x+1=4", ("-3", "1"), True),
    ("Q15", "x^2+x+1=0", (), False),
    ("Q16", "x^2=9", ("-3", "3"), True),
    ("Q17", "x^2-6*x+9=0", ("3",), True),
    ("Q18", "3*x^2=0", ("0",), True),
    ("Q19", "x^2-5*x=0", ("0", "5"), True),
    ("Q20", "-x^2+5*x-6=0", ("2", "3"), True),
    ("Q21", "2*x^2+5*x+2=0", ("-2", "-1/2"), True),
    ("Q22", "3*x^2+2*x+1=0", (), False),
    ("Q23", "x^2+(2*pi)*x+pi^2=0", ("-pi",), True),
    ("Q24", "x^2-(1/4)=0", ("-1/2", "1/2"), True),
    ("Q25", "x^2-2*x+2=1", ("1",), True),
]


@pytest.mark.parametrize(
    "case_id,equation,expected,expect_factoring", QUADRATIC_CASES
)
def test_quadratic_matrix_runtime(
    case_id: str,
    equation: str,
    expected: tuple[str, ...],
    expect_factoring: bool,
) -> None:
    response = build_math_runtime().execute(equation, "equations", {"variable": "x"})
    assert response.status == ResolutionStatus.SUCCESS, case_id
    assert response.calculation is not None
    assert response.procedure is not None
    assert response.procedure.coverage == StepCoverage.COMPLETE, case_id

    steps = list(flatten(response.procedure.steps))
    assert len(steps) >= 12, case_id
    ids = [s.step_id for s in steps]
    assert len(set(ids)) == len(ids), f"{case_id}: step_ids duplicados"

    titles = [s.rule_name for s in response.procedure.steps[0].sub_steps]
    assert "Forma estándar" in titles
    assert "Discriminante" in titles
    assert "Completación de cuadrados (derivación)" in titles
    assert "Fórmula general" in titles
    assert "Comprobación en la ecuación original" in titles
    if expect_factoring:
        assert "Factorización (método alternativo)" in titles
    else:
        assert "Factorización (método alternativo)" not in titles

    assert all(s.before_latex and s.after_latex and s.explanation for s in steps)

    answer = response.calculation.primary_result.value.canonical_text
    if expected:
        for token in expected:
            assert (
                token in answer
                or token.replace("sqrt(2)", "2**(1/2)") in answer
            ), f"{case_id}: falta {token} en {answer}"
    else:
        assert "No existe solución real" in answer, case_id


def test_q08_q09_q10_preserve_original_structure_and_expand() -> None:
    for eq in ("-(x-2)^2+1=0", "(x-1)*(x-2)=0", "2*(x+1)*(x-3)=0"):
        response = build_math_runtime().execute(eq, "equations", {"variable": "x"})
        assert response.procedure is not None
        ids = {s.step_id for s in flatten(response.procedure.steps)}
        assert "quad_expand" in ids, f"Falta paso de expansión en {eq}"


def test_q04_double_root_not_duplicated() -> None:
    response = build_math_runtime().execute(
        "x^2+4*x+4=0", "equations", {"variable": "x"}
    )
    assert response.procedure is not None
    root_branches = [
        s
        for s in flatten(response.procedure.steps)
        if s.step_id.startswith("quad_root_")
    ]
    assert len(root_branches) == 1


# ---------------------------------------------------------------------------
# 2. Protección de lineales (Q13, Q14), identidades/contradicciones (Q28, Q29, Q32)
# ---------------------------------------------------------------------------


def test_linear_is_not_replaced_by_quadratic() -> None:
    response = build_math_runtime().execute(
        "3*x=2*x+5", "equations", {"variable": "x"}
    )
    assert response.procedure is not None
    rules = [s.rule_name for s in response.procedure.steps[0].sub_steps]
    assert rules[:3] == [
        "Forma estándar",
        "Coeficientes de la ecuación lineal",
        "Despeje de la incógnita",
    ]


@pytest.mark.parametrize(
    "case_id,equation,expected_token",
    [
        ("Q13", "0*x^2+2*x-4=0", "x = 2"),
        ("Q14", "x^2-x^2+x=4", "x = 4"),
        ("Q28", "x^2+1=x^2+2", "No existe solución real"),
        ("Q29", "x^2=x^2", "Todos los números reales"),
        ("Q32", "x^2+2*x+1=(x+1)^2", "Todos los números reales"),
    ],
)
def test_degenerate_quadratics_delegate_to_linear_without_discriminant(
    case_id: str, equation: str, expected_token: str
) -> None:
    response = build_math_runtime().execute(equation, "equations", {"variable": "x"})
    assert response.status == ResolutionStatus.SUCCESS, case_id
    assert response.calculation is not None
    assert expected_token in response.calculation.primary_result.value.canonical_text
    assert response.procedure is not None
    assert all(
        "Discriminante" not in s.rule_name
        for s in flatten(response.procedure.steps)
    ), case_id


# ---------------------------------------------------------------------------
# 3. Racionales reducibles con dominio protegido (Q26, Q27)
# ---------------------------------------------------------------------------


def test_q26_q27_restrictions_not_lost() -> None:
    # Q26: (x^2-1)/(x-1)=2 -> EmptySet (x=1 excluido), NO ruta cuadrática directa
    r26 = build_math_runtime().execute(
        "(x^2-1)/(x-1)=2", "equations", {"variable": "x"}
    )
    assert r26.calculation is not None
    r26_text = r26.calculation.primary_result.value.canonical_text
    assert "No existe solución real" in r26_text
    assert r26.procedure is not None
    steps26 = list(flatten(r26.procedure.steps))
    assert all("Discriminante" not in s.rule_name for s in steps26)
    assert any(
        "dominio" in s.explanation.lower() or "restricción" in s.explanation.lower()
        for s in steps26
    )

    # Q27: (x^2-4)/(x-2)=0 -> {-2}, x=2 excluido
    r27 = build_math_runtime().execute(
        "(x^2-4)/(x-2)=0", "equations", {"variable": "x"}
    )
    assert r27.calculation is not None
    ans27 = r27.calculation.primary_result.value.canonical_text
    assert "-2" in ans27
    assert "x = 2" not in ans27
    assert r27.procedure is not None
    steps27 = list(flatten(r27.procedure.steps))
    assert all("Discriminante" not in s.rule_name for s in steps27)
    assert any("dominio" in s.rule_name.lower() for s in steps27)


# ---------------------------------------------------------------------------
# 4. Cuadráticas paramétricas (Q30, Q31) -> cobertura PARTIAL honesta
# ---------------------------------------------------------------------------


def test_q30_q31_parametric_quadratics_declared_partial() -> None:
    # Q30: a*x^2+2*x+1=0 -> separar a=0 y a!=0
    r30 = build_math_runtime().execute(
        "a*x^2+2*x+1=0", "equations", {"variable": "x"}
    )
    assert r30.procedure is not None
    assert r30.procedure.coverage == StepCoverage.PARTIAL
    assert any("a=0" in w for w in r30.warnings)
    steps30 = list(flatten(r30.procedure.steps))
    assert any(s.step_id == "quad_param_a" for s in steps30)
    assert any(s.step_id == "quad_conditional" for s in steps30)

    # Q31: x^2+b*x+1=0 -> signo de Δ = b^2 - 4 indeterminado
    r31 = build_math_runtime().execute(
        "x^2+b*x+1=0", "equations", {"variable": "x"}
    )
    assert r31.procedure is not None
    assert r31.procedure.coverage == StepCoverage.PARTIAL
    assert any("Signo" in w for w in r31.warnings)


# ---------------------------------------------------------------------------
# 5. Serialización web_bridge para frontend React + Pyodide
# ---------------------------------------------------------------------------


def test_web_bridge_serializes_nested_quadratic_steps() -> None:
    payload = json.loads(
        solve_json(
            json.dumps(
                {
                    "expression": "2*x^2 - 3*x - 2 = 0",
                    "module_id": "equations",
                    "parameters": {"variable": "x"},
                }
            )
        )
    )
    assert payload["ok"] is True
    proc = payload["data"]["procedure"]
    assert proc["coverage"] == "complete"
    top_children = proc["steps"][0]["sub_steps"]
    titles = [item["rule_name"] for item in top_children]
    assert "Forma estándar" in titles
    assert "Discriminante" in titles
    assert "Factorización (método alternativo)" in titles
    assert "Completación de cuadrados (derivación)" in titles
    assert "Fórmula general" in titles
    assert "Comprobación en la ecuación original" in titles
    # Verificar anidamiento real (profundidad 3 en ramas +/-)
    formula_step = next(s for s in top_children if s["rule_name"] == "Fórmula general")
    root_steps = [
        s for s in formula_step["sub_steps"] if s["step_id"].startswith("quad_root_")
    ]
    assert len(root_steps) == 2
    assert len(root_steps[0]["sub_steps"]) == 3
