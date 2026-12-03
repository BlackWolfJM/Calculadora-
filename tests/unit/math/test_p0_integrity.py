import sympy as sp

from src.application.build_math_runtime import build_math_runtime
from src.domain.responses import (
    CalculationBlock,
    MathPayload,
    ResolutionStatus,
    ResultItem,
    SolutionResponse,
)
from src.domain.verification import MathVerifier, VerificationStatus


def test_r01_definite_integral_power_returns_exact_value_without_c() -> None:
    use_case = build_math_runtime()
    res = use_case.execute(
        "x^2",
        "integrals",
        {"variable": "x", "lower_limit": "0", "upper_limit": "1"},
    )
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation is not None
    assert res.calculation.primary_result is not None
    canonical = res.calculation.primary_result.value.canonical_text
    assert "+ C" not in canonical
    assert sp.simplify(sp.sympify(canonical) - sp.Rational(1, 3)) == 0
    assert res.verification == "Verificado matemáticamente con éxito."
    assert res.procedure is not None
    assert all(
        "Constante de integración" not in step.rule_name
        and "+ C" not in step.after_latex
        for step in res.procedure.steps
    )


def test_m01_definite_integral_inverted_equal_and_trig_bounds() -> None:
    use_case = build_math_runtime()

    inv = use_case.execute(
        "x^2",
        "integrals",
        {"variable": "x", "lower_limit": "1", "upper_limit": "0"},
    )
    assert inv.status == ResolutionStatus.SUCCESS
    assert inv.calculation and inv.calculation.primary_result
    assert (
        sp.simplify(
            sp.sympify(inv.calculation.primary_result.value.canonical_text)
            + sp.Rational(1, 3)
        )
        == 0
    )

    eq = use_case.execute(
        "x^2",
        "integrals",
        {"variable": "x", "lower_limit": "2", "upper_limit": "2"},
    )
    assert eq.status == ResolutionStatus.SUCCESS
    assert eq.calculation and eq.calculation.primary_result
    assert eq.calculation.primary_result.value.canonical_text == "0"

    trig = use_case.execute(
        "sin(x)",
        "integrals",
        {"variable": "x", "lower_limit": "0", "upper_limit": "pi"},
    )
    assert trig.status == ResolutionStatus.SUCCESS
    assert trig.calculation and trig.calculation.primary_result
    assert (
        sp.simplify(
            sp.sympify(trig.calculation.primary_result.value.canonical_text) - 2
        )
        == 0
    )


def test_r02_definite_integral_with_interior_pole_diverges_not_zero() -> None:
    use_case = build_math_runtime()
    res = use_case.execute(
        "1/(x - 1)",
        "integrals",
        {"variable": "x", "lower_limit": "0", "upper_limit": "2"},
    )
    assert res.status in {ResolutionStatus.INVALID_INPUT, ResolutionStatus.UNEVALUATED}
    assert res.calculation is None or (
        res.calculation.primary_result is not None
        and res.calculation.primary_result.value.canonical_text != "0"
    )
    msg = (res.error or "") + " " + " ".join(res.warnings)
    assert any(
        word in msg.lower()
        for word in ("diverge", "singularidad", "discontinuidad", "polo")
    )


def test_r03_definite_integral_1_over_x_across_zero_diverges() -> None:
    use_case = build_math_runtime()
    res = use_case.execute(
        "1/x",
        "integrals",
        {"variable": "x", "lower_limit": "-1", "upper_limit": "1"},
    )
    assert res.status in {ResolutionStatus.INVALID_INPUT, ResolutionStatus.UNEVALUATED}
    assert res.calculation is None or (
        res.calculation.primary_result is not None
        and res.calculation.primary_result.value.canonical_text != "0"
    )


def test_m02_convergent_improper_endpoint_integral_succeeds_with_warning() -> None:
    use_case = build_math_runtime()
    res = use_case.execute(
        "1/sqrt(x)",
        "integrals",
        {"variable": "x", "lower_limit": "0", "upper_limit": "1"},
    )
    assert res.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert res.calculation and res.calculation.primary_result
    assert (
        sp.simplify(
            sp.sympify(res.calculation.primary_result.value.canonical_text) - 2
        )
        == 0
    )
    assert any("impropia" in w.lower() for w in res.warnings)


def test_r04_definite_integral_by_substitution_verified_without_c() -> None:
    use_case = build_math_runtime()
    res = use_case.execute(
        "2*x*cos(x^2)",
        "integrals",
        {"variable": "x", "lower_limit": "0", "upper_limit": "1"},
    )
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation and res.calculation.primary_result
    canonical = res.calculation.primary_result.value.canonical_text
    assert "+ C" not in canonical
    assert sp.simplify(sp.sympify(canonical) - sp.sin(1)) == 0
    assert res.verification == "Verificado matemáticamente con éxito."


def test_m05_malicious_or_non_scalar_integral_bounds_rejected_safely() -> None:
    use_case = build_math_runtime()
    for bad_bound in (
        "__import__('os').system('echo pwn')",
        "x + 1",
        "2^999999",
        "sqrt(-1)",
    ):
        res = use_case.execute(
            "x^2",
            "integrals",
            {"variable": "x", "lower_limit": "0", "upper_limit": bad_bound},
        )
        assert res.status == ResolutionStatus.INVALID_INPUT
        assert res.error


def test_m03_and_m07_verifier_distinguishes_statuses() -> None:
    verifier = MathVerifier()
    x = sp.Symbol("x", real=True)

    ok_report = verifier.evaluate_definite_integral(
        x**2, x, sp.Integer(0), sp.Integer(1), "1/3"
    )
    assert ok_report.status == VerificationStatus.VERIFIED

    c_report = verifier.evaluate_definite_integral(
        x**2, x, sp.Integer(0), sp.Integer(1), "x**3/3 + C"
    )
    assert c_report.status == VerificationStatus.DISPROVED

    wrong_report = verifier.evaluate_definite_integral(
        x**2, x, sp.Integer(0), sp.Integer(1), "99"
    )
    assert wrong_report.status == VerificationStatus.DISPROVED

    # Verificador attach_verification rechaza "+ C" en una respuesta definida
    bogus_resp = SolutionResponse(
        response_id="def-1",
        status=ResolutionStatus.SUCCESS,
        calculation=CalculationBlock(
            status="success",
            primary_result=ResultItem(
                value=MathPayload(canonical_text="x**3/3 + C", latex="x^3/3 + C"),
                label="Exact Result",
            ),
        ),
    )
    checked = verifier.attach_verification(
        bogus_resp,
        x**2,
        {"variable": "x", "lower_limit": "0", "upper_limit": "1"},
        "integrals",
    )
    assert checked.status == ResolutionStatus.SUCCESS_WITH_WARNINGS
    assert checked.verification != "Verificado matemáticamente con éxito."


def test_r06_equation_excludes_removable_denominator_singularity() -> None:
    use_case = build_math_runtime()
    res = use_case.execute("(x^2 - 1)/(x - 1) = 2", "equations", {"variable": "x"})
    assert res.status == ResolutionStatus.SUCCESS
    assert res.calculation and res.calculation.primary_result
    assert (
        "No existe solución real"
        in res.calculation.primary_result.value.canonical_text
    )


def test_r07_derivative_of_sqrt_x_squared_preserves_abs_and_warns_domain() -> None:
    use_case = build_math_runtime()
    res = use_case.execute("sqrt(x^2)", "derivatives", {"variable": "x", "order": 1})
    assert res.status in {
        ResolutionStatus.SUCCESS,
        ResolutionStatus.SUCCESS_WITH_WARNINGS,
    }
    assert res.calculation and res.calculation.primary_result
    canonical = res.calculation.primary_result.value.canonical_text
    assert canonical != "1"
    assert "sign" in canonical or "Abs" in canonical
