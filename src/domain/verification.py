from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import sympy

from src.domain.modules.integrals.definite import (
    evaluate_definite_integral,
    parse_safe_real_bound,
)
from src.domain.responses import ResolutionStatus, SolutionResponse


class VerificationStatus(Enum):
    """Resultado estructurado de verificación matemática (M07)."""

    VERIFIED = "verified"
    DISPROVED = "disproved"
    INCONCLUSIVE = "inconclusive"
    CONDITIONAL = "conditional"


@dataclass(frozen=True)
class VerificationReport:
    status: VerificationStatus
    message: str
    method: str
    conditions: tuple[str, ...] = ()


class MathVerifier:
    """
    Realiza una verificación matemática independiente para asegurar
    que los resultados reportados o los pasos educativos son consistentes.
    """

    def __init__(self, adapter: Any = None) -> None:
        self.adapter = adapter

    def verify_ast(
        self,
        response: SolutionResponse,
        ast: Any,
        parameters: dict[str, Any],
        operation: str,
    ) -> SolutionResponse:
        if not response.calculation or operation not in {"derivatives", "integrals"}:
            return response
        if self.adapter is None:
            raise RuntimeError("Verification backend was not configured")
        return self.attach_verification(
            response, self.adapter.ast_to_sympy(ast), parameters, operation
        )

    def evaluate_derivative(
        self,
        original_expr: sympy.Expr,
        var: sympy.Symbol,
        calculated_result: str,
        order: int = 1,
    ) -> VerificationReport:
        try:
            expected = sympy.diff(original_expr, var, order)
            symbols = {s.name: s for s in original_expr.free_symbols}
            symbols[var.name] = var
            actual = sympy.sympify(calculated_result, locals=symbols)
            diff = sympy.simplify(expected - actual)
            if diff == 0:
                return VerificationReport(
                    status=VerificationStatus.VERIFIED,
                    message="Verificado matemáticamente con éxito.",
                    method="symbolic_diff",
                )
            if diff.is_number and diff != 0:
                return VerificationReport(
                    status=VerificationStatus.DISPROVED,
                    message=(
                        "No se pudo verificar la equivalencia matemática del resultado."
                    ),
                    method="symbolic_diff",
                )
            # Contraste numérico puntual para distinguir error real de inconcluso
            if not diff.free_symbols - {var}:
                for sample in (0.37, 1.13, -0.71):
                    try:
                        val = complex(diff.subs(var, sample).evalf(20))
                        if math.isfinite(val.real) and abs(val) > 1e-6:
                            return VerificationReport(
                                status=VerificationStatus.DISPROVED,
                                message=(
                                    "No se pudo verificar la equivalencia "
                                    "matemática del resultado."
                                ),
                                method="numeric_counterexample",
                            )
                    except Exception:
                        continue
            return VerificationReport(
                status=VerificationStatus.INCONCLUSIVE,
                message=(
                    "Verificación inconclusa: no se pudo confirmar "
                    "simbólicamente la equivalencia."
                ),
                method="symbolic_diff",
            )
        except Exception:
            return VerificationReport(
                status=VerificationStatus.INCONCLUSIVE,
                message=(
                    "Verificación inconclusa: ocurrió un problema al "
                    "contrastar el resultado."
                ),
                method="symbolic_diff",
            )

    def evaluate_integral(
        self,
        integrand: sympy.Expr,
        var: sympy.Symbol,
        calculated_antiderivative: str,
    ) -> VerificationReport:
        try:
            text = calculated_antiderivative
            if text.endswith(" + C"):
                text = text[:-4]
            symbols = {s.name: s for s in integrand.free_symbols}
            symbols[var.name] = var
            antiderivative = sympy.sympify(text, locals=symbols)
            cleaned = antiderivative.replace(
                lambda n: n.func == sympy.Abs, lambda n: n.args[0]
            )
            derived = sympy.diff(cleaned, var)
            diff = sympy.simplify(integrand - derived)
            if diff == 0:
                return VerificationReport(
                    status=VerificationStatus.VERIFIED,
                    message="Verificado matemáticamente con éxito.",
                    method="derivative_check",
                )
            if not diff.free_symbols - {var}:
                for sample in (0.37, 1.13, 2.29):
                    try:
                        val = complex(diff.subs(var, sample).evalf(20))
                        if math.isfinite(val.real) and abs(val) > 1e-6:
                            return VerificationReport(
                                status=VerificationStatus.DISPROVED,
                                message=(
                                    "No se pudo verificar la equivalencia "
                                    "matemática del resultado."
                                ),
                                method="numeric_counterexample",
                            )
                    except Exception:
                        continue
            return VerificationReport(
                status=VerificationStatus.INCONCLUSIVE,
                message=(
                    "Verificación inconclusa: no se pudo confirmar "
                    "simbólicamente la derivada de la antiderivada."
                ),
                method="derivative_check",
            )
        except Exception:
            return VerificationReport(
                status=VerificationStatus.INCONCLUSIVE,
                message=(
                    "Verificación inconclusa: ocurrió un problema al "
                    "verificar la integral."
                ),
                method="derivative_check",
            )

    def evaluate_definite_integral(
        self,
        integrand: sympy.Expr,
        var: sympy.Symbol,
        lower: sympy.Expr,
        upper: sympy.Expr,
        calculated_result: str,
    ) -> VerificationReport:
        """Verifica una integral definida contrastando su valor (nunca derivando)."""
        if "+ C" in calculated_result or "+C" in calculated_result:
            return VerificationReport(
                status=VerificationStatus.DISPROVED,
                message=(
                    "Una integral definida no debe incluir constante "
                    "de integración + C."
                ),
                method="definite_contract",
            )
        try:
            actual = sympy.sympify(calculated_result)
        except Exception:
            return VerificationReport(
                status=VerificationStatus.DISPROVED,
                message="No se pudo interpretar el valor de la integral definida.",
                method="definite_contract",
            )

        if var in actual.free_symbols:
            return VerificationReport(
                status=VerificationStatus.DISPROVED,
                message=(
                    "El resultado de una integral definida no puede depender de la "
                    "variable de integración."
                ),
                method="definite_contract",
            )

        expected = evaluate_definite_integral(integrand, var, lower, upper)
        if expected.status == "divergent":
            return VerificationReport(
                status=VerificationStatus.DISPROVED,
                message="La integral definida diverge en el intervalo indicado.",
                method="definite_singularity_check",
            )
        if expected.status == "unevaluated" or expected.value is None:
            return VerificationReport(
                status=VerificationStatus.INCONCLUSIVE,
                message=(
                    "Verificación inconclusa: no se dispone de valor simbólico "
                    "cerrado para contrastar la integral definida."
                ),
                method="definite_reference",
            )

        diff = sympy.simplify(expected.value - actual)
        if diff == 0:
            return VerificationReport(
                status=VerificationStatus.VERIFIED,
                message="Verificado matemáticamente con éxito.",
                method="definite_exact_check",
            )
        try:
            num_diff = complex(diff.evalf(25))
            if math.isfinite(num_diff.real) and abs(num_diff) < 1e-10:
                return VerificationReport(
                    status=VerificationStatus.VERIFIED,
                    message="Verificado matemáticamente con éxito.",
                    method="definite_numeric_check",
                )
            if math.isfinite(num_diff.real) and abs(num_diff) >= 1e-6:
                return VerificationReport(
                    status=VerificationStatus.DISPROVED,
                    message=(
                        "El valor calculado no coincide con la integral definida "
                        "en el intervalo indicado."
                    ),
                    method="definite_numeric_check",
                )
        except Exception:
            pass

        return VerificationReport(
            status=VerificationStatus.INCONCLUSIVE,
            message=(
                "Verificación inconclusa: no se pudo confirmar simbólicamente "
                "la igualdad de la integral definida."
            ),
            method="definite_exact_check",
        )

    def verify_derivative(
        self,
        original_expr: sympy.Expr,
        var: sympy.Symbol,
        calculated_result: str,
        order: int = 1,
    ) -> bool:
        report = self.evaluate_derivative(original_expr, var, calculated_result, order)
        return report.status == VerificationStatus.VERIFIED

    def verify_integral(
        self,
        integrand: sympy.Expr,
        var: sympy.Symbol,
        calculated_antiderivative: str,
    ) -> bool:
        report = self.evaluate_integral(integrand, var, calculated_antiderivative)
        return report.status == VerificationStatus.VERIFIED

    def verify_definite_integral(
        self,
        integrand: sympy.Expr,
        var: sympy.Symbol,
        lower: sympy.Expr,
        upper: sympy.Expr,
        calculated_result: str,
    ) -> bool:
        report = self.evaluate_definite_integral(
            integrand, var, lower, upper, calculated_result
        )
        return report.status == VerificationStatus.VERIFIED

    def attach_verification(
        self,
        response: SolutionResponse,
        original_expr: sympy.Expr,
        parameters: dict[str, Any],
        operation: str,
    ) -> SolutionResponse:
        if not response.calculation or not response.calculation.primary_result:
            return response
        if response.status == ResolutionStatus.UNEVALUATED:
            return response

        calculated_str = response.calculation.primary_result.value.canonical_text
        var_name = str(parameters.get("variable", "x"))
        var = sympy.Symbol(var_name, real=True)

        report: VerificationReport
        if operation == "derivatives":
            order = int(parameters.get("order", 1))
            report = self.evaluate_derivative(original_expr, var, calculated_str, order)
        elif operation == "integrals":
            has_bounds = (
                "lower_limit" in parameters
                and "upper_limit" in parameters
                and parameters["lower_limit"] is not None
                and parameters["upper_limit"] is not None
            )
            if has_bounds:
                try:
                    low = parse_safe_real_bound(parameters["lower_limit"])
                    high = parse_safe_real_bound(parameters["upper_limit"])
                    report = self.evaluate_definite_integral(
                        original_expr, var, low, high, calculated_str
                    )
                except ValueError:
                    report = VerificationReport(
                        status=VerificationStatus.DISPROVED,
                        message="Límites de integración inválidos para verificación.",
                        method="definite_bound_validation",
                    )
            else:
                report = self.evaluate_integral(original_expr, var, calculated_str)
        else:
            return response

        warnings = list(response.warnings)
        is_ok = report.status in {
            VerificationStatus.VERIFIED,
            VerificationStatus.CONDITIONAL,
        }
        if not is_ok:
            warnings.append(report.message)

        return replace(
            response,
            verification=report.message,
            warnings=warnings,
            status=(
                ResolutionStatus.SUCCESS_WITH_WARNINGS
                if not is_ok and response.status == ResolutionStatus.SUCCESS
                else response.status
            ),
        )
