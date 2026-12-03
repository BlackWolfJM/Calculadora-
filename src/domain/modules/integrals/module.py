import uuid
from typing import Any

import sympy

from src.domain.errors import StructuredMathError
from src.domain.expressions.ast_nodes import ExpressionNode
from src.domain.math_engine import MathEngine as SympyAdapter
from src.domain.modules.protocol import MathModule
from src.domain.responses import (
    CalculationBlock,
    MathPayload,
    ResolutionStatus,
    ResultItem,
    SolutionResponse,
)

from .definite import evaluate_definite_integral, parse_safe_real_bound
from .steps import IntegralStepGenerator
from .substitution import analyze_substitution, format_math_latex


class IntegralsModule(MathModule):
    """Caso de uso principal para integrales indefinidas y definidas."""

    def __init__(self, adapter: SympyAdapter):
        self.adapter = adapter
        self.step_generator = IntegralStepGenerator(adapter)

    def get_id(self) -> str:
        return "integrals"

    def solve(
        self, expression: ExpressionNode, parameters: dict[str, Any]
    ) -> SolutionResponse:
        try:
            var_name = str(parameters.get("variable", "x"))

            # 1. Transformar a SymPy (siempre desde AST ya validado)
            expr = self.adapter.ast_to_sympy(expression)
            var = sympy.Symbol(var_name, real=True)

            # 2. Validar límites de integración por el mismo parser seguro (M05)
            has_lower = (
                "lower_limit" in parameters
                and parameters["lower_limit"] is not None
                and str(parameters["lower_limit"]).strip() != ""
            )
            has_upper = (
                "upper_limit" in parameters
                and parameters["upper_limit"] is not None
                and str(parameters["upper_limit"]).strip() != ""
            )
            if has_lower != has_upper:
                return SolutionResponse(
                    response_id=str(uuid.uuid4()),
                    status=ResolutionStatus.INVALID_INPUT,
                    error=(
                        "Indica tanto el límite inferior como el superior para "
                        "evaluar una integral definida."
                    ),
                )

            bounds: tuple[sympy.Expr, sympy.Expr] | None = None
            if has_lower and has_upper:
                bounds = (
                    parse_safe_real_bound(parameters["lower_limit"]),
                    parse_safe_real_bound(parameters["upper_limit"]),
                )

            # 3. Ruta explícita de integral DEFINIDA (M01, M02, M04)
            if bounds is not None:
                return self._solve_definite(expr, var, bounds)

            # 4. Ruta explícita de integral INDEFINIDA
            sub_analysis = analyze_substitution(expr, var, None)
            if sub_analysis is not None and sub_analysis.status == "verified":
                result_expr = sub_analysis.antideriv_in_x
            else:
                result_expr = self.adapter.integrate(expr, var)

            steps_outcome = self.step_generator.generate_steps(expr, var, None)

            if result_expr.has(sympy.Integral):
                payload = MathPayload(
                    canonical_text=str(result_expr),
                    latex=sympy.latex(result_expr),
                )
                return SolutionResponse(
                    response_id=str(uuid.uuid4()),
                    status=ResolutionStatus.UNEVALUATED,
                    calculation=CalculationBlock(
                        status="unevaluated",
                        primary_result=ResultItem(
                            value=payload,
                            label="Integral no evaluada",
                        ),
                    ),
                    procedure=steps_outcome,
                    warnings=[
                        (
                            "No se encontró una antiderivada cerrada dentro del "
                            "alcance disponible."
                        )
                    ],
                )

            result_text = str(result_expr) + " + C"
            result_latex = format_math_latex(result_expr) + " + C"

            payload = MathPayload(canonical_text=result_text, latex=result_latex)
            item = ResultItem(value=payload, label="Exact Result")
            calc_block = CalculationBlock(status="success", primary_result=item)

            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=ResolutionStatus.SUCCESS,
                calculation=calc_block,
                procedure=steps_outcome,
            )

        except (ValueError, StructuredMathError) as exc:
            msg = exc.message if isinstance(exc, StructuredMathError) else str(exc)
            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=ResolutionStatus.INVALID_INPUT,
                error=msg,
                structured_error=(
                    exc if isinstance(exc, StructuredMathError) else None
                ),
                calculation=None,
            )
        except Exception as exc:
            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=ResolutionStatus.FAILED,
                error=str(exc),
                calculation=None,
            )

    def _solve_definite(
        self,
        expr: sympy.Expr,
        var: sympy.Symbol,
        bounds: tuple[sympy.Expr, sympy.Expr],
    ) -> SolutionResponse:
        lower, upper = bounds
        evaluation = evaluate_definite_integral(expr, var, lower, upper)

        if evaluation.status == "divergent":
            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=ResolutionStatus.INVALID_INPUT,
                error=evaluation.reason
                or "La integral definida diverge en el intervalo indicado.",
                warnings=list(evaluation.warnings),
                calculation=None,
            )

        if evaluation.status == "unevaluated" or evaluation.value is None:
            uneval_expr = sympy.Integral(expr, (var, lower, upper))
            payload = MathPayload(
                canonical_text=str(uneval_expr),
                latex=sympy.latex(uneval_expr),
            )
            steps_outcome = self.step_generator.generate_steps(
                expr, var, bounds, definite_value=None
            )
            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=ResolutionStatus.UNEVALUATED,
                calculation=CalculationBlock(
                    status="unevaluated",
                    primary_result=ResultItem(
                        value=payload,
                        label="Integral definida no evaluada",
                    ),
                ),
                procedure=steps_outcome,
                warnings=list(evaluation.warnings)
                or [
                    "No se encontró una forma cerrada exacta para esta integral "
                    "definida."
                ],
            )

        result_expr = evaluation.value
        steps_outcome = self.step_generator.generate_steps(
            expr, var, bounds, definite_value=result_expr
        )
        payload = MathPayload(
            canonical_text=str(result_expr),
            latex=format_math_latex(result_expr),
        )
        status = (
            ResolutionStatus.SUCCESS_WITH_WARNINGS
            if evaluation.warnings
            else ResolutionStatus.SUCCESS
        )
        return SolutionResponse(
            response_id=str(uuid.uuid4()),
            status=status,
            calculation=CalculationBlock(
                status=status.value,
                primary_result=ResultItem(
                    value=payload,
                    label="Integral Definida Exacta",
                ),
            ),
            procedure=steps_outcome,
            warnings=list(evaluation.warnings),
        )
