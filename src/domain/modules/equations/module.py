import uuid
from typing import Any

import sympy

from src.domain.domain_checks import nodes, real_domain
from src.domain.expressions.ast_nodes import Divide, ExpressionNode, Power
from src.domain.math_engine import MathEngine as SympyAdapter
from src.domain.modules.protocol import MathModule
from src.domain.responses import (
    CalculationBlock,
    MathPayload,
    ResolutionStatus,
    ResultItem,
    SolutionResponse,
)
from src.domain.steps import StepCoverage

from .linear_ast import original_sides
from .linear_steps import build_linear_trace
from .quadratic_steps import QuadraticWorkedTrace, build_quadratic_worked_steps
from .steps import EquationStepGenerator


def _has_variable_denominator(
    expression: ExpressionNode,
    variable: sympy.Symbol,
    adapter: SympyAdapter,
) -> bool:
    """Detecta denominadores o potencias negativas que dependen de la incógnita."""
    for node in nodes(expression):
        if isinstance(node, Divide):
            denominator = adapter.ast_to_sympy(node.right)
            if variable in denominator.free_symbols:
                return True
        if isinstance(node, Power):
            exponent = adapter.ast_to_sympy(node.exponent)
            base = adapter.ast_to_sympy(node.base)
            if exponent.is_negative is True and variable in base.free_symbols:
                return True
    return False


class EquationsModule(MathModule):
    """Módulo para resolver ecuaciones algebraicas."""

    def __init__(self, adapter: SympyAdapter):
        self.adapter = adapter
        self.step_generator = EquationStepGenerator(adapter)

    def get_id(self) -> str:
        return "equations"

    def solve(
        self, expression: ExpressionNode, parameters: dict[str, Any]
    ) -> SolutionResponse:
        try:
            var_name = parameters.get("variable", "x")

            # 1. Transformar a SymPy
            expr = self.adapter.ast_to_sympy(expression)
            var = sympy.Symbol(var_name, real=True)

            # 2. Computar el resultado puramente matemático y dominio original
            original_domain = real_domain(expression, var, self.adapter)
            solution_set = self.adapter.solve_equation(expr, var)
            solution_set = solution_set.intersect(original_domain)

            # 3. Generar pasos educativos preservando la entrada original
            has_var_denom = _has_variable_denominator(expression, var, self.adapter)
            sides: tuple[sympy.Expr, sympy.Expr] | None = None
            linear_trace = None
            quadratic_trace: QuadraticWorkedTrace | None = None
            try:
                original_left, original_right = original_sides(
                    expression, self.adapter
                )
                sides = (original_left, original_right)
                linear_trace = build_linear_trace(
                    original_left,
                    original_right,
                    var,
                    original_domain,
                    solution_set,
                )
                if linear_trace is None and not has_var_denom:
                    quadratic_trace = build_quadratic_worked_steps(
                        original_left,
                        original_right,
                        var,
                        original_domain,
                        solution_set,
                    )
            except (TypeError, ValueError):
                sides = None
                linear_trace = None
                quadratic_trace = None

            step_outcome = self.step_generator.generate_steps(
                expr,
                var,
                solution_set,
                linear_trace=linear_trace,
                quadratic_trace=quadratic_trace,
                original_sides=sides,
                original_domain=original_domain,
                has_variable_denominator=has_var_denom,
            )

            # 4. Formatear la respuesta
            if solution_set == sympy.S.Reals:
                result_text = "Todos los números reales son solución"
                result_latex = (
                    "\\text{Todos los números reales son solución (} "
                    "\\mathbb{R} \\text{)}"
                )
            elif solution_set == sympy.EmptySet:
                result_text = "No existe solución real"
                result_latex = "\\text{No existe solución real (} \\emptyset \\text{)}"
            elif isinstance(solution_set, sympy.FiniteSet):
                result_text = ", ".join(
                    [f"{var_name} = {str(sol)}" for sol in solution_set]
                )
                result_latex = ", \\quad ".join(
                    [f"{var_name} = {sympy.latex(sol)}" for sol in solution_set]
                )
            else:
                result_text = str(solution_set)
                result_latex = sympy.latex(solution_set)

            if linear_trace is not None and linear_trace.conditional_latex is not None:
                result_text = linear_trace.conditional_text or "Solución condicional"
                result_latex = linear_trace.conditional_latex

            payload = MathPayload(canonical_text=result_text, latex=result_latex)
            item = ResultItem(value=payload, label="Soluciones Exactas")

            calc = CalculationBlock(status="success", primary_result=item)

            warnings = (
                list(quadratic_trace.warnings)
                if quadratic_trace is not None
                else []
            )

            if linear_trace is not None and linear_trace.conditional_latex is not None:
                status = ResolutionStatus.PARTIAL
            elif solution_set.has(sympy.ConditionSet):
                status = ResolutionStatus.UNEVALUATED
            elif (
                quadratic_trace is not None
                and quadratic_trace.coverage == StepCoverage.PARTIAL
            ):
                status = ResolutionStatus.PARTIAL
            else:
                status = ResolutionStatus.SUCCESS

            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=status,
                calculation=calc,
                procedure=step_outcome,
                warnings=warnings,
            )

        except Exception as e:
            return SolutionResponse(
                response_id=str(uuid.uuid4()),
                status=ResolutionStatus.FAILED,
                error=str(e),
                calculation=None,
            )
