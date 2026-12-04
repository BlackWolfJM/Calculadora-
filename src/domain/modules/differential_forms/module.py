"""Módulo registrado `differential_forms` (ADV-01 a ADV-03)."""

from __future__ import annotations

from typing import Any

from src.domain.expressions.ast_nodes import ExpressionNode
from src.domain.math_types.typed_input import (
    TypedModuleBase,
    VectorWorkedResult,
    ast_to_nested,
)
from src.domain.modules.differential_forms.forms import (
    op_exterior_derivative,
    op_generalized_stokes,
    op_pullback_form,
    op_wedge_product,
)
from src.domain.modules.differential_forms.maxwell import op_maxwell_inspector
from src.domain.responses import (
    CalculationBlock,
    MathPayload,
    ResolutionStatus,
    ResultItem,
    SolutionResponse,
)
from src.domain.steps import StepOutcome, StepStatus
from src.infrastructure.sympy_adapter import SympyAdapter

CATALOG_OPS: dict[str, tuple[str, str, str]] = {
    "wedge_product": (
        "Producto exterior (α ∧ β)",
        "Introduce [[P1, Q1], [P2, Q2]] para 1-formas o [α, β, [dim, deg_a, deg_b]].",
        "[[x, y], [-y, x]]",
    ),
    "exterior_derivative": (
        "Derivada exterior (dω y d²ω = 0)",
        "Introduce [componentes, grado] o [componentes, dim, grado] en R² o R³.",
        "[[-y, x], 1]",
    ),
    "pullback_form": (
        "Pullback de forma diferencial (F*ω)",
        "Introduce [ω, grado, F(u), variables_origen] en R² o R³.",
        "[[-y, x], 1, [cos(t), sin(t)], [t]]",
    ),
    "generalized_stokes": (
        "Teorema de Stokes generalizado",
        "Introduce [f, [x, a, b]], [[P, Q], [x0, y0, R]] o rectángulo, "
        "o [[A, B, C], [R]] o caja 3D.",
        "[[-y, x], [0, 0, 2]]",
    ),
    "maxwell_inspector": (
        "Inspector de identidades de Maxwell",
        "Introduce [E, B] en vacío o [E, B, rho, J] con campos 3D en (x, y, z, t, c).",
        "[[0, cos(x - c*t), 0], [0, 0, cos(x - c*t)/c]]",
    ),
}


class DifferentialFormsModule(TypedModuleBase):
    """Formas diferenciales, Stokes generalizado e inspector de Maxwell."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="differential_forms",
            adapter=adapter,
            handlers={
                "wedge_product": op_wedge_product,
                "exterior_derivative": op_exterior_derivative,
                "pullback_form": op_pullback_form,
                "generalized_stokes": op_generalized_stokes,
                "maxwell_inspector": op_maxwell_inspector,
            },
        )

    def solve(
        self, expression: ExpressionNode, parameters: dict[str, Any]
    ) -> SolutionResponse:
        operation = parameters.get("operation")
        if not isinstance(operation, str) or operation not in self.handlers:
            operation = next(iter(self.handlers))
        handler = self.handlers.get(operation)
        if handler is None:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.UNSUPPORTED,
                error="Operación no disponible en este módulo.",
            )
        try:
            nested = ast_to_nested(expression, self.adapter)
            worked: VectorWorkedResult = handler(nested, parameters)
        except ValueError as exc:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.INVALID_INPUT,
                error=str(exc),
            )
        except NotImplementedError as exc:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.UNSUPPORTED,
                error=str(exc)
                or "Esta variante todavía no está soportada por el motor.",
            )

        status = worked.status or (
            ResolutionStatus.SUCCESS_WITH_WARNINGS
            if worked.warnings
            else ResolutionStatus.SUCCESS
        )
        return SolutionResponse(
            response_id="",
            status=status,
            calculation=CalculationBlock(
                status=status.value,
                primary_result=ResultItem(
                    value=MathPayload(
                        canonical_text=worked.canonical_text,
                        latex=worked.latex,
                    ),
                    label=worked.label,
                ),
                related_results=list(worked.related),
            ),
            procedure=StepOutcome(
                status=StepStatus.SUCCESS,
                coverage=worked.coverage,
                steps=list(worked.steps),
            ),
            verification=worked.verification,
            warnings=list(worked.warnings),
            graph_data=list(worked.graph_data),
        )
