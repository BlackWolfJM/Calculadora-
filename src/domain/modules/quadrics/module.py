"""Módulo registrado `quadrics` (VEC-06)."""

from __future__ import annotations

from typing import Any

import sympy as sp

from src.domain.expressions.ast_nodes import Equals, ExpressionNode, ListLiteral
from src.domain.math_types.typed_input import (
    TypedModuleBase,
    VectorWorkedResult,
)
from src.domain.modules.quadrics.operations import (
    op_classify_conic,
    op_classify_quadric,
    op_quadric_traces,
)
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
    "classify_conic": (
        "Clasificar cónica 2D",
        "Introduce una ecuación polinómica de grado 2 en x, y "
        "(ej. x^2/4 + y^2/9 = 1 o x*y = 1).",
        "x^2/4 + y^2/9 = 1",
    ),
    "classify_quadric": (
        "Clasificar cuádrica 3D",
        "Introduce una ecuación polinómica de grado 2 en x, y, z "
        "(ej. x^2/4 + y^2/9 + z^2 = 1).",
        "x^2/4 + y^2/9 + z^2 = 1",
    ),
    "quadric_traces": (
        "Trazas de cuádrica",
        "Introduce una ecuación de grado 2 en x, y, z para obtener "
        "trazas en x=0, y=0, z=0 y z=k.",
        "z = x^2 - y^2",
    ),
}


class QuadricsModule(TypedModuleBase):
    """Clasificación de cónicas 2D, superficies cuádricas 3D y trazas (VEC-06)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="quadrics",
            adapter=adapter,
            handlers={
                "classify_conic": op_classify_conic,
                "classify_quadric": op_classify_quadric,
                "quadric_traces": op_quadric_traces,
            },
        )

    def needs_structured_parse(self, operation: str | None) -> bool:
        return False

    def _ast_preserving_eq(self, node: ExpressionNode) -> Any:
        if isinstance(node, ListLiteral):
            return tuple(self._ast_preserving_eq(item) for item in node.items)
        if isinstance(node, Equals):
            lhs = self.adapter.ast_to_sympy(node.left)
            rhs = self.adapter.ast_to_sympy(node.right)
            return sp.Eq(lhs, rhs, evaluate=False)
        return self.adapter.ast_to_sympy(node)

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
            nested = self._ast_preserving_eq(expression)
            worked: VectorWorkedResult = handler(nested, parameters)
        except ValueError as exc:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.INVALID_INPUT,
                error=str(exc),
            )
        except NotImplementedError:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.UNSUPPORTED,
                error="Esta variante todavía no está soportada por el motor.",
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
