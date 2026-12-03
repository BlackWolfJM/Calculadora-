"""Módulo registrado `coordinates` (VEC-05)."""

from __future__ import annotations

from typing import Any

from src.domain.expressions.ast_nodes import ExpressionNode
from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.coordinates.operations import (
    op_cart_to_cylindrical,
    op_cart_to_polar,
    op_cart_to_spherical,
    op_cylindrical_to_cart,
    op_polar_to_cart,
    op_spherical_to_cart,
    op_surface_to_cylindrical,
    op_surface_to_spherical,
)
from src.domain.responses import SolutionResponse
from src.infrastructure.sympy_adapter import SympyAdapter


class CoordinatesModule(TypedModuleBase):
    """Conversiones exactas polares, cilíndricas y esféricas (VEC-05)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="coordinates",
            adapter=adapter,
            handlers={
                "cart_to_polar": op_cart_to_polar,
                "polar_to_cart": op_polar_to_cart,
                "cart_to_cylindrical": op_cart_to_cylindrical,
                "cylindrical_to_cart": op_cylindrical_to_cart,
                "cart_to_spherical": op_cart_to_spherical,
                "spherical_to_cart": op_spherical_to_cart,
                "surface_to_cylindrical": op_surface_to_cylindrical,
                "surface_to_spherical": op_surface_to_spherical,
            },
        )

    def needs_structured_parse(self, operation: str | None) -> bool:
        return operation not in {"surface_to_cylindrical", "surface_to_spherical"}

    def solve(
        self, expression: ExpressionNode, parameters: dict[str, Any]
    ) -> SolutionResponse:
        return super().solve(expression, parameters)
