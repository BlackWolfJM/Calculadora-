"""Módulo registrado `vectors` (VEC-01 y VEC-02)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.vectors.operations import (
    op_add,
    op_angle,
    op_cross,
    op_direction_cosines,
    op_dot,
    op_norm,
    op_projection,
    op_scale,
    op_subtract,
    op_triple_scalar,
    op_unit,
)
from src.infrastructure.sympy_adapter import SympyAdapter


class VectorsModule(TypedModuleBase):
    """Álgebra vectorial en R²/R³, proyecciones y ángulos (VEC-01, VEC-02)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="vectors",
            adapter=adapter,
            handlers={
                "add": op_add,
                "subtract": op_subtract,
                "scale": op_scale,
                "norm": op_norm,
                "unit": op_unit,
                "dot": op_dot,
                "cross": op_cross,
                "triple_scalar": op_triple_scalar,
                "angle": op_angle,
                "projection": op_projection,
                "direction_cosines": op_direction_cosines,
            },
        )
