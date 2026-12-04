"""Módulo registrado `vector_fields` (PR10–PR11: CAM-01 a CAM-07)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.vector_fields.operations import (
    op_conservative_potential,
    op_field_analysis,
    op_field_plot,
    op_ftli,
    op_greens_theorem,
    op_scalar_line_integral,
    op_vector_line_integral,
)
from src.infrastructure.sympy_adapter import SympyAdapter

CATALOG_OPS: dict[str, tuple[str, str, str]] = {
    "field_analysis": (
        "Análisis de campo (div y rot)",
        "Introduce [P, Q], [P, Q, R] o [[P, Q, R], [x0, y0, z0]].",
        "[x^2, y^2, z^2]",
    ),
    "conservative_potential": (
        "Campo conservativo y potencial φ",
        "Introduce [P, Q] o [P, Q, R] para verificar conservatividad y hallar φ.",
        "[2*x, 2*y]",
    ),
    "scalar_line_integral": (
        "Integral de línea escalar ∫ f ds",
        "Introduce [f, r(t), [t, a, b]] en 2D o 3D.",
        "[1, [cos(t), sin(t)], [t, 0, 2*pi]]",
    ),
    "vector_line_integral": (
        "Integral de línea vectorial ∫ F·dr",
        "Introduce [F, r(t), [t, a, b]] o tramos [F, [[r1, [t, a1, b1]], ...]].",
        "[[-y, x], [cos(t), sin(t)], [t, 0, 2*pi]]",
    ),
    "ftli": (
        "Teorema fundamental de integrales de línea",
        "Introduce [F, A, B] o [F, r(t), [t, a, b]] para un campo conservativo.",
        "[[2*x, 2*y], [0, 0], [1, 2]]",
    ),
    "greens_theorem": (
        "Teorema de Green (circulación y flujo)",
        "Introduce [[P, Q], [x0, y0, R]], [[P, Q], [[x0, x1], [y0, y1]]] o Tipo I.",
        "[[-y/2, x/2], [0, 0, 1]]",
    ),
    "field_plot": (
        "Gráfico de campo vectorial 2D/3D",
        "Introduce [P, Q], [[P, Q], [a, b]] o [P, Q, R].",
        "[[-y, x], [-3, 3]]",
    ),
}


class VectorFieldsModule(TypedModuleBase):
    """Campos vectoriales, integrales de línea, TFIL y Teorema de Green."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="vector_fields",
            adapter=adapter,
            handlers={
                "field_analysis": op_field_analysis,
                "conservative_potential": op_conservative_potential,
                "scalar_line_integral": op_scalar_line_integral,
                "vector_line_integral": op_vector_line_integral,
                "ftli": op_ftli,
                "greens_theorem": op_greens_theorem,
                "field_plot": op_field_plot,
            },
        )
