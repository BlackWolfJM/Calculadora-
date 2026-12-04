"""Módulo registrado `vector_functions` (CUR-01..CUR-07)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.vector_functions.operations import (
    op_arc_length,
    op_curvature_torsion,
    op_curve_diff,
    op_curve_domain,
    op_curve_integrate,
    op_curve_limit,
    op_frenet_frame,
    op_kinematics,
    op_surface_intersection,
)
from src.infrastructure.sympy_adapter import SympyAdapter

CATALOG_OPS: dict[str, tuple[str, str, str]] = {
    "curve_domain": (
        "Dominio de r(t)",
        "Introduce [r(t), t] para obtener la intersección de dominios reales.",
        "[[sqrt(6-t), ln(t+2), 1/(t-1)], t]",
    ),
    "curve_limit": (
        "Límite y continuidad de r(t)",
        "Introduce [r(t), t, t0] para evaluar el límite y la continuidad en t₀.",
        "[[sin(t)/t, t^2 + 1, cos(t)], t, 0]",
    ),
    "surface_intersection": (
        "Intersección de superficies",
        "Introduce [eq1, eq2] en (x, y, z) para parametrizar la curva intersección.",
        "[x^2 + y^2 = 9, z = x^2 - y^2 + 2]",
    ),
    "curve_diff": (
        "Derivada de r(t)",
        "Introduce [r(t), t] o [r(t), t, orden] (orden 1–5).",
        "[[cos(t), sin(t), t^2], t]",
    ),
    "curve_integrate": (
        "Integral / PVI de v(t)",
        "Introduce [v(t), t], [v(t), t, [a, b]] o [v(t), t, [t0, p0]].",
        "[[2*t, cos(t), 3*t^2], t, [0, [1, 0, 2]]]",
    ),
    "kinematics": (
        "Cinemática (v, a, a_T, a_N)",
        "Introduce [r(t), t] o [r(t), t, t0] para velocidad, rapidez y aceleración.",
        "[[cos(t), sin(t)], t]",
    ),
    "arc_length": (
        "Longitud de arco (exacta / Simpson 1/3)",
        "Introduce [r(t), t, [a, b]] o [r(t), t, [a, b], n] (n par positivo).",
        "[[t, t^2], t, [0, 1]]",
    ),
    "frenet_frame": (
        "Triedro de Frenet-Serret (T, N, B)",
        "Introduce [r(t), t], [r(t), t, t0] o [r(t), t, [a, b], t0].",
        "[[cos(t), sin(t), t], t]",
    ),
    "curvature_torsion": (
        "Curvatura κ, radio R y torsión τ",
        "Introduce [r(t), t] o [r(t), t, t0] para κ, R = 1/κ y τ.",
        "[[cos(t), sin(t), t], t]",
    ),
}


class VectorFunctionsModule(TypedModuleBase):
    """Funciones vectoriales r(t), cinemática, longitud de arco y Frenet."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="vector_functions",
            adapter=adapter,
            handlers={
                "curve_domain": op_curve_domain,
                "curve_limit": op_curve_limit,
                "surface_intersection": op_surface_intersection,
                "curve_diff": op_curve_diff,
                "curve_integrate": op_curve_integrate,
                "kinematics": op_kinematics,
                "arc_length": op_arc_length,
                "frenet_frame": op_frenet_frame,
                "curvature_torsion": op_curvature_torsion,
            },
            parse_mode="structured",
        )
