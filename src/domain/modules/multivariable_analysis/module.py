"""Módulo registrado `multivariable_analysis` (DIF-01 a DIF-09)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.multivariable_analysis.limits_diff import (
    op_chain_rule,
    op_gradient_analysis,
    op_implicit_diff,
    op_mixed_partials_diff,
    op_multivar_limit,
    op_tangent_plane,
)
from src.domain.modules.multivariable_analysis.taylor_opt import (
    op_absolute_extrema,
    op_lagrange_multipliers,
    op_local_extrema,
    op_taylor_hessian,
)
from src.infrastructure.sympy_adapter import SympyAdapter

CATALOG_OPS: dict[str, tuple[str, str, str]] = {
    "multivar_limit": (
        "Límite multivariable",
        "Introduce [f, [x, y], [x0, y0]] (2 o 3 variables). Evalúa dominio, "
        "refuta por trayectorias o demuestra convergencia uniforme.",
        "[x^2/(x^2 + y^2), [x, y], [0, 0]]",
    ),
    "mixed_partials_diff": (
        "Parciales mixtas y diferencial",
        "Introduce [f, [x, y]] o [f, [x, y], [x0, y0]] para parciales de orden 1–2, "
        "simetría de Clairaut y diferencial total df.",
        "[x^2*y + sin(x*y), [x, y]]",
    ),
    "chain_rule": (
        "Regla de la cadena multivariable",
        "Introduce [f, [[x, x(t)], [y, y(t)]], t] o con parámetros [u, v] "
        "(admite 2 o 3 variables intermedias).",
        "[x^2 + y^2, [[x, t], [y, t^2]], t]",
    ),
    "implicit_diff": (
        "Derivación implícita",
        "Introduce [F(x, y, z) = 0, [x, y], z] o [F(x, y) = 0, [x], y] para "
        "calcular las derivadas implícitas donde F_z ≠ 0.",
        "[x^2 + y^2 + z^2 = 9, [x, y], z]",
    ),
    "tangent_plane": (
        "Plano tangente y linealización",
        "Introduce [f(x, y), [x, y], [a, b]] o superficie implícita "
        "[F(x, y, z) = 0, [x, y, z], [a, b, c]].",
        "[x^2 + y^2, [x, y], [1, 2]]",
    ),
    "gradient_analysis": (
        "Análisis del gradiente",
        "Introduce [f, [x, y], [a, b]] (2D o 3D) para ∇f(P), tasa máxima "
        "||∇f(P)||, dirección de ascenso y direcciones de cambio nulo.",
        "[x^2 + y^2, [x, y], [3, 4]]",
    ),
    "taylor_hessian": (
        "Taylor y matriz hessiana",
        "Introduce [f, [x, y], [a, b], orden] (orden 1 a 4, por defecto 2) "
        "para obtener H_f(P) y el polinomio T_k.",
        "[exp(x + y), [x, y], [0, 0], 2]",
    ),
    "local_extrema": (
        "Extremos locales (Hessiana)",
        "Introduce [f, [x, y]] (o 3D) para hallar puntos críticos reales y "
        "clasificar mínimos, máximos y puntos de silla.",
        "[x^2 - y^2, [x, y]]",
    ),
    "absolute_extrema": (
        "Extremos absolutos en región",
        "Introduce rectángulo [f, [x, y], [[x0, x1], [y0, y1]]] o disco "
        "[f, [x, y], [x0, y0, R]] con análisis de interior y frontera.",
        "[x^2 + y^2, [x, y], [0, 0, 1]]",
    ),
    "lagrange_multipliers": (
        "Multiplicadores de Lagrange",
        "Introduce [f, g = 0, [x, y]] o [f, [g1 = 0, g2 = 0], [x, y, z]] "
        "incluyendo revisión de puntos degenerados (∇g = 0).",
        "[x + y, x^2 + y^2 = 1, [x, y]]",
    ),
}


class MultivariableAnalysisModule(TypedModuleBase):
    """Análisis diferencial multivariable y optimización (DIF-01 a DIF-09)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="multivariable_analysis",
            adapter=adapter,
            handlers={
                "multivar_limit": op_multivar_limit,
                "mixed_partials_diff": op_mixed_partials_diff,
                "chain_rule": op_chain_rule,
                "implicit_diff": op_implicit_diff,
                "tangent_plane": op_tangent_plane,
                "gradient_analysis": op_gradient_analysis,
                "taylor_hessian": op_taylor_hessian,
                "local_extrema": op_local_extrema,
                "absolute_extrema": op_absolute_extrema,
                "lagrange_multipliers": op_lagrange_multipliers,
            },
        )
