"""Módulo registrado `multiple_integrals` (INT-01 a INT-08)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.multiple_integrals.operations import (
    op_change_of_variables,
    op_change_order,
    op_double_cartesian,
    op_double_polar,
    op_mass_centroid_inertia,
    op_triple_cartesian,
    op_triple_cylindrical,
    op_triple_spherical,
)
from src.infrastructure.sympy_adapter import SympyAdapter

CATALOG_OPS: dict[str, tuple[str, str, str]] = {
    "double_cartesian": (
        "Integral doble cartesiana",
        "Introduce [f, [var_interna, g1, g2], [var_externa, a, b]] "
        "(orden interior → exterior).",
        "[x + y, [y, 0, x], [x, 0, 1]]",
    ),
    "change_order": (
        "Cambio de orden de integración",
        "Introduce [[var_interna, g1, g2], [var_externa, a, b]] "
        "(o añade f al principio) para invertir la región 2D.",
        "[[y, 0, x], [x, 0, 1]]",
    ),
    "double_polar": (
        "Integral doble en polares",
        "Introduce [f, [r, r1, r2], [t, t1, t2]] con x = r cos(t), "
        "y = r sin(t) y dA = r dr dt.",
        "[x^2 + y^2, [r, 0, 1], [t, 0, 2*pi]]",
    ),
    "triple_cartesian": (
        "Integral triple cartesiana",
        "Introduce [f, [v1, a1, b1], [v2, a2, b2], [v3, a3, b3]] "
        "(de más interna a exterior; acepta las 6 permutaciones).",
        "[x*y*z, [z, 0, 1], [y, 0, 1], [x, 0, 1]]",
    ),
    "triple_cylindrical": (
        "Integral triple en cilíndricas",
        "Introduce [f, [v1, a1, b1], [v2, a2, b2], [v3, a3, b3]] "
        "con variables {r, t, z} y dV = r dz dr dt.",
        "[1, [z, 0, 5], [r, 0, 2], [t, 0, 2*pi]]",
    ),
    "triple_spherical": (
        "Integral triple en esféricas",
        "Introduce [f, [v1, a1, b1], [v2, a2, b2], [v3, a3, b3]] "
        "con {p, f, t} (ρ, φ desde +z, θ) y dV = p^2 sin(f) dp df dt.",
        "[1, [p, 0, 1], [f, 0, pi], [t, 0, 2*pi]]",
    ),
    "change_of_variables": (
        "Cambio de variables y jacobiano",
        "Introduce [[x(u,v), y(u,v)], [u, v]] para el jacobiano o "
        "[f, [x, y], [u, u1, u2], [v, v1, v2]] para evaluar la integral.",
        "[[(u + v)/2, (u - v)/2], [u, v]]",
    ),
    "mass_centroid_inertia": (
        "Masa, centroide e inercia",
        "Introduce [rho, [y, g1, g2], [x, a, b]] (2D) o añade [z, z1, z2] "
        "al principio para un sólido 3D (con rho ≥ 0).",
        "[1, [y, 0, 1], [x, 0, 1]]",
    ),
}


class MultipleIntegralsModule(TypedModuleBase):
    """Integrales dobles, triples, cambio de orden, jacobiano y física (INT-01..08)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="multiple_integrals",
            adapter=adapter,
            handlers={
                "double_cartesian": op_double_cartesian,
                "change_order": op_change_order,
                "double_polar": op_double_polar,
                "triple_cartesian": op_triple_cartesian,
                "triple_cylindrical": op_triple_cylindrical,
                "triple_spherical": op_triple_spherical,
                "change_of_variables": op_change_of_variables,
                "mass_centroid_inertia": op_mass_centroid_inertia,
            },
        )
