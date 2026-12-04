"""Módulo registrado `surface_integrals` (PR12–PR13: SUP-01 a SUP-07)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.surface_integrals.surfaces import (
    op_surface_analysis,
    op_surface_area_scalar,
    op_surface_flux,
)
from src.domain.modules.surface_integrals.theorems import (
    op_gauss_divergence,
    op_stokes_theorem,
)
from src.infrastructure.sympy_adapter import SympyAdapter

CATALOG_OPS: dict[str, tuple[str, str, str]] = {
    "surface_analysis": (
        "Superficie paramétrica (N, ||r_u × r_v||, EFG)",
        "Introduce [r(u,v), [u, v]], [r(u,v), [u, u0, u1], [v, v0, v1]] "
        "o incluye [u0, v0] para plano tangente.",
        "[[u, v, u^2 + v^2], [u, -1, 1], [v, -1, 1]]",
    ),
    "surface_area_scalar": (
        "Área e integral escalar ∬_S f dS",
        "Introduce [f, r(u,v), [u, u0, u1], [v, v0, v1]] "
        "(o [r(u,v), [u, u0, u1], [v, v0, v1]] para área).",
        "[1, [sin(u)*cos(v), sin(u)*sin(v), cos(u)], [u, 0, pi], [v, 0, 2*pi]]",
    ),
    "surface_flux": (
        "Flujo superficial ∬_S F · dS",
        "Introduce [F, r(u,v), [u, u0, u1], [v, v0, v1]] o grafo "
        "[F, g(x,y), [x, x0, x1], [y, y0, y1]] (orientación opcional 1/-1).",
        "[[x, y, z], [sin(u)*cos(v), sin(u)*sin(v), cos(u)], "
        "[u, 0, pi], [v, 0, 2*pi]]",
    ),
    "stokes_theorem": (
        "Teorema de Stokes (∬ (∇×F)·dS = ∮ F·dr)",
        "Introduce [F, r(u,v), [u, u0, u1], [v, v0, v1], c(t), [t, t0, t1]] "
        "o atajo de disco [F, [x0, y0, z0, R]].",
        "[[-y/2, x/2, 0], [0, 0, 0, 1]]",
    ),
    "gauss_divergence": (
        "Teorema de Gauss / Divergencia",
        "Introduce [F, [R]] (esfera), [F, [R, H]] (cilindro) o "
        "[F, [[x0, x1], [y0, y1], [z0, z1]]] (caja).",
        "[[x, y, z], [1]]",
    ),
}


class SurfaceIntegralsModule(TypedModuleBase):
    """Integrales de superficie, flujo, Stokes y Gauss-Divergencia (SUP-01..07)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="surface_integrals",
            adapter=adapter,
            handlers={
                "surface_analysis": op_surface_analysis,
                "surface_area_scalar": op_surface_area_scalar,
                "surface_flux": op_surface_flux,
                "stokes_theorem": op_stokes_theorem,
                "gauss_divergence": op_gauss_divergence,
            },
        )
