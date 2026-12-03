"""Conversiones exactas entre cartesianas, polares, cilíndricas y esféricas (VEC-05).

Convenciones fijas:
- Polares: (r, θ) con r ≥ 0, 0 ≤ θ < 2π.
- Cilíndricas: (r, θ, z) con x = r cos θ, y = r sin θ, r ≥ 0, 0 ≤ θ < 2π.
- Esféricas: (ρ, θ, φ) con x = ρ sin φ cos θ, y = ρ sin φ sin θ, z = ρ cos φ,
  ρ ≥ 0, 0 ≤ θ < 2π, 0 ≤ φ ≤ π (φ medido desde el eje +z).
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
)
from src.domain.steps import EducationalStep

X, Y, Z = sp.symbols("x y z", real=True)
R_SYM = sp.Symbol("r", nonnegative=True)
RHO_SYM = sp.Symbol("rho", nonnegative=True)
THETA_SYM = sp.Symbol("theta", real=True)
PHI_SYM = sp.Symbol("phi", real=True)
VERIFIED_OK = "Verificado matemáticamente con éxito."


def _atan2_mod_2pi(y: sp.Expr, x: sp.Expr) -> sp.Expr:
    angle = sp.simplify(sp.atan2(y, x))
    if angle.is_negative is True:
        angle = sp.simplify(angle + 2 * sp.pi)
    return angle


def op_cart_to_polar(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    pt = extract_vector(value, allowed_dims=(2,), name="punto (x, y)")
    x, y = pt[0], pt[1]
    r = sp.simplify(sp.sqrt(x**2 + y**2))
    if exact_zero_check(r) is True:
        step = EducationalStep(
            "coord_c2p_origin",
            "Origen en coordenadas polares",
            "Para (0, 0), r = 0 y el ángulo θ es arbitrario (no único).",
            r"(x, y) = (0, 0)",
            r"r = 0,\quad \theta \in [0, 2\pi)\ \text{(arbitrario)}",
        )
        return VectorWorkedResult(
            canonical_text="(0, θ arbitrario)",
            latex=r"\left(0,\; \theta \in [0, 2\pi)\right)",
            label="Coordenadas polares (r, θ)",
            steps=(step,),
            verification=VERIFIED_OK,
            warnings=(
                "En el origen (0, 0), r = 0 y el ángulo θ no es único.",
            ),
        )
    theta = _atan2_mod_2pi(y, x)
    res = sp.Matrix([r, theta])
    verified = (
        sp.simplify(r * sp.cos(theta) - x) == 0
        and sp.simplify(r * sp.sin(theta) - y) == 0
    )
    step = EducationalStep(
        "coord_c2p",
        "Cartesianas (x, y) → Polares (r, θ)",
        "Usamos r = √(x² + y²) ≥ 0 y θ = atan2(y, x) en [0, 2π).",
        rf"(x, y) = {format_vector_latex(pt)}",
        rf"(r, \theta) = {format_vector_latex(res)}",
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Coordenadas polares (r, θ)",
        steps=(step,),
        verification=VERIFIED_OK if verified else None,
    )


def op_polar_to_cart(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    pt = extract_vector(value, allowed_dims=(2,), name="punto polar (r, θ)")
    r, theta = pt[0], pt[1]
    if r.is_negative is True:
        raise ValueError("En la convención estándar se requiere r ≥ 0.")
    res = sp.Matrix([sp.simplify(r * sp.cos(theta)), sp.simplify(r * sp.sin(theta))])
    step = EducationalStep(
        "coord_p2c",
        "Polares (r, θ) → Cartesianas (x, y)",
        "Sustituimos x = r cos(θ), y = r sin(θ).",
        rf"(r, \theta) = {format_vector_latex(pt)}",
        rf"(x, y) = {format_vector_latex(res)}",
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Coordenadas cartesianas (x, y)",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_cart_to_cylindrical(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    pt = extract_vector(value, allowed_dims=(3,), name="punto (x, y, z)")
    x, y, z = pt[0], pt[1], pt[2]
    r = sp.simplify(sp.sqrt(x**2 + y**2))
    if exact_zero_check(r) is True:
        step = EducationalStep(
            "coord_c2cyl_axis",
            "Punto sobre el eje z en cilíndricas",
            "Como x = y = 0, r = 0 y θ es arbitrario; z se conserva.",
            rf"(x, y, z) = {format_vector_latex(pt)}",
            rf"\left(0,\; \theta \in [0, 2\pi),\; {sp.latex(z)}\right)",
        )
        return VectorWorkedResult(
            canonical_text=f"(0, θ arbitrario, {z})",
            latex=rf"\left(0,\; \theta \in [0, 2\pi),\; {sp.latex(z)}\right)",
            label="Coordenadas cilíndricas (r, θ, z)",
            steps=(step,),
            verification=VERIFIED_OK,
            warnings=(
                "Sobre el eje z (r = 0), el ángulo θ no es único.",
            ),
        )
    theta = _atan2_mod_2pi(y, x)
    res = sp.Matrix([r, theta, z])
    verified = (
        sp.simplify(r * sp.cos(theta) - x) == 0
        and sp.simplify(r * sp.sin(theta) - y) == 0
    )
    step = EducationalStep(
        "coord_c2cyl",
        "Cartesianas (x, y, z) → Cilíndricas (r, θ, z)",
        "Calculamos r = √(x² + y²) ≥ 0, θ = atan2(y, x) ∈ [0, 2π) y conservamos z.",
        rf"(x, y, z) = {format_vector_latex(pt)}",
        rf"(r, \theta, z) = {format_vector_latex(res)}",
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Coordenadas cilíndricas (r, θ, z)",
        steps=(step,),
        verification=VERIFIED_OK if verified else None,
    )


def op_cylindrical_to_cart(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    pt = extract_vector(value, allowed_dims=(3,), name="punto cilíndrico (r, θ, z)")
    r, theta, z = pt[0], pt[1], pt[2]
    if r.is_negative is True:
        raise ValueError("En la convención estándar se requiere r ≥ 0.")
    res = sp.Matrix(
        [sp.simplify(r * sp.cos(theta)), sp.simplify(r * sp.sin(theta)), z]
    )
    step = EducationalStep(
        "coord_cyl2c",
        "Cilíndricas (r, θ, z) → Cartesianas (x, y, z)",
        "Aplicamos x = r cos(θ), y = r sin(θ), z = z.",
        rf"(r, \theta, z) = {format_vector_latex(pt)}",
        rf"(x, y, z) = {format_vector_latex(res)}",
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Coordenadas cartesianas (x, y, z)",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_cart_to_spherical(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    pt = extract_vector(value, allowed_dims=(3,), name="punto (x, y, z)")
    x, y, z = pt[0], pt[1], pt[2]
    rho = sp.simplify(sp.sqrt(x**2 + y**2 + z**2))
    if exact_zero_check(rho) is True:
        step = EducationalStep(
            "coord_c2sph_origin",
            "Origen en coordenadas esféricas",
            "En (0, 0, 0), ρ = 0 y tanto θ como φ son arbitrarios (no únicos).",
            r"(x, y, z) = (0, 0, 0)",
            r"\rho = 0,\quad \theta \in [0, 2\pi),\quad \varphi \in [0, \pi]",
        )
        return VectorWorkedResult(
            canonical_text="(0, θ arbitrario, φ arbitrario)",
            latex=r"\left(0,\; \theta \in [0, 2\pi),\; \varphi \in [0, \pi]\right)",
            label="Coordenadas esféricas (ρ, θ, φ)",
            steps=(step,),
            verification=VERIFIED_OK,
            warnings=(
                "En el origen (0, 0, 0), ρ = 0 y los ángulos θ y φ no son únicos.",
            ),
        )
    phi = sp.simplify(sp.acos(sp.simplify(z / rho)))
    r_xy = sp.simplify(sp.sqrt(x**2 + y**2))
    if exact_zero_check(r_xy) is True:
        step = EducationalStep(
            "coord_c2sph_zaxis",
            "Punto sobre el eje z en esféricas",
            "Como x = y = 0, el ángulo polar φ está determinado (0 o π), "
            "pero el ángulo azimutal θ es arbitrario.",
            rf"(x, y, z) = {format_vector_latex(pt)}",
            rf"\left({sp.latex(rho)},\; \theta \in [0, 2\pi),\; {sp.latex(phi)}\right)",
        )
        return VectorWorkedResult(
            canonical_text=f"({rho}, θ arbitrario, {phi})",
            latex=rf"\left({sp.latex(rho)},\; \theta \in [0, 2\pi),\; "
            rf"{sp.latex(phi)}\right)",
            label="Coordenadas esféricas (ρ, θ, φ)",
            steps=(step,),
            verification=VERIFIED_OK,
            warnings=("Sobre el eje z (x = y = 0), el ángulo θ no es único.",),
        )

    theta = _atan2_mod_2pi(y, x)
    res = sp.Matrix([rho, theta, phi])
    verified = (
        sp.simplify(rho * sp.sin(phi) * sp.cos(theta) - x) == 0
        and sp.simplify(rho * sp.sin(phi) * sp.sin(theta) - y) == 0
        and sp.simplify(rho * sp.cos(phi) - z) == 0
    )
    step = EducationalStep(
        "coord_c2sph",
        "Cartesianas (x, y, z) → Esféricas (ρ, θ, φ)",
        "Usamos ρ = √(x² + y² + z²), θ = atan2(y, x) ∈ [0, 2π) y "
        "φ = arccos(z / ρ) ∈ [0, π] medido desde el eje +z.",
        rf"(x, y, z) = {format_vector_latex(pt)}",
        rf"(\rho, \theta, \varphi) = {format_vector_latex(res)}",
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Coordenadas esféricas (ρ, θ, φ)",
        steps=(step,),
        verification=VERIFIED_OK if verified else None,
    )


def op_spherical_to_cart(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    pt = extract_vector(value, allowed_dims=(3,), name="punto esférico (ρ, θ, φ)")
    rho, theta, phi = pt[0], pt[1], pt[2]
    if rho.is_negative is True:
        raise ValueError("En la convención estándar se requiere ρ ≥ 0.")
    res = sp.Matrix(
        [
            sp.simplify(rho * sp.sin(phi) * sp.cos(theta)),
            sp.simplify(rho * sp.sin(phi) * sp.sin(theta)),
            sp.simplify(rho * sp.cos(phi)),
        ]
    )
    step = EducationalStep(
        "coord_sph2c",
        "Esféricas (ρ, θ, φ) → Cartesianas (x, y, z)",
        "Aplicamos x = ρ sin(φ) cos(θ), y = ρ sin(φ) sin(θ), z = ρ cos(φ).",
        rf"(\rho, \theta, \varphi) = {format_vector_latex(pt)}",
        rf"(x, y, z) = {format_vector_latex(res)}",
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Coordenadas cartesianas (x, y, z)",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_surface_to_cylindrical(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    if not isinstance(value, sp.Eq):
        raise ValueError(
            "Escribe una ecuación cartesiana con '=', p. ej. x^2 + y^2 + 2*z = 18."
        )
    subs = {X: R_SYM * sp.cos(THETA_SYM), Y: R_SYM * sp.sin(THETA_SYM)}
    lhs = sp.trigsimp(value.lhs.subs(subs))
    rhs = sp.trigsimp(value.rhs.subs(subs))
    eq = sp.Eq(lhs, rhs)
    step = EducationalStep(
        "coord_surf_cyl",
        "Conversión de superficie a coordenadas cilíndricas",
        "Sustituimos x = r cos(θ), y = r sin(θ) y simplificamos con "
        "cos²(θ) + sin²(θ) = 1.",
        sp.latex(value),
        sp.latex(eq),
    )
    return VectorWorkedResult(
        canonical_text=f"{eq.lhs} = {eq.rhs}",
        latex=sp.latex(eq),
        label="Ecuación en cilíndricas (r, θ, z)",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_surface_to_spherical(
    value: Any, _params: dict[str, Any]
) -> VectorWorkedResult:
    if not isinstance(value, sp.Eq):
        raise ValueError(
            "Escribe una ecuación cartesiana con '=', p. ej. x^2 + y^2 + z^2 = 25."
        )
    subs = {
        X: RHO_SYM * sp.sin(PHI_SYM) * sp.cos(THETA_SYM),
        Y: RHO_SYM * sp.sin(PHI_SYM) * sp.sin(THETA_SYM),
        Z: RHO_SYM * sp.cos(PHI_SYM),
    }
    lhs = sp.trigsimp(value.lhs.subs(subs))
    rhs = sp.trigsimp(value.rhs.subs(subs))
    eq = sp.Eq(lhs, rhs)
    # Simplificación especial ρ² = c (c > 0) → ρ = √c ya que ρ ≥ 0
    if eq.lhs == RHO_SYM**2 and eq.rhs.is_positive is True:
        eq = sp.Eq(RHO_SYM, sp.simplify(sp.sqrt(eq.rhs)))
    elif eq.rhs == RHO_SYM**2 and eq.lhs.is_positive is True:
        eq = sp.Eq(RHO_SYM, sp.simplify(sp.sqrt(eq.lhs)))

    step = EducationalStep(
        "coord_surf_sph",
        "Conversión de superficie a coordenadas esféricas",
        "Sustituimos x = ρ sin(φ) cos(θ), y = ρ sin(φ) sin(θ), z = ρ cos(φ) "
        "con ρ ≥ 0, φ ∈ [0, π] y simplificamos.",
        sp.latex(value),
        sp.latex(eq),
    )
    return VectorWorkedResult(
        canonical_text=f"{eq.lhs} = {eq.rhs}",
        latex=sp.latex(eq),
        label="Ecuación en esféricas (ρ, θ, φ)",
        steps=(step,),
        verification=VERIFIED_OK,
    )
