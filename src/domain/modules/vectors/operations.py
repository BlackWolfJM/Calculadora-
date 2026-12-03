"""Operaciones exactas de álgebra vectorial, proyecciones y ángulos (VEC-01/02)."""

from __future__ import annotations

from typing import Any

import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    check_nonzero_vector,
    exact_zero_check,
    extract_scalar,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
    require_items,
)
from src.domain.responses import MathPayload, ResultItem
from src.domain.steps import EducationalStep

VERIFIED_OK = "Verificado matemáticamente con éxito."


def _same_dim_pair(value: Any) -> tuple[sp.Matrix, sp.Matrix]:
    raw_u, raw_v = require_items(value, 2, "Usa la forma [u, v].")
    u = extract_vector(raw_u, allowed_dims=(2, 3), name="vector u")
    v = extract_vector(raw_v, allowed_dims=(2, 3), name="vector v")
    if u.rows != v.rows:
        raise ValueError(
            f"Los vectores deben tener la misma dimensión ({u.rows} ≠ {v.rows})."
        )
    return u, v


def op_add(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u, v = _same_dim_pair(value)
    res = (u + v).applyfunc(sp.simplify)
    step = EducationalStep(
        "vec_add",
        "Suma de vectores componente a componente",
        f"Se suman las {u.rows} componentes correspondientes de u y v.",
        rf"{format_vector_latex(u)} + {format_vector_latex(v)}",
        format_vector_latex(res),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Suma vectorial u + v",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_subtract(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u, v = _same_dim_pair(value)
    res = (u - v).applyfunc(sp.simplify)
    step = EducationalStep(
        "vec_sub",
        "Resta de vectores componente a componente",
        f"Se restan las {u.rows} componentes correspondientes u_i − v_i.",
        rf"{format_vector_latex(u)} - {format_vector_latex(v)}",
        format_vector_latex(res),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Resta vectorial u − v",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_scale(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_u, raw_c = require_items(value, 2, "Usa la forma [u, c].")
    u = extract_vector(raw_u, allowed_dims=(2, 3), name="vector u")
    c = extract_scalar(raw_c)
    res = (c * u).applyfunc(sp.simplify)
    step = EducationalStep(
        "vec_scale",
        "Producto por un escalar",
        "Se multiplica cada componente del vector por el escalar c.",
        rf"{sp.latex(c)} \cdot {format_vector_latex(u)}",
        format_vector_latex(res),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Vector escalado c·u",
        steps=(step,),
        verification=VERIFIED_OK,
    )


def op_norm(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u = extract_vector(value, allowed_dims=(2, 3), name="vector u")
    sq_sum = sp.simplify(u.dot(u))
    norm = sp.simplify(sp.sqrt(sq_sum))
    terms = " + ".join(rf"\left({sp.latex(c)}\right)^2" for c in u)
    step = EducationalStep(
        "vec_norm",
        "Norma euclídea",
        "Se suman los cuadrados de las componentes y se extrae la raíz cuadrada.",
        rf"\|\mathbf{{u}}\| = \sqrt{{{terms}}} = \sqrt{{{sp.latex(sq_sum)}}}",
        sp.latex(norm),
    )
    related: list[ResultItem] = []
    approx = numeric_approx_text(norm)
    if approx is not None:
        related.append(
            ResultItem(MathPayload(approx, approx), "Aproximación decimal")
        )
    return VectorWorkedResult(
        canonical_text=str(norm),
        latex=sp.latex(norm),
        label="Norma ||u||",
        steps=(step,),
        related=tuple(related),
        verification=VERIFIED_OK,
    )


def op_unit(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u = extract_vector(value, allowed_dims=(2, 3), name="vector u")
    warnings = check_nonzero_vector(u, "vector u")
    norm = sp.simplify(sp.sqrt(u.dot(u)))
    unit_v = (u / norm).applyfunc(sp.simplify)
    norm_check = sp.simplify(unit_v.dot(unit_v) - 1) == 0
    steps = (
        EducationalStep(
            "vec_unit_norm",
            "Cálculo de la norma",
            "Primero hallamos ||u|| y confirmamos que el vector no es nulo.",
            rf"\mathbf{{u}} = {format_vector_latex(u)}",
            rf"\|\mathbf{{u}}\| = {sp.latex(norm)}",
        ),
        EducationalStep(
            "vec_unit_div",
            "Normalización",
            "Dividimos cada componente entre ||u|| para obtener un vector unitario.",
            r"\hat{\mathbf{u}} = \frac{\mathbf{u}}{\|\mathbf{u}\|}",
            format_vector_latex(unit_v),
        ),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(unit_v),
        latex=format_vector_latex(unit_v),
        label="Vector unitario û",
        steps=steps,
        verification=VERIFIED_OK if norm_check else None,
        warnings=warnings,
    )


def op_dot(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u, v = _same_dim_pair(value)
    prod = sp.simplify(u.dot(v))
    terms = " + ".join(
        rf"\left({sp.latex(a)}\right)\left({sp.latex(b)}\right)" for a, b in zip(u, v)
    )
    is_ortho = exact_zero_check(prod) is True
    extra_note = (
        " Como el producto punto es 0, los vectores son ortogonales."
        if is_ortho
        else ""
    )
    step = EducationalStep(
        "vec_dot",
        "Producto escalar (punto)",
        f"Multiplicamos componentes homólogas y sumamos.{extra_note}",
        rf"\mathbf{{u}}\cdot\mathbf{{v}} = {terms}",
        sp.latex(prod),
    )
    related: list[ResultItem] = []
    if is_ortho:
        related.append(
            ResultItem(
                MathPayload("Ortogonales", r"\mathbf{u}\perp\mathbf{v}"),
                "Relación geométrica",
            )
        )
    return VectorWorkedResult(
        canonical_text=str(prod),
        latex=sp.latex(prod),
        label="Producto punto u · v",
        steps=(step,),
        related=tuple(related),
        verification=VERIFIED_OK,
    )


def op_cross(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_u, raw_v = require_items(value, 2, "Usa la forma [u, v] con vectores en R³.")
    u = extract_vector(raw_u, allowed_dims=(3,), name="vector u (R³)")
    v = extract_vector(raw_v, allowed_dims=(3,), name="vector v (R³)")
    res = u.cross(v).applyfunc(sp.simplify)
    area = sp.simplify(sp.sqrt(res.dot(res)))
    verified = (
        sp.simplify(res.dot(u)) == 0
        and sp.simplify(res.dot(v)) == 0
    )
    steps = (
        EducationalStep(
            "vec_cross_det",
            "Producto vectorial en R³",
            "Se expande el determinante simbólico con i, j, k siguiendo la regla "
            "de la mano derecha.",
            rf"{format_vector_latex(u)} \times {format_vector_latex(v)}",
            format_vector_latex(res),
        ),
        EducationalStep(
            "vec_cross_check",
            "Comprobación de ortogonalidad",
            "El producto cruz es ortogonal a u y a v, y su norma equivale al "
            "área del paralelogramo que forman.",
            r"(\mathbf{u}\times\mathbf{v})\cdot\mathbf{u}=0,\quad "
            r"(\mathbf{u}\times\mathbf{v})\cdot\mathbf{v}=0",
            rf"\|\mathbf{{u}}\times\mathbf{{v}}\| = {sp.latex(area)}",
        ),
    )
    related = (
        ResultItem(
            MathPayload(str(area), sp.latex(area)),
            "Área del paralelogramo ||u × v||",
        ),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(res),
        latex=format_vector_latex(res),
        label="Producto cruz u × v",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
    )


def op_triple_scalar(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_u, raw_v, raw_w = require_items(
        value, 3, "Usa la forma [u, v, w] en R³."
    )
    u = extract_vector(raw_u, allowed_dims=(3,), name="vector u (R³)")
    v = extract_vector(raw_v, allowed_dims=(3,), name="vector v (R³)")
    w = extract_vector(raw_w, allowed_dims=(3,), name="vector w (R³)")
    vw = v.cross(w).applyfunc(sp.simplify)
    triple = sp.simplify(u.dot(vw))
    vol = sp.simplify(sp.Abs(triple))
    coplanar = exact_zero_check(triple) is True
    steps = (
        EducationalStep(
            "vec_triple_cross",
            "Producto vectorial v × w",
            "Calculamos primero el vector perpendicular al plano formado por v y w.",
            rf"{format_vector_latex(v)} \times {format_vector_latex(w)}",
            format_vector_latex(vw),
        ),
        EducationalStep(
            "vec_triple_dot",
            "Producto triple escalar u · (v × w)",
            "Proyectamos u sobre v × w; su valor absoluto es el volumen del "
            "paralelepípedo."
            + (
                " Como resulta 0, los tres vectores son coplanares."
                if coplanar
                else ""
            ),
            rf"{format_vector_latex(u)} \cdot {format_vector_latex(vw)}",
            sp.latex(triple),
        ),
    )
    mat_det = sp.simplify(sp.Matrix.hstack(u, v, w).det())
    verified = sp.simplify(triple - mat_det) == 0
    related = (
        ResultItem(
            MathPayload(str(vol), sp.latex(vol)),
            "Volumen del paralelepípedo |u·(v×w)|",
        ),
    )
    return VectorWorkedResult(
        canonical_text=str(triple),
        latex=sp.latex(triple),
        label="Producto triple escalar u · (v × w)",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
    )


def op_angle(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u, v = _same_dim_pair(value)
    warnings = check_nonzero_vector(u, "vector u") + check_nonzero_vector(v, "vector v")
    dot_uv = sp.simplify(u.dot(v))
    nu = sp.simplify(sp.sqrt(u.dot(u)))
    nv = sp.simplify(sp.sqrt(v.dot(v)))
    cos_theta = sp.simplify(dot_uv / (nu * nv))
    theta = sp.simplify(sp.acos(cos_theta))
    deg = sp.simplify(theta * 180 / sp.pi)

    steps = (
        EducationalStep(
            "vec_angle_cos",
            "Coseno del ángulo entre vectores",
            "Usamos cos(θ) = (u · v) / (||u|| · ||v||).",
            rf"\cos\theta = \frac{{{sp.latex(dot_uv)}}}"
            rf"{{{sp.latex(nu)}\cdot{sp.latex(nv)}}}",
            rf"\cos\theta = {sp.latex(cos_theta)}",
        ),
        EducationalStep(
            "vec_angle_acos",
            "Ángulo exacto en radianes",
            "Aplicamos arccos para obtener θ ∈ [0, π].",
            rf"\theta = \arccos\left({sp.latex(cos_theta)}\right)",
            rf"\theta = {sp.latex(theta)}",
        ),
    )
    related: list[ResultItem] = [
        ResultItem(MathPayload(str(deg), rf"{sp.latex(deg)}^\circ"), "Ángulo en grados")
    ]
    approx_deg = numeric_approx_text(deg)
    if approx_deg is not None:
        related.append(
            ResultItem(
                MathPayload(f"{approx_deg} deg", rf"{approx_deg}^\circ"),
                "Aproximación en grados",
            )
        )
    return VectorWorkedResult(
        canonical_text=str(theta),
        latex=sp.latex(theta),
        label="Ángulo θ (radianes)",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_projection(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u, v = _same_dim_pair(value)
    warnings = check_nonzero_vector(v, "vector destino v")
    dot_uv = sp.simplify(u.dot(v))
    dot_vv = sp.simplify(v.dot(v))
    factor = sp.simplify(dot_uv / dot_vv)
    proj = (factor * v).applyfunc(sp.simplify)
    orth = (u - proj).applyfunc(sp.simplify)
    scalar_comp = sp.simplify(dot_uv / sp.sqrt(dot_vv))

    verified = (
        sp.simplify(orth.dot(v)) == 0
        and all(sp.simplify(a - b) == 0 for a, b in zip(proj + orth, u))
    )
    steps = (
        EducationalStep(
            "vec_proj_formula",
            "Proyección vectorial de u sobre v",
            "Calculamos el factor (u · v)/(v · v) y lo multiplicamos por v.",
            rf"\operatorname{{proj}}_{{\mathbf{{v}}}}(\mathbf{{u}}) = "
            rf"\frac{{{sp.latex(dot_uv)}}}{{{sp.latex(dot_vv)}}}{format_vector_latex(v)}",
            format_vector_latex(proj),
        ),
        EducationalStep(
            "vec_proj_orth",
            "Componente perpendicular u⊥ = u − proj_v(u)",
            "La diferencia u − proj_v(u) es ortogonal a v (u⊥ · v = 0).",
            rf"\mathbf{{u}}_\perp = {format_vector_latex(u)}"
            rf" - {format_vector_latex(proj)}",
            format_vector_latex(orth),
        ),
    )
    related = (
        ResultItem(
            MathPayload(str(scalar_comp), sp.latex(scalar_comp)),
            "Proyección escalar comp_v(u)",
        ),
        ResultItem(
            MathPayload(format_vector_canonical(orth), format_vector_latex(orth)),
            "Componente perpendicular u⊥",
        ),
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(proj),
        latex=format_vector_latex(proj),
        label="Proyección vectorial proj_v(u)",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
        warnings=warnings,
    )


def op_direction_cosines(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    u = extract_vector(value, allowed_dims=(2, 3), name="vector u")
    warnings = check_nonzero_vector(u, "vector u")
    norm = sp.simplify(sp.sqrt(u.dot(u)))
    cosines = (u / norm).applyfunc(sp.simplify)
    angles = [sp.simplify(sp.acos(c)) for c in cosines]
    verified = sp.simplify(sum(c**2 for c in cosines) - 1) == 0
    step = EducationalStep(
        "vec_dircos",
        "Cosenos directores",
        "Cada coseno director es u_i / ||u||; la suma de sus cuadrados vale 1.",
        rf"\frac{{{format_vector_latex(u)}}}{{{sp.latex(norm)}}}",
        format_vector_latex(cosines),
    )
    names = ("α", "β", "γ")
    related = tuple(
        ResultItem(MathPayload(str(ang), sp.latex(ang)), f"Ángulo director {names[i]}")
        for i, ang in enumerate(angles)
    )
    return VectorWorkedResult(
        canonical_text=format_vector_canonical(cosines),
        latex=format_vector_latex(cosines),
        label="Cosenos directores",
        steps=(step,),
        related=related,
        verification=VERIFIED_OK if verified else None,
        warnings=warnings,
    )
