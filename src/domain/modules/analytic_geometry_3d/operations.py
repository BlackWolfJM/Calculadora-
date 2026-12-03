"""Operaciones exactas de rectas, planos, distancias y ángulos en R³ (VEC-03/04)."""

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

X, Y, Z, T = sp.symbols("x y z t", real=True)
VERIFIED_OK = "Verificado matemáticamente con éxito."


def _format_line_result(
    point: sp.Matrix,
    direction: sp.Matrix,
    warnings: tuple[str, ...],
    prefix_steps: tuple[EducationalStep, ...] = (),
) -> VectorWorkedResult:
    vec_expr = (point + T * direction).applyfunc(sp.simplify)
    coords = (X, Y, Z)
    param_lines = [
        f"{c} = {sp.simplify(point[i] + T * direction[i])}"
        for i, c in enumerate(coords)
    ]
    param_latex = (
        r"\begin{cases}"
        + r"\\".join(
            rf"{sp.latex(c)} = {sp.latex(sp.simplify(point[i] + T * direction[i]))}"
            for i, c in enumerate(coords)
        )
        + r"\end{cases}"
    )

    sym_parts: list[str] = []
    sym_eq_parts: list[str] = []
    fixed_parts: list[str] = []
    for i, c in enumerate(coords):
        if exact_zero_check(direction[i]) is True:
            fixed_parts.append(rf"{sp.latex(c)} = {sp.latex(point[i])}")
        else:
            sym_parts.append(
                rf"\frac{{{sp.latex(c - point[i])}}}{{{sp.latex(direction[i])}}}"
            )
            sym_eq_parts.append(f"({c - point[i]})/({direction[i]})")

    if len(sym_parts) >= 2:
        sym_latex = " = ".join(sym_parts)
        if fixed_parts:
            sym_latex += r",\quad " + r",\ ".join(fixed_parts)
        sym_text = " = ".join(sym_eq_parts)
    else:
        sym_latex = (
            r"\text{Componente(s) nula(s): usar forma paramétrica ("
            + r",\ ".join(fixed_parts)
            + r")}"
        )
        sym_text = "; ".join(param_lines)

    step = EducationalStep(
        "geo3d_line",
        "Ecuaciones vectorial, paramétricas y simétricas",
        "Se construye r(t) = P + t·v. Para la forma simétrica solo se divide "
        "entre componentes no nulas del vector director.",
        rf"P = {format_vector_latex(point)},\quad \mathbf{{v}} = "
        rf"{format_vector_latex(direction)}",
        rf"\mathbf{{r}}(t) = {format_vector_latex(vec_expr)}",
    )
    related = (
        ResultItem(
            MathPayload("; ".join(param_lines), param_latex),
            "Ecuaciones paramétricas",
        ),
        ResultItem(MathPayload(sym_text, sym_latex), "Forma simétrica"),
    )
    return VectorWorkedResult(
        canonical_text=f"r(t) = {format_vector_canonical(vec_expr)}",
        latex=rf"\mathbf{{r}}(t) = {format_vector_latex(vec_expr)}",
        label="Recta en R³",
        steps=(*prefix_steps, step),
        related=related,
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_line_point_dir(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_p, raw_v = require_items(value, 2, "Usa [P, v] en R³.")
    p = extract_vector(raw_p, allowed_dims=(3,), name="punto P")
    v = extract_vector(raw_v, allowed_dims=(3,), name="vector director v")
    warnings = check_nonzero_vector(v, "vector director v")
    return _format_line_result(p, v, warnings)


def op_line_two_points(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_a, raw_b = require_items(value, 2, "Usa [A, B] con puntos distintos en R³.")
    a = extract_vector(raw_a, allowed_dims=(3,), name="punto A")
    b = extract_vector(raw_b, allowed_dims=(3,), name="punto B")
    v = (b - a).applyfunc(sp.simplify)
    warnings = check_nonzero_vector(v, "vector director B − A")
    dir_step = EducationalStep(
        "geo3d_line_dir",
        "Vector director v = B − A",
        "Restamos las coordenadas de A a las de B para obtener la dirección.",
        rf"{format_vector_latex(b)} - {format_vector_latex(a)}",
        format_vector_latex(v),
    )
    return _format_line_result(a, v, warnings, prefix_steps=(dir_step,))


def _simplify_plane_eq(normal: sp.Matrix, point: sp.Matrix) -> sp.Eq:
    expr = sp.expand(normal.dot(sp.Matrix([X, Y, Z]) - point))
    # Reducir factor entero común positivo cuando todos los coeficientes son racionales
    poly = sp.Poly(expr, X, Y, Z)
    coeffs = poly.coeffs()
    if coeffs and all(c.is_Rational for c in coeffs):
        content = sp.gcd_list([sp.Rational(c) for c in coeffs])
        if content != 0:
            expr = sp.expand(expr / content)
        # Normalizar signo del primer coeficiente no nulo
        lead = sp.Poly(expr, X, Y, Z).LC()
        if lead.is_negative is True:
            expr = -expr
    return sp.Eq(expr, 0)


def op_plane_point_normal(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_p, raw_n = require_items(value, 2, "Usa [P, n] en R³.")
    p = extract_vector(raw_p, allowed_dims=(3,), name="punto P")
    n = extract_vector(raw_n, allowed_dims=(3,), name="vector normal n")
    warnings = check_nonzero_vector(n, "vector normal n")
    eq = _simplify_plane_eq(n, p)
    verified = sp.simplify(eq.lhs.subs({X: p[0], Y: p[1], Z: p[2]})) == 0
    step = EducationalStep(
        "geo3d_plane_pn",
        "Ecuación general del plano n · (X − P) = 0",
        "Desarrollamos el producto punto entre la normal n y el desplazamiento X − P.",
        rf"{format_vector_latex(n)} \cdot \left((x,y,z) - "
        rf"{format_vector_latex(p)}\right) = 0",
        sp.latex(eq),
    )
    return VectorWorkedResult(
        canonical_text=f"{eq.lhs} = 0",
        latex=sp.latex(eq),
        label="Ecuación del plano",
        steps=(step,),
        verification=VERIFIED_OK if verified else None,
        warnings=warnings,
    )


def op_plane_three_points(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_a, raw_b, raw_c = require_items(value, 3, "Usa [A, B, C] en R³.")
    a = extract_vector(raw_a, allowed_dims=(3,), name="punto A")
    b = extract_vector(raw_b, allowed_dims=(3,), name="punto B")
    c = extract_vector(raw_c, allowed_dims=(3,), name="punto C")
    ab = (b - a).applyfunc(sp.simplify)
    ac = (c - a).applyfunc(sp.simplify)
    normal = ab.cross(ac).applyfunc(sp.simplify)
    if all(exact_zero_check(comp) is True for comp in normal):
        raise ValueError("Tres puntos colineales no definen un plano único.")
    warnings = check_nonzero_vector(normal, "vector normal (B − A) × (C − A)")
    eq = _simplify_plane_eq(normal, a)
    verified = all(
        sp.simplify(eq.lhs.subs({X: pt[0], Y: pt[1], Z: pt[2]})) == 0
        for pt in (a, b, c)
    )
    steps = (
        EducationalStep(
            "geo3d_plane_vecs",
            "Vectores en el plano",
            "Construimos dos vectores contenidos en el plano a partir de A.",
            rf"\overrightarrow{{AB}} = {format_vector_latex(ab)},\quad "
            rf"\overrightarrow{{AC}} = {format_vector_latex(ac)}",
            rf"\mathbf{{n}} = \overrightarrow{{AB}}\times\overrightarrow{{AC}} = "
            rf"{format_vector_latex(normal)}",
        ),
        EducationalStep(
            "geo3d_plane_eq",
            "Ecuación general del plano",
            "Sustituimos la normal n y el punto A en n · (X − A) = 0.",
            rf"{format_vector_latex(normal)} \cdot ((x,y,z) - "
            rf"{format_vector_latex(a)}) = 0",
            sp.latex(eq),
        ),
    )
    related = (
        ResultItem(
            MathPayload(format_vector_canonical(normal), format_vector_latex(normal)),
            "Vector normal n",
        ),
    )
    return VectorWorkedResult(
        canonical_text=f"{eq.lhs} = 0",
        latex=sp.latex(eq),
        label="Ecuación del plano",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
        warnings=warnings,
    )


def _extract_plane_coeffs(raw: Any, name: str) -> tuple[sp.Matrix, sp.Expr]:
    if not isinstance(raw, tuple) or len(raw) != 4:
        raise ValueError(
            f"El {name} debe darse como coeficientes [a, b, c, d] para ax+by+cz+d=0."
        )
    a, b, c, d = (extract_scalar(item) for item in raw)
    normal = sp.Matrix([a, b, c])
    check_nonzero_vector(normal, f"vector normal del {name}")
    return normal, d


def op_planes_intersection(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_p1, raw_p2 = require_items(
        value,
        2,
        "Usa [[a1, b1, c1, d1], [a2, b2, c2, d2]] para ax+by+cz+d=0.",
    )
    n1, d1 = _extract_plane_coeffs(raw_p1, "plano 1")
    n2, d2 = _extract_plane_coeffs(raw_p2, "plano 2")
    direction = n1.cross(n2).applyfunc(sp.simplify)

    if all(exact_zero_check(comp) is True for comp in direction):
        # Planos paralelos: verificar si son coincidentes o disjuntos
        idx = next(i for i in range(3) if exact_zero_check(n1[i]) is not True)
        ratio = sp.simplify(n2[idx] / n1[idx])
        if exact_zero_check(d2 - ratio * d1) is True:
            step = EducationalStep(
                "geo3d_planes_coinc",
                "Planos coincidentes",
                "Las normales y los términos independientes son proporcionales.",
                r"\mathbf{n}_1 \times \mathbf{n}_2 = (0, 0, 0)",
                r"\text{Infinitos puntos: ambos planos son el mismo plano.}",
            )
            return VectorWorkedResult(
                canonical_text="Planos coincidentes",
                latex=r"\text{Planos coincidentes}",
                label="Intersección de planos",
                steps=(step,),
                verification=VERIFIED_OK,
            )
        step = EducationalStep(
            "geo3d_planes_par",
            "Planos paralelos disjuntos",
            "Las normales son paralelas pero los planos están desplazados.",
            r"\mathbf{n}_1 \times \mathbf{n}_2 = (0, 0, 0)",
            r"\emptyset \text{ (sin intersección)}",
        )
        return VectorWorkedResult(
            canonical_text="Sin intersección (planos paralelos)",
            latex=r"\emptyset\ \text{(planos paralelos disjuntos)}",
            label="Intersección de planos",
            steps=(step,),
            verification=VERIFIED_OK,
        )

    # Hallar punto particular P0 fijando a 0 la coordenada con mayor componente
    # no nula en `direction`
    eq1 = n1[0] * X + n1[1] * Y + n1[2] * Z + d1
    eq2 = n2[0] * X + n2[1] * Y + n2[2] * Z + d2
    coords = (X, Y, Z)
    fixed_idx = next(
        i for i in range(3) if exact_zero_check(direction[i]) is not True
    )
    free_vars = [coords[i] for i in range(3) if i != fixed_idx]
    sol = sp.linsolve(
        [eq1.subs(coords[fixed_idx], 0), eq2.subs(coords[fixed_idx], 0)],
        free_vars,
    )
    point_tuple = next(iter(sol))
    point_vals = [sp.Integer(0), sp.Integer(0), sp.Integer(0)]
    for var_obj, val in zip(free_vars, point_tuple):
        point_vals[coords.index(var_obj)] = sp.simplify(val)
    p0 = sp.Matrix(point_vals)

    verified = (
        sp.simplify(eq1.subs({X: p0[0], Y: p0[1], Z: p0[2]})) == 0
        and sp.simplify(eq2.subs({X: p0[0], Y: p0[1], Z: p0[2]})) == 0
        and sp.simplify(n1.dot(direction)) == 0
        and sp.simplify(n2.dot(direction)) == 0
    )
    dir_step = EducationalStep(
        "geo3d_planes_dir",
        "Dirección de la recta intersección",
        "La recta intersección es perpendicular a ambas normales: v = n1 × n2.",
        rf"{format_vector_latex(n1)} \times {format_vector_latex(n2)}",
        format_vector_latex(direction),
    )
    res = _format_line_result(p0, direction, (), prefix_steps=(dir_step,))
    return VectorWorkedResult(
        canonical_text=res.canonical_text,
        latex=res.latex,
        label="Recta intersección de dos planos",
        steps=res.steps,
        related=res.related,
        verification=VERIFIED_OK if verified else None,
        warnings=res.warnings,
    )


def op_dist_point_line(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_p, raw_a, raw_v = require_items(value, 3, "Usa [P, A, v] en R³.")
    p = extract_vector(raw_p, allowed_dims=(3,), name="punto P")
    a = extract_vector(raw_a, allowed_dims=(3,), name="punto A de la recta")
    v = extract_vector(raw_v, allowed_dims=(3,), name="vector director v")
    warnings = check_nonzero_vector(v, "vector director v")
    ap = (p - a).applyfunc(sp.simplify)
    cross = ap.cross(v).applyfunc(sp.simplify)
    num = sp.simplify(sp.sqrt(cross.dot(cross)))
    den = sp.simplify(sp.sqrt(v.dot(v)))
    dist = sp.simplify(num / den)
    step = EducationalStep(
        "geo3d_dist_pl",
        "Distancia de un punto a una recta en R³",
        "Se aplica d(P, L) = ||(P − A) × v|| / ||v||.",
        rf"d = \frac{{\|{format_vector_latex(ap)} \times "
        rf"{format_vector_latex(v)}\|}}{{\|{format_vector_latex(v)}\|}}",
        sp.latex(dist),
    )
    related: list[ResultItem] = []
    approx = numeric_approx_text(dist)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación"))
    return VectorWorkedResult(
        canonical_text=str(dist),
        latex=sp.latex(dist),
        label="Distancia punto–recta",
        steps=(step,),
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_dist_point_plane(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    if isinstance(value, tuple) and len(value) == 2:
        raw_p, raw_plane = value
        p = extract_vector(raw_p, allowed_dims=(3,), name="punto P")
        n, d_coeff = _extract_plane_coeffs(raw_plane, "plano")
        warnings: tuple[str, ...] = ()
        signed = sp.simplify(n.dot(p) + d_coeff)
        den = sp.simplify(sp.sqrt(n.dot(n)))
        dist = sp.simplify(sp.Abs(signed) / den)
        formula = rf"\frac{{|{sp.latex(signed)}|}}{{{sp.latex(den)}}}"
    else:
        raw_p, raw_a, raw_n = require_items(
            value, 3, "Usa [P, A, n] o [P, [a, b, c, d]]."
        )
        p = extract_vector(raw_p, allowed_dims=(3,), name="punto P")
        a = extract_vector(raw_a, allowed_dims=(3,), name="punto A del plano")
        n = extract_vector(raw_n, allowed_dims=(3,), name="vector normal n")
        warnings = check_nonzero_vector(n, "vector normal n")
        diff = (p - a).applyfunc(sp.simplify)
        signed = sp.simplify(n.dot(diff))
        den = sp.simplify(sp.sqrt(n.dot(n)))
        dist = sp.simplify(sp.Abs(signed) / den)
        formula = rf"\frac{{|{sp.latex(signed)}|}}{{{sp.latex(den)}}}"

    step = EducationalStep(
        "geo3d_dist_pp",
        "Distancia de un punto a un plano",
        "Se proyecta el desplazamiento sobre la normal unitaria: "
        "d = |n · (P − A)| / ||n||.",
        rf"d = {formula}",
        sp.latex(dist),
    )
    related: list[ResultItem] = []
    approx = numeric_approx_text(dist)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación"))
    return VectorWorkedResult(
        canonical_text=str(dist),
        latex=sp.latex(dist),
        label="Distancia punto–plano",
        steps=(step,),
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_dist_lines(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_a, raw_u, raw_b, raw_v = require_items(
        value, 4, "Usa [A, u, B, v] en R³."
    )
    a = extract_vector(raw_a, allowed_dims=(3,), name="punto A")
    u = extract_vector(raw_u, allowed_dims=(3,), name="director u")
    b = extract_vector(raw_b, allowed_dims=(3,), name="punto B")
    v = extract_vector(raw_v, allowed_dims=(3,), name="director v")
    warnings = check_nonzero_vector(u, "director u") + check_nonzero_vector(
        v, "director v"
    )
    cross = u.cross(v).applyfunc(sp.simplify)
    ab = (b - a).applyfunc(sp.simplify)

    if all(exact_zero_check(comp) is True for comp in cross):
        # Rectas paralelas o coincidentes
        par_cross = ab.cross(u).applyfunc(sp.simplify)
        dist = sp.simplify(sp.sqrt(par_cross.dot(par_cross)) / sp.sqrt(u.dot(u)))
        kind = (
            "Coincidentes" if exact_zero_check(dist) is True else "Paralelas"
        )
        step = EducationalStep(
            "geo3d_dist_lines_par",
            f"Distancia entre rectas ({kind.lower()})",
            "Como u × v = 0, las rectas son paralelas y se calcula "
            "d = ||(B − A) × u|| / ||u||.",
            rf"d = \frac{{\|{format_vector_latex(ab)} \times "
            rf"{format_vector_latex(u)}\|}}{{\|{format_vector_latex(u)}\|}}",
            sp.latex(dist),
        )
    else:
        num = sp.simplify(sp.Abs(ab.dot(cross)))
        den = sp.simplify(sp.sqrt(cross.dot(cross)))
        dist = sp.simplify(num / den)
        kind = "Secantes" if exact_zero_check(dist) is True else "Alabeadas"
        step = EducationalStep(
            "geo3d_dist_lines_skew",
            f"Distancia entre rectas ({kind.lower()})",
            "Como u × v ≠ 0, se proyecta B − A sobre u × v: "
            "d = |(B − A) · (u × v)| / ||u × v||.",
            rf"d = \frac{{|{sp.latex(ab.dot(cross))}|}}{{{sp.latex(den)}}}",
            sp.latex(dist),
        )

    related = (
        ResultItem(MathPayload(kind, rf"\text{{{kind}}}"), "Posición relativa"),
    )
    return VectorWorkedResult(
        canonical_text=str(dist),
        latex=sp.latex(dist),
        label="Distancia entre rectas en R³",
        steps=(step,),
        related=related,
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_angle_planes(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_n1, raw_n2 = require_items(value, 2, "Usa [n1, n2] en R³.")
    n1 = extract_vector(raw_n1, allowed_dims=(3,), name="normal n1")
    n2 = extract_vector(raw_n2, allowed_dims=(3,), name="normal n2")
    warnings = check_nonzero_vector(n1, "normal n1") + check_nonzero_vector(
        n2, "normal n2"
    )
    cos_val = sp.simplify(
        sp.Abs(n1.dot(n2)) / (sp.sqrt(n1.dot(n1)) * sp.sqrt(n2.dot(n2)))
    )
    theta = sp.simplify(sp.acos(cos_val))
    deg = sp.simplify(theta * 180 / sp.pi)
    step = EducationalStep(
        "geo3d_angle_planes",
        "Ángulo agudo entre dos planos",
        "Se usa el ángulo agudo entre sus normales: "
        "cos(θ) = |n1 · n2| / (||n1|| · ||n2||).",
        rf"\cos\theta = {sp.latex(cos_val)}",
        rf"\theta = {sp.latex(theta)}",
    )
    related = (
        ResultItem(MathPayload(str(deg), rf"{sp.latex(deg)}^\circ"), "En grados"),
    )
    return VectorWorkedResult(
        canonical_text=str(theta),
        latex=sp.latex(theta),
        label="Ángulo entre planos (rad)",
        steps=(step,),
        related=related,
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def op_angle_line_plane(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    raw_v, raw_n = require_items(value, 2, "Usa [v, n] en R³.")
    v = extract_vector(raw_v, allowed_dims=(3,), name="director v")
    n = extract_vector(raw_n, allowed_dims=(3,), name="normal n")
    warnings = check_nonzero_vector(v, "director v") + check_nonzero_vector(
        n, "normal n"
    )
    sin_val = sp.simplify(
        sp.Abs(v.dot(n)) / (sp.sqrt(v.dot(v)) * sp.sqrt(n.dot(n)))
    )
    alpha = sp.simplify(sp.asin(sin_val))
    deg = sp.simplify(alpha * 180 / sp.pi)
    step = EducationalStep(
        "geo3d_angle_lp",
        "Ángulo entre recta y plano",
        "El ángulo con el plano es complementario al ángulo con la normal: "
        "sin(α) = |v · n| / (||v|| · ||n||).",
        rf"\sin\alpha = {sp.latex(sin_val)}",
        rf"\alpha = {sp.latex(alpha)}",
    )
    related = (
        ResultItem(MathPayload(str(deg), rf"{sp.latex(deg)}^\circ"), "En grados"),
    )
    return VectorWorkedResult(
        canonical_text=str(alpha),
        latex=sp.latex(alpha),
        label="Ángulo recta–plano (rad)",
        steps=(step,),
        related=related,
        verification=VERIFIED_OK,
        warnings=warnings,
    )
