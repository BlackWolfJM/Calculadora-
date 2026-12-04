"""Clasificación de cónicas 2D, superficies cuádricas 3D y trazas (VEC-06).

Utiliza la forma cuadrática X^T A X + b^T X + c = 0 con diagonalización
ortogonal exacta de la matriz simétrica A y completación de cuadrados.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_scalar,
    format_vector_canonical,
    format_vector_latex,
)
from src.domain.responses import MathPayload, ResultItem
from src.domain.steps import EducationalStep

X, Y, Z = sp.symbols("x y z", real=True)
U, V, W = sp.symbols("u v w", real=True)
K_SYM = sp.Symbol("k", real=True)
VERIFIED_OK = "Verificado matemáticamente con éxito."


@dataclass(frozen=True)
class _QuadraticForm:
    eq: sp.Eq
    residual: sp.Expr
    A: sp.Matrix
    b: sp.Matrix
    c: sp.Expr
    variables: tuple[sp.Symbol, ...]


@dataclass(frozen=True)
class _ConicClassification:
    name: str
    canonical_eq: sp.Eq
    canonical_text: str
    canonical_latex: str
    center_or_vertex: sp.Matrix | None
    center_label: str
    axes_summary: str
    rotated: bool
    rotation_angle: sp.Expr | None
    eigenvalues: tuple[sp.Expr, sp.Expr]
    Q: sp.Matrix
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _QuadricClassification:
    name: str
    canonical_eq: sp.Eq
    canonical_text: str
    canonical_latex: str
    center_or_vertex: sp.Matrix | None
    center_label: str
    axes_summary: str
    rotated: bool
    eigenvalues: tuple[sp.Expr, sp.Expr, sp.Expr]
    Q: sp.Matrix
    warnings: tuple[str, ...] = ()


def _sign_of(expr: sp.Expr) -> int:
    """Signo real fiable: -1, 0 o +1 para expresiones reales sin variables."""
    zero_state = exact_zero_check(expr)
    if zero_state is True:
        return 0
    simplified = sp.simplify(expr)
    try:
        val = complex(simplified.evalf(30))
        if abs(val.imag) < 1e-10 and math.isfinite(val.real):
            if abs(val.real) < 1e-11:
                return 0
            return 1 if val.real > 0 else -1
    except Exception:
        pass
    if simplified.is_positive is True:
        return 1
    if simplified.is_negative is True:
        return -1
    raise ValueError(f"No se pudo determinar el signo real de {simplified}.")


def _equal_expr(a: sp.Expr, b: sp.Expr) -> bool:
    return _sign_of(sp.simplify(a - b)) == 0


def _unwrap_single(value: Any) -> Any:
    if isinstance(value, tuple) and len(value) == 1:
        return value[0]
    return value


def _extract_eq_preserved(value: Any) -> sp.Eq:
    """Extrae una ecuación preservando Eq(..., evaluate=False)."""
    if isinstance(value, sp.Equality):
        return _make_eq(extract_scalar(value.lhs), extract_scalar(value.rhs))
    if isinstance(value, sp.Expr):
        return _make_eq(extract_scalar(value), sp.Integer(0))
    raise ValueError(
        "Se esperaba una ecuación con '=' (por ejemplo, x^2 + y^2 = 1)."
    )


def _extract_quadratic_form(
    value: Any,
    vars_tuple: tuple[sp.Symbol, ...],
    *,
    kind_label: str,
) -> _QuadraticForm:
    raw = _unwrap_single(value)
    eq = _extract_eq_preserved(raw)
    residual = sp.expand(eq.lhs - eq.rhs)

    allowed = {v.name for v in vars_tuple}
    extra = {s.name for s in residual.free_symbols} - allowed
    if extra:
        names = ", ".join(sorted(extra))
        hint = (
            " Para superficies en (x, y, z) usa classify_quadric."
            if len(vars_tuple) == 2 and "z" in extra
            else ""
        )
        raise ValueError(
            f"Variables no permitidas para {kind_label}: {names}.{hint}"
        )

    try:
        poly = sp.Poly(residual, *vars_tuple)
    except sp.PolynomialError as exc:
        raise ValueError(
            f"La ecuación de {kind_label} debe ser polinómica de grado 2."
        ) from exc

    for coeff in poly.coeffs():
        if coeff.free_symbols:
            raise ValueError(
                f"La ecuación contiene términos no polinómicos no válidos "
                f"para {kind_label}."
            )
        if coeff.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
            raise ValueError("Todos los coeficientes deben ser reales finitos.")

    if sp.simplify(poly.as_expr() - residual) != 0:
        raise ValueError(
            f"La ecuación de {kind_label} debe ser polinómica de grado 2."
        )

    deg = poly.total_degree()
    if deg != 2:
        raise ValueError(
            f"Se requiere una ecuación polinómica de grado 2 para {kind_label} "
            f"(grado encontrado: {deg})."
        )

    n = len(vars_tuple)
    A = sp.zeros(n, n)
    b = sp.zeros(n, 1)

    for i in range(n):
        monom_sq = [0] * n
        monom_sq[i] = 2
        A[i, i] = sp.simplify(poly.nth(*monom_sq))

        monom_lin = [0] * n
        monom_lin[i] = 1
        b[i, 0] = sp.simplify(poly.nth(*monom_lin))

        for j in range(i + 1, n):
            monom_mix = [0] * n
            monom_mix[i] = 1
            monom_mix[j] = 1
            half_ij = sp.simplify(poly.nth(*monom_mix) / sp.Integer(2))
            A[i, j] = half_ij
            A[j, i] = half_ij

    c = sp.simplify(poly.nth(*([0] * n)))
    return _QuadraticForm(
        eq=eq,
        residual=residual,
        A=A,
        b=b,
        c=c,
        variables=vars_tuple,
    )


def _is_diagonal(A: sp.Matrix) -> bool:
    n = A.rows
    return all(
        _sign_of(A[i, j]) == 0
        for i in range(n)
        for j in range(n)
        if i != j
    )


def _orthogonal_diagonalize_2d(
    A: sp.Matrix,
) -> tuple[list[sp.Expr], sp.Matrix, bool, sp.Expr | None]:
    if _is_diagonal(A):
        return [sp.simplify(A[0, 0]), sp.simplify(A[1, 1])], sp.eye(2), False, None

    a11, a12, a22 = A[0, 0], A[0, 1], A[1, 1]
    tr = sp.simplify(a11 + a22)
    diff = sp.simplify(a11 - a22)
    disc = sp.simplify(sp.sqrt(sp.simplify(diff**2 + 4 * a12**2)))
    lam1 = sp.simplify((tr + disc) / 2)
    lam2 = sp.simplify((tr - disc) / 2)

    v1 = sp.Matrix([a12, sp.simplify(lam1 - a11)])
    n1 = sp.simplify(sp.sqrt(v1.dot(v1)))
    q1 = (v1 / n1).applyfunc(sp.simplify)
    q2 = sp.Matrix([-q1[1], q1[0]]).applyfunc(sp.simplify)
    Q = sp.Matrix.hstack(q1, q2)

    if _sign_of(diff) == 0:
        theta = sp.pi / 4 if _sign_of(a12) > 0 else -sp.pi / 4
    else:
        theta = sp.simplify(sp.atan2(2 * a12, diff) / 2)
    return [lam1, lam2], Q, True, theta


def _orthogonal_diagonalize_3d(
    A: sp.Matrix,
) -> tuple[list[sp.Expr], sp.Matrix, bool, tuple[str, ...]]:
    if _is_diagonal(A):
        return (
            [sp.simplify(A[0, 0]), sp.simplify(A[1, 1]), sp.simplify(A[2, 2])],
            sp.eye(3),
            False,
            (),
        )

    try:
        eigenvects = A.eigenvects()
        has_rootof = any(
            val.has(sp.CRootOf, sp.I) for val, _, _ in eigenvects
        )
        if not has_rootof:
            vals: list[sp.Expr] = []
            cols: list[sp.Matrix] = []
            for val, mult, basis in eigenvects:
                ortho_basis = sp.Matrix.orthogonalize(*basis, normalize=True)
                if len(ortho_basis) != mult:
                    raise ValueError("Diagonalización incompleta.")
                for col in ortho_basis:
                    vals.append(sp.simplify(val))
                    cols.append(col.applyfunc(sp.simplify))
            if len(vals) == 3:
                Q = sp.Matrix.hstack(*cols)
                if _sign_of(Q.det()) < 0:
                    cols[2] = -cols[2]
                    Q = sp.Matrix.hstack(*cols)
                return vals, Q, True, ()
    except Exception:
        pass

    # Respaldo numérico ortogonal (np.linalg.eigh) para cúbicas irreducibles
    a_num = np.array([[float(A[i, j].evalf(20)) for j in range(3)] for i in range(3)])
    w_num, q_num = np.linalg.eigh(a_num)
    if float(np.linalg.det(q_num)) < 0:
        q_num[:, 2] *= -1.0
    vals_f = [
        sp.Integer(0)
        if abs(float(w)) < 1e-11
        else sp.nsimplify(float(w), tolerance=1e-9)
        for w in w_num
    ]
    Q_f = sp.Matrix(
        [[sp.Float(float(q_num[i, j]), 8) for j in range(3)] for i in range(3)]
    )
    warn = (
        "Los valores propios cúbicos se obtuvieron mediante diagonalización "
        "ortogonal numérica de alta precisión.",
    )
    return vals_f, Q_f, True, warn


def _shifted_var(sym: sp.Symbol, shift: sp.Expr) -> sp.Expr:
    if _sign_of(shift) == 0:
        return sym
    return sym - shift


def _make_eq(lhs: sp.Expr, rhs: sp.Expr) -> sp.Eq:
    return sp.Eq(lhs, rhs, evaluate=False)


def _format_eq_canonical(eq: sp.Eq) -> str:
    return f"{eq.lhs} = {eq.rhs}"


def _classify_conic_form(qf: _QuadraticForm) -> _ConicClassification:
    lams, Q, rotated, theta = _orthogonal_diagonalize_2d(qf.A)
    b_rot = (Q.T * qf.b).applyfunc(sp.simplify)
    coords = (U, V) if rotated else qf.variables

    s0, s1 = _sign_of(lams[0]), _sign_of(lams[1])

    # Caso 1: ambos autovalores no nulos (cónica central)
    if s0 != 0 and s1 != 0:
        sh0 = sp.simplify(-b_rot[0] / (2 * lams[0]))
        sh1 = sp.simplify(-b_rot[1] / (2 * lams[1]))
        d = sp.simplify(
            qf.c - b_rot[0] ** 2 / (4 * lams[0]) - b_rot[1] ** 2 / (4 * lams[1])
        )
        center = (Q * sp.Matrix([sh0, sh1])).applyfunc(sp.simplify)

        u0 = _shifted_var(coords[0], sh0)
        u1 = _shifted_var(coords[1], sh1)

        if s0 * s1 > 0:
            # Mismo signo -> normalizamos a positivos
            l0, l1, r = (
                (sp.simplify(-lams[0]), sp.simplify(-lams[1]), sp.simplify(d))
                if s0 < 0
                else (lams[0], lams[1], sp.simplify(-d))
            )
            sr = _sign_of(r)
            if sr > 0:
                a_sq = sp.simplify(r / l0)
                b_sq = sp.simplify(r / l1)
                a_len = sp.simplify(sp.sqrt(a_sq))
                b_len = sp.simplify(sp.sqrt(b_sq))
                if _equal_expr(l0, l1):
                    canon = _make_eq(u0**2 + u1**2, a_sq)
                    return _ConicClassification(
                        name="Circunferencia",
                        canonical_eq=canon,
                        canonical_text=_format_eq_canonical(canon),
                        canonical_latex=sp.latex(canon),
                        center_or_vertex=center,
                        center_label="Centro",
                        axes_summary=f"Radio R = {a_len}",
                        rotated=rotated,
                        rotation_angle=theta,
                        eigenvalues=(lams[0], lams[1]),
                        Q=Q,
                    )
                canon = _make_eq(u0**2 / a_sq + u1**2 / b_sq, sp.Integer(1))
                return _ConicClassification(
                    name="Elipse",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=center,
                    center_label="Centro",
                    axes_summary=f"Semiejes a = {a_len}, b = {b_len}",
                    rotated=rotated,
                    rotation_angle=theta,
                    eigenvalues=(lams[0], lams[1]),
                    Q=Q,
                )
            if sr == 0:
                canon = _make_eq(l0 * u0**2 + l1 * u1**2, sp.Integer(0))
                return _ConicClassification(
                    name="Cónica degenerada: punto único",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=center,
                    center_label="Punto único",
                    axes_summary="Sin ejes reales (solo un punto)",
                    rotated=rotated,
                    rotation_angle=theta,
                    eigenvalues=(lams[0], lams[1]),
                    Q=Q,
                )
            canon = _make_eq(l0 * u0**2 + l1 * u1**2, r)
            return _ConicClassification(
                name="Cónica degenerada: conjunto vacío real",
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=None,
                center_label="Centro",
                axes_summary="Sin puntos reales (elipse imaginaria)",
                rotated=rotated,
                rotation_angle=theta,
                eigenvalues=(lams[0], lams[1]),
                Q=Q,
                warnings=("La ecuación no tiene soluciones reales en R².",),
            )

        # Signos opuestos -> hipérbola o par de rectas secantes
        sd = _sign_of(d)
        if sd == 0:
            l0, l1 = (lams[0], lams[1]) if s0 > 0 else (-lams[0], -lams[1])
            canon = sp.Eq(l0 * u0**2 + l1 * u1**2, sp.Integer(0))
            return _ConicClassification(
                name="Cónica degenerada: par de rectas secantes",
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=center,
                center_label="Punto de intersección",
                axes_summary="Dos rectas reales que se cortan en el centro",
                rotated=rotated,
                rotation_angle=theta,
                eigenvalues=(lams[0], lams[1]),
                Q=Q,
            )

        # Dividimos entre -d para obtener +u_p^2/a^2 - u_n^2/b^2 = 1
        mu0 = sp.simplify(-lams[0] / d)
        mu1 = sp.simplify(-lams[1] / d)
        if _sign_of(mu0) > 0:
            a_sq = sp.simplify(1 / mu0)
            b_sq = sp.simplify(-1 / mu1)
            canon = _make_eq(u0**2 / a_sq - u1**2 / b_sq, sp.Integer(1))
            axis_txt = f"Eje transverso en {coords[0].name}"
        else:
            a_sq = sp.simplify(1 / mu1)
            b_sq = sp.simplify(-1 / mu0)
            canon = _make_eq(u1**2 / a_sq - u0**2 / b_sq, sp.Integer(1))
            axis_txt = f"Eje transverso en {coords[1].name}"
        a_len = sp.simplify(sp.sqrt(a_sq))
        b_len = sp.simplify(sp.sqrt(b_sq))
        return _ConicClassification(
            name="Hipérbola",
            canonical_eq=canon,
            canonical_text=_format_eq_canonical(canon),
            canonical_latex=sp.latex(canon),
            center_or_vertex=center,
            center_label="Centro",
            axes_summary=f"{axis_txt}; semiejes a = {a_len}, b = {b_len}",
            rotated=rotated,
            rotation_angle=theta,
            eigenvalues=(lams[0], lams[1]),
            Q=Q,
        )

    # Caso 2: exactamente un autovalor nulo (parábola o rectas paralelas)
    nz = 0 if s0 != 0 else 1
    zr = 1 - nz
    lam = lams[nz]
    sh_nz = sp.simplify(-b_rot[nz] / (2 * lam))
    d = sp.simplify(qf.c - b_rot[nz] ** 2 / (4 * lam))
    b_zr = b_rot[zr]
    u_nz = _shifted_var(coords[nz], sh_nz)

    if _sign_of(b_zr) != 0:
        sh_zr = sp.simplify(-d / b_zr)
        v_rot = sp.zeros(2, 1)
        v_rot[nz, 0] = sh_nz
        v_rot[zr, 0] = sh_zr
        vertex = (Q * v_rot).applyfunc(sp.simplify)
        u_zr = _shifted_var(coords[zr], sh_zr)
        coeff_p = sp.simplify(-b_zr / lam)
        canon = _make_eq(u_nz**2, sp.simplify(coeff_p * u_zr))
        return _ConicClassification(
            name="Parábola",
            canonical_eq=canon,
            canonical_text=_format_eq_canonical(canon),
            canonical_latex=sp.latex(canon),
            center_or_vertex=vertex,
            center_label="Vértice",
            axes_summary=(
                f"Eje de simetría paralelo a {coords[zr].name}; 4p = {coeff_p}"
            ),
            rotated=rotated,
            rotation_angle=theta,
            eigenvalues=(lams[0], lams[1]),
            Q=Q,
        )

    rhs = sp.simplify(-d / lam)
    srhs = _sign_of(rhs)
    canon = _make_eq(u_nz**2, rhs)
    if srhs > 0:
        name = "Cónica degenerada: par de rectas paralelas"
        axes_txt = f"Dos rectas paralelas ({u_nz} = ±{sp.simplify(sp.sqrt(rhs))})"
        warns: tuple[str, ...] = ()
    elif srhs == 0:
        name = "Cónica degenerada: recta doble"
        axes_txt = f"Recta única ({u_nz} = 0)"
        warns = ()
    else:
        name = "Cónica degenerada: conjunto vacío real"
        axes_txt = "Sin puntos reales"
        warns = ("La ecuación no tiene soluciones reales en R².",)
    return _ConicClassification(
        name=name,
        canonical_eq=canon,
        canonical_text=_format_eq_canonical(canon),
        canonical_latex=sp.latex(canon),
        center_or_vertex=None,
        center_label="Vértice",
        axes_summary=axes_txt,
        rotated=rotated,
        rotation_angle=theta,
        eigenvalues=(lams[0], lams[1]),
        Q=Q,
        warnings=warns,
    )


def _classify_quadric_form(qf: _QuadraticForm) -> _QuadricClassification:
    lams, Q, rotated, diag_warns = _orthogonal_diagonalize_3d(qf.A)
    b_rot = (Q.T * qf.b).applyfunc(sp.simplify)
    coords = (U, V, W) if rotated else qf.variables

    signs = [_sign_of(val) for val in lams]
    nz_idx = [i for i in range(3) if signs[i] != 0]
    zr_idx = [i for i in range(3) if signs[i] == 0]
    rank = len(nz_idx)

    shifts = [sp.Integer(0), sp.Integer(0), sp.Integer(0)]
    d = qf.c
    for i in nz_idx:
        shifts[i] = sp.simplify(-b_rot[i] / (2 * lams[i]))
        d = sp.simplify(d - b_rot[i] ** 2 / (4 * lams[i]))

    u_vars = [_shifted_var(coords[i], shifts[i]) for i in range(3)]
    eig_tuple = (lams[0], lams[1], lams[2])

    # === RANGO 3: Cuádricas centrales ===
    if rank == 3:
        center = (Q * sp.Matrix(shifts)).applyfunc(sp.simplify)
        sd = _sign_of(d)
        if sd != 0:
            mus = [sp.simplify(-lams[i] / d) for i in range(3)]
            mu_signs = [_sign_of(m) for m in mus]
            pos = [i for i in range(3) if mu_signs[i] > 0]
            neg = [i for i in range(3) if mu_signs[i] < 0]

            if len(pos) == 3:
                semis = [sp.simplify(sp.sqrt(1 / mus[i])) for i in range(3)]
                if _equal_expr(mus[0], mus[1]) and _equal_expr(mus[1], mus[2]):
                    r_sq = sp.simplify(1 / mus[0])
                    canon = _make_eq(
                        u_vars[0] ** 2 + u_vars[1] ** 2 + u_vars[2] ** 2, r_sq
                    )
                    return _QuadricClassification(
                        name="Esfera",
                        canonical_eq=canon,
                        canonical_text=_format_eq_canonical(canon),
                        canonical_latex=sp.latex(canon),
                        center_or_vertex=center,
                        center_label="Centro",
                        axes_summary=f"Radio R = {semis[0]}",
                        rotated=rotated,
                        eigenvalues=eig_tuple,
                        Q=Q,
                        warnings=diag_warns,
                    )
                lhs = sum(u_vars[i] ** 2 / sp.simplify(1 / mus[i]) for i in range(3))
                canon = _make_eq(lhs, sp.Integer(1))
                return _QuadricClassification(
                    name="Elipsoide",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=center,
                    center_label="Centro",
                    axes_summary=(
                        f"Semiejes a = {semis[0]}, b = {semis[1]}, c = {semis[2]}"
                    ),
                    rotated=rotated,
                    eigenvalues=eig_tuple,
                    Q=Q,
                    warnings=diag_warns,
                )

            if len(pos) == 2 and len(neg) == 1:
                ax = neg[0]
                lhs = (
                    u_vars[pos[0]] ** 2 / sp.simplify(1 / mus[pos[0]])
                    + u_vars[pos[1]] ** 2 / sp.simplify(1 / mus[pos[1]])
                    - u_vars[ax] ** 2 / sp.simplify(-1 / mus[ax])
                )
                canon = _make_eq(lhs, sp.Integer(1))
                return _QuadricClassification(
                    name="Hiperboloide de una hoja",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=center,
                    center_label="Centro",
                    axes_summary=f"Eje de simetría paralelo a {coords[ax].name}",
                    rotated=rotated,
                    eigenvalues=eig_tuple,
                    Q=Q,
                    warnings=diag_warns,
                )

            if len(pos) == 1 and len(neg) == 2:
                ax = pos[0]
                lhs = (
                    u_vars[ax] ** 2 / sp.simplify(1 / mus[ax])
                    - u_vars[neg[0]] ** 2 / sp.simplify(-1 / mus[neg[0]])
                    - u_vars[neg[1]] ** 2 / sp.simplify(-1 / mus[neg[1]])
                )
                canon = _make_eq(lhs, sp.Integer(1))
                return _QuadricClassification(
                    name="Hiperboloide de dos hojas",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=center,
                    center_label="Centro",
                    axes_summary=f"Eje de simetría paralelo a {coords[ax].name}",
                    rotated=rotated,
                    eigenvalues=eig_tuple,
                    Q=Q,
                    warnings=diag_warns,
                )

            # 0 positivos, 3 negativos -> conjunto vacío real
            lhs = sum(sp.simplify(-mus[i]) * u_vars[i] ** 2 for i in range(3))
            canon = _make_eq(lhs, sp.Integer(-1))
            return _QuadricClassification(
                name="Cuádrica degenerada: conjunto vacío real",
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=None,
                center_label="Centro",
                axes_summary="Sin puntos reales (elipsoide imaginario)",
                rotated=rotated,
                eigenvalues=eig_tuple,
                Q=Q,
                warnings=(
                    *diag_warns,
                    "La ecuación no tiene soluciones reales en R³.",
                ),
            )

        # d == 0: cono o punto único
        pos = [i for i in range(3) if signs[i] > 0]
        neg = [i for i in range(3) if signs[i] < 0]
        if len(pos) == 3 or len(neg) == 3:
            factor = sp.Integer(1) if len(pos) == 3 else sp.Integer(-1)
            lhs = sum(sp.simplify(factor * lams[i]) * u_vars[i] ** 2 for i in range(3))
            canon = _make_eq(lhs, sp.Integer(0))
            return _QuadricClassification(
                name="Cuádrica degenerada: punto único",
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=center,
                center_label="Punto único",
                axes_summary="Un único punto real en R³",
                rotated=rotated,
                eigenvalues=eig_tuple,
                Q=Q,
                warnings=diag_warns,
            )

        # Cono elíptico o circular (2 de un signo y 1 del opuesto)
        same_pair, single_ax = (pos, neg[0]) if len(pos) == 2 else (neg, pos[0])
        c0 = sp.simplify(sp.Abs(lams[same_pair[0]]))
        c1 = sp.simplify(sp.Abs(lams[same_pair[1]]))
        c_ax = sp.simplify(sp.Abs(lams[single_ax]))
        canon = _make_eq(
            sp.simplify(c0 / c_ax) * u_vars[same_pair[0]] ** 2
            + sp.simplify(c1 / c_ax) * u_vars[same_pair[1]] ** 2,
            u_vars[single_ax] ** 2,
        )
        cone_name = "Cono circular" if _equal_expr(c0, c1) else "Cono elíptico"
        return _QuadricClassification(
            name=cone_name,
            canonical_eq=canon,
            canonical_text=_format_eq_canonical(canon),
            canonical_latex=sp.latex(canon),
            center_or_vertex=center,
            center_label="Vértice",
            axes_summary=f"Eje del cono paralelo a {coords[single_ax].name}",
            rotated=rotated,
            eigenvalues=eig_tuple,
            Q=Q,
            warnings=diag_warns,
        )

    # === RANGO 2: Paraboloides o cilindros cuádricos ===
    if rank == 2:
        i0, i1 = nz_idx[0], nz_idx[1]
        k = zr_idx[0]
        l0, l1 = lams[i0], lams[i1]
        bk = b_rot[k]

        if _sign_of(bk) != 0:
            # Paraboloide
            shifts[k] = sp.simplify(-d / bk)
            vertex = (Q * sp.Matrix(shifts)).applyfunc(sp.simplify)
            uk = _shifted_var(coords[k], shifts[k])
            a_coeff = sp.simplify(-l0 / bk)
            b_coeff = sp.simplify(-l1 / bk)
            canon = _make_eq(
                uk,
                sp.simplify(a_coeff * u_vars[i0] ** 2 + b_coeff * u_vars[i1] ** 2),
            )
            if _sign_of(l0) * _sign_of(l1) > 0:
                p_name = (
                    "Paraboloide elíptico (circular)"
                    if _equal_expr(l0, l1)
                    else "Paraboloide elíptico"
                )
            else:
                p_name = "Paraboloide hiperbólico (silla de montar)"
            return _QuadricClassification(
                name=p_name,
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=vertex,
                center_label="Vértice",
                axes_summary=f"Eje principal paralelo a {coords[k].name}",
                rotated=rotated,
                eigenvalues=eig_tuple,
                Q=Q,
                warnings=diag_warns,
            )

        # bk == 0: Cilindro paralelo al eje k (o degenerada)
        if _sign_of(l0) * _sign_of(l1) > 0:
            c0, c1, r = (
                (sp.simplify(-l0), sp.simplify(-l1), sp.simplify(d))
                if _sign_of(l0) < 0
                else (l0, l1, sp.simplify(-d))
            )
            sr = _sign_of(r)
            if sr > 0:
                a_sq = sp.simplify(r / c0)
                b_sq = sp.simplify(r / c1)
                if _equal_expr(c0, c1):
                    canon = _make_eq(u_vars[i0] ** 2 + u_vars[i1] ** 2, a_sq)
                    rad = sp.simplify(sp.sqrt(a_sq))
                    return _QuadricClassification(
                        name="Cilindro circular",
                        canonical_eq=canon,
                        canonical_text=_format_eq_canonical(canon),
                        canonical_latex=sp.latex(canon),
                        center_or_vertex=None,
                        center_label="Eje",
                        axes_summary=(
                            f"Generatrices paralelas al eje {coords[k].name}; "
                            f"radio R = {rad}"
                        ),
                        rotated=rotated,
                        eigenvalues=eig_tuple,
                        Q=Q,
                        warnings=diag_warns,
                    )
                canon = _make_eq(
                    u_vars[i0] ** 2 / a_sq + u_vars[i1] ** 2 / b_sq,
                    sp.Integer(1),
                )
                return _QuadricClassification(
                    name="Cilindro elíptico",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=None,
                    center_label="Eje",
                    axes_summary=(
                        f"Generatrices paralelas al eje {coords[k].name}; "
                        f"semiejes {sp.simplify(sp.sqrt(a_sq))}, "
                        f"{sp.simplify(sp.sqrt(b_sq))}"
                    ),
                    rotated=rotated,
                    eigenvalues=eig_tuple,
                    Q=Q,
                    warnings=diag_warns,
                )
            if sr == 0:
                canon = _make_eq(
                    c0 * u_vars[i0] ** 2 + c1 * u_vars[i1] ** 2, sp.Integer(0)
                )
                return _QuadricClassification(
                    name="Cuádrica degenerada: recta única",
                    canonical_eq=canon,
                    canonical_text=_format_eq_canonical(canon),
                    canonical_latex=sp.latex(canon),
                    center_or_vertex=None,
                    center_label="Eje",
                    axes_summary=f"Recta paralela al eje {coords[k].name}",
                    rotated=rotated,
                    eigenvalues=eig_tuple,
                    Q=Q,
                    warnings=diag_warns,
                )
            canon = _make_eq(c0 * u_vars[i0] ** 2 + c1 * u_vars[i1] ** 2, r)
            return _QuadricClassification(
                name="Cuádrica degenerada: conjunto vacío real",
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=None,
                center_label="Eje",
                axes_summary="Sin puntos reales en R³",
                rotated=rotated,
                eigenvalues=eig_tuple,
                Q=Q,
                warnings=(
                    *diag_warns,
                    "La ecuación no tiene soluciones reales en R³.",
                ),
            )

        # Signos opuestos en cilindro -> cilindro hiperbólico o par de planos secantes
        sd = _sign_of(d)
        if sd == 0:
            c0, c1 = (l0, l1) if _sign_of(l0) > 0 else (-l0, -l1)
            canon = _make_eq(c0 * u_vars[i0] ** 2 + c1 * u_vars[i1] ** 2, sp.Integer(0))
            return _QuadricClassification(
                name="Cuádrica degenerada: par de planos secantes",
                canonical_eq=canon,
                canonical_text=_format_eq_canonical(canon),
                canonical_latex=sp.latex(canon),
                center_or_vertex=None,
                center_label="Arista",
                axes_summary=f"Planos que se cortan en una recta paralela a "
                f"{coords[k].name}",
                rotated=rotated,
                eigenvalues=eig_tuple,
                Q=Q,
                warnings=diag_warns,
            )

        mu0, mu1 = sp.simplify(-l0 / d), sp.simplify(-l1 / d)
        if _sign_of(mu0) > 0:
            canon = _make_eq(
                u_vars[i0] ** 2 / sp.simplify(1 / mu0)
                - u_vars[i1] ** 2 / sp.simplify(-1 / mu1),
                sp.Integer(1),
            )
        else:
            canon = _make_eq(
                u_vars[i1] ** 2 / sp.simplify(1 / mu1)
                - u_vars[i0] ** 2 / sp.simplify(-1 / mu0),
                sp.Integer(1),
            )
        return _QuadricClassification(
            name="Cilindro hiperbólico",
            canonical_eq=canon,
            canonical_text=_format_eq_canonical(canon),
            canonical_latex=sp.latex(canon),
            center_or_vertex=None,
            center_label="Eje",
            axes_summary=f"Generatrices paralelas al eje {coords[k].name}",
            rotated=rotated,
            eigenvalues=eig_tuple,
            Q=Q,
            warnings=diag_warns,
        )

    # === RANGO 1: Cilindro parabólico o planos paralelos ===
    i0 = nz_idx[0]
    j0, j1 = zr_idx[0], zr_idx[1]
    lam = lams[i0]
    bj0, bj1 = b_rot[j0], b_rot[j1]
    beta_sq = sp.simplify(bj0**2 + bj1**2)

    if _sign_of(beta_sq) > 0:
        lin_term = sp.simplify(bj0 * coords[j0] + bj1 * coords[j1] + d)
        canon = _make_eq(u_vars[i0] ** 2, sp.simplify(-lin_term / lam))
        axis_hint = (
            coords[j1].name
            if _sign_of(bj1) == 0
            else (coords[j0].name if _sign_of(bj0) == 0 else "dirección ortogonal")
        )
        return _QuadricClassification(
            name="Cilindro parabólico",
            canonical_eq=canon,
            canonical_text=_format_eq_canonical(canon),
            canonical_latex=sp.latex(canon),
            center_or_vertex=None,
            center_label="Eje",
            axes_summary=f"Generatrices paralelas a {axis_hint}",
            rotated=rotated,
            eigenvalues=eig_tuple,
            Q=Q,
            warnings=diag_warns,
        )

    rhs = sp.simplify(-d / lam)
    srhs = _sign_of(rhs)
    canon = _make_eq(u_vars[i0] ** 2, rhs)
    if srhs > 0:
        name = "Cuádrica degenerada: par de planos paralelos"
        axes_txt = f"Planos {u_vars[i0]} = ±{sp.simplify(sp.sqrt(rhs))}"
        warns = diag_warns
    elif srhs == 0:
        name = "Cuádrica degenerada: plano doble"
        axes_txt = f"Plano único {u_vars[i0]} = 0"
        warns = diag_warns
    else:
        name = "Cuádrica degenerada: conjunto vacío real"
        axes_txt = "Sin puntos reales en R³"
        warns = diag_warns + ("La ecuación no tiene soluciones reales en R³.",)
    return _QuadricClassification(
        name=name,
        canonical_eq=canon,
        canonical_text=_format_eq_canonical(canon),
        canonical_latex=sp.latex(canon),
        center_or_vertex=None,
        center_label="Eje",
        axes_summary=axes_txt,
        rotated=rotated,
        eigenvalues=eig_tuple,
        Q=Q,
        warnings=warns,
    )


def _describe_plane_trace(
    eq: sp.Eq,
    fixed_var: sp.Symbol,
    plane_vars: tuple[sp.Symbol, sp.Symbol],
) -> tuple[str, str]:
    """Evalúa y clasifica la traza sobre el plano coordenado `fixed_var = 0`."""
    lhs_sub = sp.simplify(eq.lhs.subs(fixed_var, 0))
    rhs_sub = sp.simplify(eq.rhs.subs(fixed_var, 0))
    res_sub = sp.expand(lhs_sub - rhs_sub)
    eq_sub = _make_eq(lhs_sub, rhs_sub)

    if _sign_of(res_sub) == 0 if not res_sub.free_symbols else False:
        return "Todo el plano (0 = 0)", r"\text{Todo el plano } (0 = 0)"

    if not res_sub.free_symbols:
        return (
            f"Conjunto vacío ({lhs_sub} = {rhs_sub})",
            rf"\emptyset\;\left({sp.latex(eq_sub)}\right)",
        )

    poly = sp.Poly(res_sub, *plane_vars)
    deg = poly.total_degree()
    if deg == 1:
        return (
            f"Recta: {lhs_sub} = {rhs_sub}",
            rf"\text{{Recta: }}\; {sp.latex(eq_sub)}",
        )
    if deg == 2:
        qf_2d = _extract_quadratic_form(
            eq_sub, plane_vars, kind_label="traza 2D"
        )
        cls_2d = _classify_conic_form(qf_2d)
        return (
            f"{cls_2d.name}: {lhs_sub} = {rhs_sub}",
            rf"\text{{{cls_2d.name}: }}\; {sp.latex(eq_sub)}",
        )
    return f"{lhs_sub} = {rhs_sub}", sp.latex(eq_sub)


def _describe_horizontal_section(eq: sp.Eq) -> tuple[str, str]:
    """Analiza las secciones transversales horizontales z = k."""
    lhs_k = sp.simplify(eq.lhs.subs(Z, K_SYM))
    rhs_k = sp.simplify(eq.rhs.subs(Z, K_SYM))
    eq_k = _make_eq(lhs_k, rhs_k)
    res_k = sp.expand(lhs_k - rhs_k)

    poly_xy = sp.Poly(res_k, X, Y)
    deg_xy = poly_xy.total_degree()

    if not res_k.has(K_SYM):
        note = "Sección idéntica para todo k ∈ R (cilindro vertical)"
    elif deg_xy == 2:
        a20 = poly_xy.nth(2, 0)
        a11 = poly_xy.nth(1, 1)
        a02 = poly_xy.nth(0, 2)
        disc = sp.simplify(a11**2 - 4 * a20 * a02)
        s_disc = _sign_of(disc) if not disc.free_symbols else 0
        if s_disc < 0:
            kind = "circunferencias/elipses"
        elif s_disc > 0:
            kind = "hipérbolas (o par de rectas en el valor crítico)"
        else:
            kind = "parábolas o rectas paralelas"
        note = f"Familia de {kind} según el valor de k"
    elif deg_xy == 1:
        note = "Familia de rectas en el plano xy según k"
    else:
        note = "Planos horizontales en los valores k que satisfacen la ecuación"

    canon = f"{lhs_k} = {rhs_k} ({note})"
    latex = rf"{sp.latex(eq_k)}\quad \text{{({note})}}"
    return canon, latex


def _verify_quadratic_reconstruction(qf: _QuadraticForm) -> bool:
    x_vec = sp.Matrix(qf.variables)
    recon = sp.expand((x_vec.T * qf.A * x_vec)[0] + (qf.b.T * x_vec)[0] + qf.c)
    return sp.simplify(recon - qf.residual) == 0


def op_classify_conic(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Clasifica una cónica 2D en (x, y) por forma cuadrática y autovalores."""
    qf = _extract_quadratic_form(value, (X, Y), kind_label="cónica 2D")
    cls = _classify_conic_form(qf)
    verified = _verify_quadratic_reconstruction(qf)

    eig_str = f"λ₁ = {cls.eigenvalues[0]}, λ₂ = {cls.eigenvalues[1]}"
    steps: list[EducationalStep] = [
        EducationalStep(
            "conic_qform",
            "Representación matricial XᵀAX + bᵀX + c = 0",
            "Extraemos la matriz simétrica A de términos cuadráticos, el vector "
            "lineal b y la constante c.",
            sp.latex(qf.eq),
            rf"A = {sp.latex(qf.A)},\quad \mathbf{{b}} = {sp.latex(qf.b)},"
            rf"\quad c = {sp.latex(qf.c)}",
        ),
        EducationalStep(
            "conic_eigs",
            "Autovalores de A" + (" y rotación ortogonal" if cls.rotated else ""),
            (
                "Como existe término cruzado xy, diagonalizamos A ortogonalmente "
                "para eliminar el término mixto."
                if cls.rotated
                else "La matriz A ya es diagonal (sin término cruzado xy); "
                "sus autovalores están en la diagonal."
            ),
            r"\det(A - \lambda I) = 0",
            rf"\lambda_1 = {sp.latex(cls.eigenvalues[0])},\quad "
            rf"\lambda_2 = {sp.latex(cls.eigenvalues[1])}",
        ),
        EducationalStep(
            "conic_canonical",
            "Completación de cuadrados y clasificación",
            f"Al completar cuadrados obtenemos la forma canónica: {cls.name}.",
            cls.canonical_latex,
            rf"\text{{{cls.name}}}",
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(cls.canonical_text, cls.canonical_latex),
            "Forma canónica",
        ),
        ResultItem(
            MathPayload(
                eig_str,
                rf"\lambda_1 = {sp.latex(cls.eigenvalues[0])},\; "
                rf"\lambda_2 = {sp.latex(cls.eigenvalues[1])}",
            ),
            "Autovalores de A",
        ),
        ResultItem(
            MathPayload(cls.axes_summary, rf"\text{{{cls.axes_summary}}}"),
            "Ejes / propiedades",
        ),
    ]
    if cls.center_or_vertex is not None:
        related.append(
            ResultItem(
                MathPayload(
                    format_vector_canonical(cls.center_or_vertex),
                    format_vector_latex(cls.center_or_vertex),
                ),
                cls.center_label,
            )
        )
    if cls.rotated and cls.rotation_angle is not None:
        related.append(
            ResultItem(
                MathPayload(str(cls.rotation_angle), sp.latex(cls.rotation_angle)),
                "Ángulo de rotación θ (rad)",
            )
        )

    return VectorWorkedResult(
        canonical_text=cls.name,
        latex=rf"\text{{{cls.name}}}",
        label="Clasificación de cónica 2D",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=cls.warnings,
    )


def op_classify_quadric(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Clasifica una superficie cuádrica 3D en (x, y, z) y sus trazas."""
    qf = _extract_quadratic_form(value, (X, Y, Z), kind_label="cuádrica 3D")
    cls = _classify_quadric_form(qf)
    verified = _verify_quadratic_reconstruction(qf)

    tx_txt, tx_tex = _describe_plane_trace(qf.eq, X, (Y, Z))
    ty_txt, ty_tex = _describe_plane_trace(qf.eq, Y, (X, Z))
    tz_txt, tz_tex = _describe_plane_trace(qf.eq, Z, (X, Y))

    eig_txt = (
        f"λ₁ = {cls.eigenvalues[0]}, λ₂ = {cls.eigenvalues[1]}, "
        f"λ₃ = {cls.eigenvalues[2]}"
    )
    eig_tex = (
        rf"\lambda_1 = {sp.latex(cls.eigenvalues[0])},\; "
        rf"\lambda_2 = {sp.latex(cls.eigenvalues[1])},\; "
        rf"\lambda_3 = {sp.latex(cls.eigenvalues[2])}"
    )

    steps: list[EducationalStep] = [
        EducationalStep(
            "quadric_qform",
            "Forma cuadrática en R³: XᵀAX + bᵀX + c = 0",
            "Construimos la matriz simétrica 3×3 A (incluyendo variables "
            "ausentes con coeficiente 0 para detectar cilindros).",
            sp.latex(qf.eq),
            rf"A = {sp.latex(qf.A)},\quad \mathbf{{b}} = {sp.latex(qf.b)},"
            rf"\quad c = {sp.latex(qf.c)}",
        ),
        EducationalStep(
            "quadric_eigs",
            "Espectro de A y rango cuadrático",
            "Los signos y ceros de los autovalores distinguen elipsoides, "
            "hiperboloides, conos, paraboloides y cilindros.",
            r"\det(A - \lambda I) = 0",
            eig_tex,
        ),
        EducationalStep(
            "quadric_canonical",
            "Forma canónica y clasificación",
            f"Completando cuadrados resulta la superficie: {cls.name}.",
            cls.canonical_latex,
            rf"\text{{{cls.name}}}",
        ),
        EducationalStep(
            "quadric_coord_traces",
            "Trazas en los planos coordenados",
            "Sustituimos x = 0, y = 0 y z = 0 para identificar los cortes "
            "con los planos yz, xz y xy.",
            r"x = 0,\quad y = 0,\quad z = 0",
            rf"x=0:\; {tx_tex} \\ y=0:\; {ty_tex} \\ z=0:\; {tz_tex}",
        ),
    ]

    related: list[ResultItem] = [
        ResultItem(
            MathPayload(cls.canonical_text, cls.canonical_latex),
            "Forma canónica",
        ),
        ResultItem(MathPayload(eig_txt, eig_tex), "Autovalores de A"),
        ResultItem(
            MathPayload(cls.axes_summary, rf"\text{{{cls.axes_summary}}}"),
            "Ejes / propiedades",
        ),
    ]
    if cls.center_or_vertex is not None:
        related.append(
            ResultItem(
                MathPayload(
                    format_vector_canonical(cls.center_or_vertex),
                    format_vector_latex(cls.center_or_vertex),
                ),
                cls.center_label,
            )
        )
    related.extend(
        [
            ResultItem(MathPayload(tx_txt, tx_tex), "Traza en x = 0 (plano yz)"),
            ResultItem(MathPayload(ty_txt, ty_tex), "Traza en y = 0 (plano xz)"),
            ResultItem(MathPayload(tz_txt, tz_tex), "Traza en z = 0 (plano xy)"),
        ]
    )

    return VectorWorkedResult(
        canonical_text=cls.name,
        latex=rf"\text{{{cls.name}}}",
        label="Clasificación de cuádrica 3D",
        steps=tuple(steps),
        related=tuple(related),
        verification=VERIFIED_OK if verified else None,
        warnings=cls.warnings,
    )


def op_quadric_traces(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Calcula trazas explícitas en x=0, y=0, z=0 y cortes horizontales z=k."""
    qf = _extract_quadratic_form(value, (X, Y, Z), kind_label="cuádrica 3D")
    cls = _classify_quadric_form(qf)
    verified = _verify_quadratic_reconstruction(qf)

    tx_txt, tx_tex = _describe_plane_trace(qf.eq, X, (Y, Z))
    ty_txt, ty_tex = _describe_plane_trace(qf.eq, Y, (X, Z))
    tz_txt, tz_tex = _describe_plane_trace(qf.eq, Z, (X, Y))
    zk_txt, zk_tex = _describe_horizontal_section(qf.eq)

    steps = (
        EducationalStep(
            "trace_yz",
            "Traza en el plano yz (x = 0)",
            "Sustituimos x = 0 en la ecuación de la superficie y clasificamos "
            "la curva resultante.",
            sp.latex(qf.eq),
            tx_tex,
        ),
        EducationalStep(
            "trace_xz",
            "Traza en el plano xz (y = 0)",
            "Sustituimos y = 0 en la ecuación de la superficie y clasificamos "
            "la curva resultante.",
            sp.latex(qf.eq),
            ty_tex,
        ),
        EducationalStep(
            "trace_xy",
            "Traza en el plano xy (z = 0)",
            "Sustituimos z = 0 en la ecuación de la superficie y clasificamos "
            "la curva resultante.",
            sp.latex(qf.eq),
            tz_tex,
        ),
        EducationalStep(
            "trace_zk",
            "Secciones transversales horizontales (z = k)",
            "Reemplazamos z = k para describir cómo evolucionan los cortes "
            "paralelos al plano xy.",
            r"z = k",
            zk_tex,
        ),
    )

    summary_txt = f"x=0: {tx_txt} | y=0: {ty_txt} | z=0: {tz_txt}"
    summary_tex = (
        rf"\begin{{aligned}} x=0 &:\; {tx_tex} \\ "
        rf"y=0 &:\; {ty_tex} \\ z=0 &:\; {tz_tex} \end{{aligned}}"
    )
    related = (
        ResultItem(MathPayload(cls.name, rf"\text{{{cls.name}}}"), "Superficie"),
        ResultItem(MathPayload(tx_txt, tx_tex), "Traza en x = 0 (plano yz)"),
        ResultItem(MathPayload(ty_txt, ty_tex), "Traza en y = 0 (plano xz)"),
        ResultItem(MathPayload(tz_txt, tz_tex), "Traza en z = 0 (plano xy)"),
        ResultItem(MathPayload(zk_txt, zk_tex), "Secciones horizontales z = k"),
    )

    return VectorWorkedResult(
        canonical_text=summary_txt,
        latex=summary_tex,
        label="Trazas de la cuádrica",
        steps=steps,
        related=related,
        verification=VERIFIED_OK if verified else None,
        warnings=cls.warnings,
    )
