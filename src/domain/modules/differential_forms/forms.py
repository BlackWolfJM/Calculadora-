"""Álgebra exterior pura y Teorema de Stokes generalizado (ADV-01, ADV-02).

Implementación simbólica exacta sobre R² y R³ usando únicamente SymPy y AST
validado (nunca `eval`, `exec` ni `sympify` sobre texto de usuario).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_bound_spec,
    extract_int,
    extract_interval,
    extract_scalar,
    extract_symbol,
    numeric_approx_text,
    require_items,
)
from src.domain.responses import MathPayload, ResultItem
from src.domain.steps import EducationalStep

VERIFIED_OK = "Verificado matemáticamente con éxito."

_X = sp.Symbol("x", real=True)
_Y = sp.Symbol("y", real=True)
_Z = sp.Symbol("z", real=True)


def _default_coords(dim: int) -> tuple[sp.Symbol, ...]:
    if dim == 1:
        return (_X,)
    if dim == 2:
        return (_X, _Y)
    if dim == 3:
        return (_X, _Y, _Z)
    raise ValueError(f"Dimensión no soportada para formas diferenciales: {dim}.")


def _simplify_form_expr(expr: sp.Expr) -> sp.Expr:
    val = sp.simplify(expr)
    if val.has(sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh):
        val = sp.simplify(sp.trigsimp(val))
    return val


def _canonical_basis_sign(
    indices: tuple[int, ...],
) -> tuple[int, tuple[int, ...]]:
    """Devuelve (signo, tupla_ordenada) o (0, ()) si hay índices repetidos."""
    if len(set(indices)) < len(indices):
        return 0, ()
    inversions = 0
    n = len(indices)
    for i in range(n):
        for j in range(i + 1, n):
            if indices[i] > indices[j]:
                inversions += 1
    sign = -1 if (inversions % 2 == 1) else 1
    return sign, tuple(sorted(indices))


def _format_signed_term(
    coeff: sp.Expr,
    basis_txt: str,
    basis_tex: str,
    *,
    is_first: bool,
) -> tuple[str, str]:
    """Formatea un término `coeff * basis` con signo limpio en texto y LaTeX."""
    neg = False
    mag = coeff
    if coeff == 1:
        mag_txt = ""
        mag_tex = ""
    elif coeff == -1:
        neg = True
        mag_txt = ""
        mag_tex = ""
    else:
        if not isinstance(coeff, sp.Add):
            c_num, _ = coeff.as_coeff_Mul()
            if c_num.is_Number and bool(c_num < 0):
                neg = True
                mag = _simplify_form_expr(-coeff)
        if mag == 1:
            mag_txt = ""
            mag_tex = ""
        elif isinstance(mag, sp.Add):
            mag_txt = f"({mag})"
            mag_tex = rf"\left({sp.latex(mag)}\right)"
        else:
            mag_txt = str(mag)
            mag_tex = sp.latex(mag)

    if is_first:
        prefix_txt = "-" if neg else ""
        prefix_tex = "-" if neg else ""
    else:
        prefix_txt = " - " if neg else " + "
        prefix_tex = " - " if neg else " + "

    body_txt = f"{mag_txt} {basis_txt}" if mag_txt else basis_txt
    body_tex = rf"{mag_tex}\, {basis_tex}" if mag_tex else basis_tex
    return f"{prefix_txt}{body_txt}", f"{prefix_tex}{body_tex}"


@dataclass(frozen=True)
class DifferentialForm:
    """Forma diferencial `k`-ésima sobre R^dim con coordenadas simbólicas reales."""

    dim: int
    degree: int
    coeffs: dict[tuple[int, ...], sp.Expr]
    coords: tuple[sp.Symbol, ...] = ()

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError("La dimensión debe ser al menos 1.")
        if self.degree < 0:
            raise ValueError("El grado de una forma diferencial no puede ser negativo.")
        coords = self.coords or _default_coords(self.dim)
        if len(coords) != self.dim:
            raise ValueError(
                f"Se esperaban {self.dim} coordenadas, se recibieron {len(coords)}."
            )
        cleaned: dict[tuple[int, ...], sp.Expr] = {}
        for idx, raw_val in self.coeffs.items():
            if len(idx) != self.degree:
                raise ValueError("Índice base incompatible con el grado de la forma.")
            sign, canon = _canonical_basis_sign(idx)
            if sign == 0:
                continue
            if any(i < 0 or i >= self.dim for i in canon):
                raise ValueError("Índice de coordenada fuera de rango.")
            prev = cleaned.get(canon, sp.Integer(0))
            cleaned[canon] = prev + sign * raw_val
        normalized: dict[tuple[int, ...], sp.Expr] = {}
        for idx, val in cleaned.items():
            simp = _simplify_form_expr(val)
            if exact_zero_check(simp) is not True:
                normalized[idx] = simp
        object.__setattr__(self, "coords", coords)
        object.__setattr__(self, "coeffs", normalized)

    @classmethod
    def from_components(
        cls,
        dim: int,
        degree: int,
        components: tuple[sp.Expr, ...] | list[sp.Expr],
        coords: tuple[sp.Symbol, ...] | None = None,
    ) -> DifferentialForm:
        """Construye una `degree`-forma desde su lista de componentes estándar.

        En R³, las 2-formas `[A, B, C]` siguen el orden cíclico de Hodge:
        `A dy∧dz + B dz∧dx + C dx∧dy`, de modo que `d(1-forma)` coincide con el
        rotacional y `d(2-forma)` coincide con la divergencia.
        """
        expected = math.comb(dim, degree) if 0 <= degree <= dim else 0
        if len(components) != expected:
            raise ValueError(
                f"Una {degree}-forma en R^{dim} requiere {expected} "
                f"componente(s) (recibidas: {len(components)})."
            )
        use_coords = coords or _default_coords(dim)
        if dim == 3 and degree == 2:
            a_c, b_c, c_c = components
            return cls(
                dim=3,
                degree=2,
                coeffs={(1, 2): a_c, (0, 2): -b_c, (0, 1): c_c},
                coords=use_coords,
            )
        basis = tuple(itertools.combinations(range(dim), degree))
        mapping = {idx: val for idx, val in zip(basis, components, strict=True)}
        return cls(dim=dim, degree=degree, coeffs=mapping, coords=use_coords)

    def is_zero(self) -> bool:
        return not self.coeffs

    def scale(self, factor: sp.Expr) -> DifferentialForm:
        scaled = {idx: factor * val for idx, val in self.coeffs.items()}
        return DifferentialForm(self.dim, self.degree, scaled, self.coords)

    def add(self, other: DifferentialForm) -> DifferentialForm:
        if (
            self.dim != other.dim
            or self.degree != other.degree
            or self.coords != other.coords
        ):
            raise ValueError(
                "Solo se pueden sumar formas del mismo grado y coordenadas."
            )
        merged: dict[tuple[int, ...], sp.Expr] = dict(self.coeffs)
        for idx, val in other.coeffs.items():
            merged[idx] = merged.get(idx, sp.Integer(0)) + val
        return DifferentialForm(self.dim, self.degree, merged, self.coords)

    def equals(self, other: DifferentialForm) -> bool:
        if (
            self.dim != other.dim
            or self.degree != other.degree
            or self.coords != other.coords
        ):
            return False
        return self.add(other.scale(sp.Integer(-1))).is_zero()

    def to_components(self) -> tuple[sp.Expr, ...]:
        if self.degree > self.dim:
            return ()
        if self.degree == 0:
            return (self.coeffs.get((), sp.Integer(0)),)
        if self.dim == 3 and self.degree == 2:
            return (
                self.coeffs.get((1, 2), sp.Integer(0)),
                _simplify_form_expr(-self.coeffs.get((0, 2), sp.Integer(0))),
                self.coeffs.get((0, 1), sp.Integer(0)),
            )
        basis = itertools.combinations(range(self.dim), self.degree)
        return tuple(self.coeffs.get(idx, sp.Integer(0)) for idx in basis)

    def _ordered_display_terms(self) -> list[tuple[sp.Expr, str, str]]:
        if self.dim == 3 and self.degree == 2:
            n0, n1, n2 = (s.name for s in self.coords)
            candidates = [
                (
                    self.coeffs.get((1, 2), sp.Integer(0)),
                    f"d{n1}∧d{n2}",
                    rf"d{n1} \wedge d{n2}",
                ),
                (
                    _simplify_form_expr(-self.coeffs.get((0, 2), sp.Integer(0))),
                    f"d{n2}∧d{n0}",
                    rf"d{n2} \wedge d{n0}",
                ),
                (
                    self.coeffs.get((0, 1), sp.Integer(0)),
                    f"d{n0}∧d{n1}",
                    rf"d{n0} \wedge d{n1}",
                ),
            ]
            return [
                (c, bt, bl)
                for c, bt, bl in candidates
                if exact_zero_check(c) is not True
            ]
        terms: list[tuple[sp.Expr, str, str]] = []
        for idx in itertools.combinations(range(self.dim), self.degree):
            c = self.coeffs.get(idx, sp.Integer(0))
            if exact_zero_check(c) is True:
                continue
            b_txt = "∧".join(f"d{self.coords[i].name}" for i in idx)
            b_tex = r" \wedge ".join(rf"d{self.coords[i].name}" for i in idx)
            terms.append((c, b_txt, b_tex))
        return terms

    def format_canonical(self) -> str:
        if self.is_zero():
            return "0"
        if self.degree == 0:
            return str(self.coeffs.get((), sp.Integer(0)))
        terms = self._ordered_display_terms()
        if not terms:
            return "0"
        parts = [
            _format_signed_term(c, bt, bl, is_first=(i == 0))[0]
            for i, (c, bt, bl) in enumerate(terms)
        ]
        return "".join(parts)

    def format_latex(self) -> str:
        if self.is_zero():
            return "0"
        if self.degree == 0:
            return sp.latex(self.coeffs.get((), sp.Integer(0)))
        terms = self._ordered_display_terms()
        if not terms:
            return "0"
        parts = [
            _format_signed_term(c, bt, bl, is_first=(i == 0))[1]
            for i, (c, bt, bl) in enumerate(terms)
        ]
        return "".join(parts)


def wedge(alpha: DifferentialForm, beta: DifferentialForm) -> DifferentialForm:
    """Producto exterior antisimétrico `α ∧ β`."""
    if alpha.dim != beta.dim or alpha.coords != beta.coords:
        raise ValueError(
            "Las formas en el producto exterior deben compartir dimensión "
            "y coordenadas."
        )
    deg = alpha.degree + beta.degree
    if deg > alpha.dim:
        return DifferentialForm(alpha.dim, deg, {}, alpha.coords)
    out: dict[tuple[int, ...], sp.Expr] = {}
    for idx_a, c_a in alpha.coeffs.items():
        for idx_b, c_b in beta.coeffs.items():
            sign, canon = _canonical_basis_sign(idx_a + idx_b)
            if sign == 0:
                continue
            out[canon] = out.get(canon, sp.Integer(0)) + sign * c_a * c_b
    return DifferentialForm(alpha.dim, deg, out, alpha.coords)


def exterior_d(alpha: DifferentialForm) -> DifferentialForm:
    """Derivada exterior `dα` (cumple siempre `d(dα) = 0`)."""
    deg = alpha.degree + 1
    if deg > alpha.dim:
        return DifferentialForm(alpha.dim, deg, {}, alpha.coords)
    out: dict[tuple[int, ...], sp.Expr] = {}
    for idx, coeff in alpha.coeffs.items():
        for k, var in enumerate(alpha.coords):
            sign, canon = _canonical_basis_sign((k,) + idx)
            if sign == 0:
                continue
            deriv = sp.diff(coeff, var)
            if deriv == 0:
                continue
            out[canon] = out.get(canon, sp.Integer(0)) + sign * deriv
    return DifferentialForm(alpha.dim, deg, out, alpha.coords)


def pullback(
    omega: DifferentialForm,
    mapping: tuple[sp.Expr, ...],
    target_vars: tuple[sp.Symbol, ...],
    source_vars: tuple[sp.Symbol, ...],
) -> DifferentialForm:
    """Pullback exacto `F*ω` bajo `F: R^m → R^n`."""
    if len(mapping) != omega.dim or len(target_vars) != omega.dim:
        raise ValueError(
            "La aplicación F y las variables destino deben coincidir con la "
            "dimensión de la forma ω."
        )
    src_dim = len(source_vars)
    if src_dim < 1:
        raise ValueError("Se requiere al menos una variable origen para el pullback.")
    if omega.degree > src_dim:
        return DifferentialForm(src_dim, omega.degree, {}, source_vars)

    sub_pairs = list(zip(target_vars, mapping, strict=True))
    d_coords = [
        exterior_d(DifferentialForm(src_dim, 0, {(): comp}, source_vars))
        for comp in mapping
    ]
    total = DifferentialForm(src_dim, omega.degree, {}, source_vars)
    for idx, coeff in omega.coeffs.items():
        pulled_c = _simplify_form_expr(coeff.subs(sub_pairs, simultaneous=True))
        if exact_zero_check(pulled_c) is True:
            continue
        term = DifferentialForm(src_dim, 0, {(): pulled_c}, source_vars)
        for coord_idx in idx:
            term = wedge(term, d_coords[coord_idx])
        total = total.add(term)
    return total


def _extract_form_components(
    raw: Any, dim: int, degree: int, label: str = "la forma"
) -> tuple[sp.Expr, ...]:
    expected = math.comb(dim, degree)
    if degree == 0:
        if isinstance(raw, tuple):
            if len(raw) != 1:
                raise ValueError(
                    f"Una 0-forma en R^{dim} requiere 1 componente escalar."
                )
            return (extract_scalar(raw[0]),)
        return (extract_scalar(raw),)
    if not isinstance(raw, tuple):
        if expected == 1:
            return (extract_scalar(raw),)
        raise ValueError(
            f"Las componentes de {label} deben pasarse como lista de {expected} "
            "elementos."
        )
    if len(raw) != expected:
        raise ValueError(
            f"Una {degree}-forma en R^{dim} requiere {expected} componente(s) "
            f"(recibidas: {len(raw)})."
        )
    return tuple(extract_scalar(item) for item in raw)


def _format_components_tuple(comps: tuple[sp.Expr, ...]) -> tuple[str, str]:
    txt = "(" + ", ".join(str(c) for c in comps) + ")"
    tex = r"\left(" + r",\; ".join(sp.latex(c) for c in comps) + r"\right)"
    return txt, tex


def op_wedge_product(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Producto exterior `α ∧ β` con verificación de antisimetría."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [[P1, Q1], [P2, Q2]] para 1-formas o [α, β, [dim, deg_a, deg_b]]."
        )
    if len(value) == 2:
        raw_a, raw_b = value
        if not isinstance(raw_a, tuple) or not isinstance(raw_b, tuple):
            raise ValueError(
                "En formato abreviado [α, β], ambas deben ser listas de 1-formas "
                "de igual dimensión (2 o 3)."
            )
        if len(raw_a) != len(raw_b) or len(raw_a) not in (2, 3):
            raise ValueError(
                "Las dos 1-formas deben tener la misma dimensión en R² o R³."
            )
        dim = len(raw_a)
        deg_a = 1
        deg_b = 1
    else:
        raw_a, raw_b, raw_meta = value
        meta = require_items(
            raw_meta, 3, "El tercer argumento debe ser [dim, deg_a, deg_b]."
        )
        dim = extract_int(meta[0], min_val=2, max_val=3, name="dimensión")
        deg_a = extract_int(meta[1], min_val=0, max_val=dim, name="grado de α")
        deg_b = extract_int(meta[2], min_val=0, max_val=dim, name="grado de β")

    comps_a = _extract_form_components(raw_a, dim, deg_a, "α")
    comps_b = _extract_form_components(raw_b, dim, deg_b, "β")
    alpha = DifferentialForm.from_components(dim, deg_a, comps_a)
    beta = DifferentialForm.from_components(dim, deg_b, comps_b)
    result = wedge(alpha, beta)

    rev = wedge(beta, alpha)
    sign_int = (-1) ** (deg_a * deg_b)
    antisym_ok = result.equals(rev.scale(sp.Integer(sign_int)))
    odd_checks: list[str] = []
    if deg_a % 2 == 1:
        assert wedge(alpha, alpha).is_zero()
        odd_checks.append("α ∧ α = 0")
    if deg_b % 2 == 1:
        assert wedge(beta, beta).is_zero()
        odd_checks.append("β ∧ β = 0")

    sign_label = "+" if sign_int == 1 else "−"
    odd_suffix = f"; además {', '.join(odd_checks)}" if odd_checks else ""
    step1 = EducationalStep(
        "wedge_setup",
        "Identificación de formas diferenciales",
        f"Se construyen la {deg_a}-forma α y la {deg_b}-forma β en R^{dim}.",
        rf"\alpha = {alpha.format_latex()},\quad \beta = {beta.format_latex()}",
        rf"\deg(\alpha \wedge \beta) = {deg_a + deg_b}",
    )
    step2 = EducationalStep(
        "wedge_expand",
        "Expansión antisimétrica del producto cuña",
        "Se aplica dx_i ∧ dx_j = −dx_j ∧ dx_i y dx_i ∧ dx_i = 0.",
        rf"\left({alpha.format_latex()}\right) "
        rf"\wedge \left({beta.format_latex()}\right)",
        result.format_latex(),
    )
    step3 = EducationalStep(
        "wedge_antisym",
        "Verificación de conmutatividad graduada",
        f"Se comprueba α ∧ β = {sign_label}(β ∧ α){odd_suffix}.",
        rf"\beta \wedge \alpha = {rev.format_latex()}",
        rf"\alpha \wedge \beta = {'' if sign_int == 1 else '-'} (\beta \wedge \alpha)",
    )

    related: list[ResultItem] = []
    if result.degree <= dim:
        c_txt, c_tex = _format_components_tuple(result.to_components())
        related.append(
            ResultItem(MathPayload(c_txt, c_tex), "Componentes en base estándar")
        )
    sign_tex = "" if sign_int == 1 else "-"
    related.append(
        ResultItem(
            MathPayload(
                f"α∧β = {sign_tex}β∧α"
                + (f" ({', '.join(odd_checks)})" if odd_checks else ""),
                rf"\alpha \wedge \beta = {sign_tex}\beta \wedge \alpha",
            ),
            "Propiedad de antisimetría",
        )
    )
    return VectorWorkedResult(
        canonical_text=result.format_canonical(),
        latex=result.format_latex(),
        label="Producto exterior α ∧ β",
        steps=(step1, step2, step3),
        related=tuple(related),
        verification=VERIFIED_OK if antisym_ok else None,
    )


def op_exterior_derivative(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Derivada exterior `dω` con demostración automática de `d²ω = 0`."""
    if not isinstance(value, tuple) or len(value) not in (2, 3):
        raise ValueError(
            "Usa [componentes, grado] o [componentes, dim, grado] en R² o R³."
        )
    if len(value) == 3:
        raw_comps, raw_dim, raw_deg = value
        dim = extract_int(raw_dim, min_val=2, max_val=3, name="dimensión")
        degree = extract_int(raw_deg, min_val=0, max_val=dim, name="grado")
    else:
        raw_comps, raw_deg = value
        degree = extract_int(raw_deg, min_val=0, max_val=3, name="grado")
        if degree == 0:
            scalar = (
                extract_scalar(raw_comps[0])
                if isinstance(raw_comps, tuple) and len(raw_comps) == 1
                else extract_scalar(raw_comps)
            )
            dim = 3 if _Z in scalar.free_symbols else 2
        elif degree == 1:
            if not isinstance(raw_comps, tuple) or len(raw_comps) not in (2, 3):
                raise ValueError(
                    "Una 1-forma requiere 2 componentes (R²) o 3 componentes (R³)."
                )
            dim = len(raw_comps)
        elif degree == 2:
            if isinstance(raw_comps, tuple) and len(raw_comps) == 3:
                dim = 3
            elif (
                isinstance(raw_comps, tuple)
                and len(raw_comps) == 1
                or not isinstance(raw_comps, tuple)
            ):
                dim = 2
            else:
                raise ValueError(
                    "Una 2-forma requiere 1 componente (R²) o 3 componentes (R³)."
                )
        else:
            dim = 3

    comps = _extract_form_components(raw_comps, dim, degree, "ω")
    omega = DifferentialForm.from_components(dim, degree, comps)
    d_omega = exterior_d(omega)
    dd_omega = exterior_d(d_omega)
    poincare_ok = dd_omega.is_zero()

    correspondence = {
        (2, 0): "Equivale al diferencial total (gradiente) en R².",
        (3, 0): "Equivale al diferencial total (gradiente) en R³.",
        (2, 1): "Equivale al rotacional escalar (∂Q/∂x − ∂P/∂y) dx∧dy en R².",
        (3, 1): "Equivale al rotacional ∇×F expresado como 2-forma en R³.",
        (3, 2): "Equivale a la divergencia (∇·F) dx∧dy∧dz en R³.",
    }.get((dim, degree), "Forma de grado máximo: su derivada exterior es nula.")

    step1 = EducationalStep(
        "ext_d_form",
        "Representación de la forma diferencial",
        f"Se expresa ω como {degree}-forma en R^{dim}.",
        rf"\omega = {omega.format_latex()}",
        rf"\omega \in \Omega^{{{degree}}}(\mathbb{{R}}^{{{dim}}})",
    )
    step2 = EducationalStep(
        "ext_d_compute",
        "Cálculo de la derivada exterior dω",
        correspondence,
        rf"d\omega = d\left({omega.format_latex()}\right)",
        d_omega.format_latex(),
    )
    step3 = EducationalStep(
        "ext_d_poincare",
        "Verificación de la identidad de Poincaré d²ω = 0",
        "Por simetría de derivadas parciales mixtas, d(dω) se anula idénticamente.",
        rf"d(d\omega) = d\left({d_omega.format_latex()}\right)",
        dd_omega.format_latex(),
    )

    related: list[ResultItem] = []
    if d_omega.degree <= dim:
        c_txt, c_tex = _format_components_tuple(d_omega.to_components())
        related.append(
            ResultItem(MathPayload(c_txt, c_tex), "Componentes de dω")
        )
    related.append(
        ResultItem(
            MathPayload(dd_omega.format_canonical(), dd_omega.format_latex()),
            "Identidad de Poincaré d(dω)",
        )
    )
    return VectorWorkedResult(
        canonical_text=d_omega.format_canonical(),
        latex=d_omega.format_latex(),
        label="Derivada exterior dω",
        steps=(step1, step2, step3),
        related=tuple(related),
        verification=VERIFIED_OK if poincare_ok else None,
    )


def op_pullback_form(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Pullback `F*ω` con verificación de naturalidad `d(F*ω) = F*(dω)`."""
    raw_comps, raw_deg, raw_map, raw_src = require_items(
        value,
        4,
        "Usa [omega_comps, degree, map_vec, source_vars].",
    )
    if not isinstance(raw_map, tuple) or len(raw_map) not in (2, 3):
        raise ValueError(
            "La aplicación F debe ser una lista de 2 o 3 componentes (R² o R³)."
        )
    target_dim = len(raw_map)
    target_vars = _default_coords(target_dim)
    mapping = tuple(extract_scalar(item) for item in raw_map)
    degree = extract_int(raw_deg, min_val=0, max_val=target_dim, name="grado")
    comps = _extract_form_components(raw_comps, target_dim, degree, "ω")

    if isinstance(raw_src, tuple):
        if not (1 <= len(raw_src) <= 3):
            raise ValueError("Se admiten entre 1 y 3 variables origen.")
        src_vars = tuple(
            extract_symbol(item, name="variable origen") for item in raw_src
        )
    else:
        src_vars = (extract_symbol(raw_src, name="variable origen"),)
    if len(set(src_vars)) != len(src_vars):
        raise ValueError("Las variables origen del pullback deben ser distintas.")

    omega = DifferentialForm.from_components(target_dim, degree, comps, target_vars)
    pulled = pullback(omega, mapping, target_vars, src_vars)

    d_pulled = exterior_d(pulled)
    pulled_d = pullback(exterior_d(omega), mapping, target_vars, src_vars)
    naturality_ok = d_pulled.equals(pulled_d)

    src_list_tex = ", ".join(sp.latex(v) for v in src_vars)
    map_tex = r"\left(" + ", ".join(sp.latex(c) for c in mapping) + r"\right)"
    step1 = EducationalStep(
        "pb_setup",
        "Definición de la forma y la aplicación F",
        f"Se sustituye F({', '.join(v.name for v in src_vars)}) en ω.",
        rf"\omega = {omega.format_latex()},\quad F({src_list_tex}) = {map_tex}",
        rf"F: \mathbb{{R}}^{{{len(src_vars)}}} \to \mathbb{{R}}^{{{target_dim}}}",
    )
    step2 = EducationalStep(
        "pb_compute",
        "Evaluación del pullback F*ω",
        "Se sustituyen los diferenciales dx_j por dF_j = Σ (∂F_j/∂u_i) du_i "
        "y se simplifica el producto exterior.",
        rf"F^*\omega = F^*\left({omega.format_latex()}\right)",
        pulled.format_latex(),
    )
    step3 = EducationalStep(
        "pb_naturality",
        "Verificación de naturalidad d(F*ω) = F*(dω)",
        "La derivada exterior conmuta exactamente con el pullback.",
        rf"d(F^*\omega) = {d_pulled.format_latex()}",
        rf"F^*(d\omega) = {pulled_d.format_latex()}",
    )

    related: list[ResultItem] = []
    if pulled.degree <= len(src_vars):
        c_txt, c_tex = _format_components_tuple(pulled.to_components())
        related.append(
            ResultItem(MathPayload(c_txt, c_tex), "Componentes de F*ω")
        )
    related.append(
        ResultItem(
            MathPayload(d_pulled.format_canonical(), d_pulled.format_latex()),
            "Verificación d(F*ω) = F*(dω)",
        )
    )
    return VectorWorkedResult(
        canonical_text=pulled.format_canonical(),
        latex=pulled.format_latex(),
        label="Pullback F*ω",
        steps=(step1, step2, step3),
        related=tuple(related),
        verification=VERIFIED_OK if naturality_ok else None,
    )


def _check_evaluated_integral(val: sp.Expr, context: str) -> sp.Expr:
    if val.has(sp.Integral):
        raise NotImplementedError(
            f"No se pudo evaluar en forma cerrada la integral de {context}."
        )
    if val.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        raise ValueError(
            f"La integral de {context} diverge o presenta singularidad en el dominio."
        )
    return _simplify_form_expr(val)


def _check_positive_radius(
    radius: sp.Expr,
) -> tuple[sp.Expr, sp.Symbol | None, tuple[str, ...]]:
    """Valida R > 0 y devuelve (R_pos, símbolo_original_o_None, advertencias)."""
    z = exact_zero_check(radius)
    if z is True:
        raise ValueError("El radio R debe ser estrictamente positivo (R > 0).")
    if not radius.free_symbols:
        if float(radius.evalf()) <= 0:
            raise ValueError("El radio R debe ser estrictamente positivo (R > 0).")
        return radius, None, ()
    if radius.is_nonpositive is True:
        raise ValueError("El radio R debe ser estrictamente positivo (R > 0).")
    if isinstance(radius, sp.Symbol):
        pos_sym = sp.Symbol(radius.name, positive=True)
        warn = (f"Resultado válido bajo la hipótesis {radius.name} > 0.",)
        return pos_sym, radius, warn
    return radius, None, (f"Resultado válido cuando {sp.latex(radius)} > 0.",)


def _check_oriented_interval(lo: sp.Expr, hi: sp.Expr, axis: str) -> None:
    diff = _simplify_form_expr(hi - lo)
    if exact_zero_check(diff) is True:
        raise ValueError(
            f"Intervalo degenerado en el eje {axis}: los extremos deben cumplir a < b."
        )
    if not diff.free_symbols and float(diff.evalf()) < 0:
        raise ValueError(
            f"Orientación inválida en el eje {axis}: "
            "requiere límite inferior < superior."
        )


def _stokes_0form(f_expr: sp.Expr, raw_domain: Any) -> VectorWorkedResult:
    """Caso 0-forma en intervalo 1D (Teorema Fundamental del Cálculo)."""
    var, lo, hi = extract_bound_spec(raw_domain, name="intervalo [var, a, b]")
    f_lo = _simplify_form_expr(f_expr.subs(var, lo))
    f_hi = _simplify_form_expr(f_expr.subs(var, hi))
    for bound_val in (f_lo, f_hi):
        if bound_val.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
            raise ValueError(
                "La 0-forma f no es finita o real en los extremos del intervalo."
            )

    omega = DifferentialForm(1, 0, {(): f_expr}, (var,))
    d_omega = exterior_d(omega)
    integrand = d_omega.coeffs.get((0,), sp.Integer(0))
    int_m = _check_evaluated_integral(
        sp.integrate(integrand, (var, lo, hi)), "∫_M df"
    )
    int_dm = _simplify_form_expr(f_hi - f_lo)

    if exact_zero_check(int_m - int_dm) is not True:
        raise ValueError(
            "No se verificó ∫_a^b df = f(b) − f(a); "
            "comprueba continuidad de f en [a, b]."
        )

    steps = (
        EducationalStep(
            "stokes_ftc_d",
            "Derivada exterior de la 0-forma (FTC)",
            "En dimensión 1, el Teorema de Stokes generalizado se reduce al "
            "Teorema Fundamental del Cálculo: ∫_[a,b] df = f(b) − f(a).",
            rf"\omega = {sp.latex(f_expr)}",
            rf"d\omega = {d_omega.format_latex()}",
        ),
        EducationalStep(
            "stokes_ftc_bulk",
            "Integral en el interior ∫_M dω",
            f"Se integra df respecto de {var.name} entre {lo} y {hi}.",
            rf"\int_{{{sp.latex(lo)}}}^{{{sp.latex(hi)}}} {d_omega.format_latex()}",
            sp.latex(int_m),
        ),
        EducationalStep(
            "stokes_ftc_boundary",
            "Evaluación en la frontera orientada ∂M = {b} − {a}",
            "Se evalúa f(b) − f(a) y se comprueba igualdad exacta con ∫_M dω.",
            rf"f({sp.latex(hi)}) - f({sp.latex(lo)}) = "
            rf"{sp.latex(f_hi)} - {sp.latex(f_lo)}",
            sp.latex(int_dm),
        ),
    )
    related = [
        ResultItem(
            MathPayload(str(int_m), sp.latex(int_m)), "Integral interior ∫_M dω"
        ),
        ResultItem(
            MathPayload(str(int_dm), sp.latex(int_dm)), "Integral frontera ∫_{∂M} ω"
        ),
    ]
    approx = numeric_approx_text(int_m)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación decimal"))
    return VectorWorkedResult(
        canonical_text=str(int_m),
        latex=sp.latex(int_m),
        label="Stokes generalizado (0-forma · FTC)",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
    )


def _stokes_1form_disk(
    omega: DifferentialForm, raw_domain: tuple[Any, ...]
) -> VectorWorkedResult:
    """Caso 1-forma en disco 2D [x0, y0, R] (Teorema de Green)."""
    x0, y0, r_raw = (extract_scalar(item) for item in raw_domain)
    r_pos, r_orig, warnings = _check_positive_radius(r_raw)
    r_var = sp.Symbol("_r", positive=True)
    t_var = sp.Symbol("_t", real=True)

    d_omega = exterior_d(omega)
    disk_map = (x0 + r_var * sp.cos(t_var), y0 + r_var * sp.sin(t_var))
    pulled_dw = pullback(d_omega, disk_map, (_X, _Y), (r_var, t_var))
    bulk_integrand = pulled_dw.coeffs.get((0, 1), sp.Integer(0))
    int_m = _check_evaluated_integral(
        sp.integrate(bulk_integrand, (r_var, 0, r_pos), (t_var, 0, 2 * sp.pi)),
        "∫_M dω en el disco",
    )

    circle_map = (x0 + r_pos * sp.cos(t_var), y0 + r_pos * sp.sin(t_var))
    pulled_w = pullback(omega, circle_map, (_X, _Y), (t_var,))
    boundary_integrand = pulled_w.coeffs.get((0,), sp.Integer(0))
    int_dm = _check_evaluated_integral(
        sp.integrate(boundary_integrand, (t_var, 0, 2 * sp.pi)),
        "∫_{∂M} ω en la circunferencia",
    )

    if r_orig is not None:
        int_m = _simplify_form_expr(int_m.subs(r_pos, r_orig))
        int_dm = _simplify_form_expr(int_dm.subs(r_pos, r_orig))

    if exact_zero_check(int_m - int_dm) is not True:
        raise ValueError(
            "No coincidieron ∫_M dω y ∫_{∂M} ω en el disco (verifica regularidad de ω)."
        )

    steps = (
        EducationalStep(
            "stokes_green_d",
            "Derivada exterior dω en R² (Teorema de Green)",
            "Para ω = P dx + Q dy, dω = (∂Q/∂x − ∂P/∂y) dx∧dy.",
            rf"\omega = {omega.format_latex()}",
            rf"d\omega = {d_omega.format_latex()}",
        ),
        EducationalStep(
            "stokes_green_bulk",
            "Integral de superficie ∫_M dω vía pullback polar",
            "Se aplica el pullback polar (x₀ + r cos t, y₀ + r sen t) "
            "sobre r ∈ [0, R], t ∈ [0, 2π].",
            rf"\iint_M d\omega = \int_0^{{2\pi}}\!\int_0^{{{sp.latex(r_raw)}}} "
            rf"{sp.latex(bulk_integrand)}\,dr\,dt",
            sp.latex(int_m),
        ),
        EducationalStep(
            "stokes_green_boundary",
            "Integral de frontera ∫_{∂M} ω vía pullback en ∂M",
            "Se parametriza positivamente (antihorario) la circunferencia de radio R.",
            rf"\oint_{{\partial M}} \omega = "
            rf"\int_0^{{2\pi}} {sp.latex(boundary_integrand)}\,dt",
            sp.latex(int_dm),
        ),
    )
    related = [
        ResultItem(
            MathPayload(str(int_m), sp.latex(int_m)), "Integral interior ∫_M dω"
        ),
        ResultItem(
            MathPayload(str(int_dm), sp.latex(int_dm)), "Integral frontera ∫_{∂M} ω"
        ),
    ]
    approx = numeric_approx_text(int_m)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación decimal"))
    return VectorWorkedResult(
        canonical_text=str(int_m),
        latex=sp.latex(int_m),
        label="Stokes generalizado (1-forma · Green en disco)",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def _stokes_1form_rectangle(
    omega: DifferentialForm, raw_domain: tuple[Any, ...]
) -> VectorWorkedResult:
    """Caso 1-forma en rectángulo 2D [[x0, x1], [y0, y1]] (Teorema de Green)."""
    x0, x1 = extract_interval(raw_domain[0], name="intervalo x")
    y0, y1 = extract_interval(raw_domain[1], name="intervalo y")
    _check_oriented_interval(x0, x1, "x")
    _check_oriented_interval(y0, y1, "y")

    d_omega = exterior_d(omega)
    density = d_omega.coeffs.get((0, 1), sp.Integer(0))
    int_m = _check_evaluated_integral(
        sp.integrate(density, (_X, x0, x1), (_Y, y0, y1)),
        "∫_M dω en el rectángulo",
    )

    t_var = sp.Symbol("_t", real=True)
    edges = (
        ((t_var, y0), x0, x1, 1),
        ((x1, t_var), y0, y1, 1),
        ((t_var, y1), x0, x1, -1),
        ((x0, t_var), y0, y1, -1),
    )
    boundary_sum = sp.Integer(0)
    for edge_map, a_lim, b_lim, sign in edges:
        pulled_edge = pullback(omega, edge_map, (_X, _Y), (t_var,))
        e_integrand = pulled_edge.coeffs.get((0,), sp.Integer(0))
        edge_val = _check_evaluated_integral(
            sp.integrate(e_integrand, (t_var, a_lim, b_lim)),
            "arista de ∂M",
        )
        boundary_sum = boundary_sum + sign * edge_val
    int_dm = _simplify_form_expr(boundary_sum)

    if exact_zero_check(int_m - int_dm) is not True:
        raise ValueError(
            "No coincidieron ∫_M dω y ∫_{∂M} ω en el rectángulo."
        )

    steps = (
        EducationalStep(
            "stokes_rect_d",
            "Derivada exterior dω en R² (Teorema de Green)",
            "Se calcula dω = (∂Q/∂x − ∂P/∂y) dx∧dy.",
            rf"\omega = {omega.format_latex()}",
            rf"d\omega = {d_omega.format_latex()}",
        ),
        EducationalStep(
            "stokes_rect_bulk",
            "Integral doble ∫_M dω sobre el rectángulo",
            f"Se integra sobre [{x0}, {x1}] × [{y0}, {y1}].",
            rf"\int_{{{sp.latex(y0)}}}^{{{sp.latex(y1)}}}\!"
            rf"\int_{{{sp.latex(x0)}}}^{{{sp.latex(x1)}}} "
            rf"{sp.latex(density)}\,dx\,dy",
            sp.latex(int_m),
        ),
        EducationalStep(
            "stokes_rect_boundary",
            "Integral de línea ∫_{∂M} ω por los 4 bordes orientados",
            "Se suman los pullbacks en sentido antihorario "
            "(inferior, derecho, superior, izquierdo).",
            r"\oint_{\partial M} \omega = \int_{C_1}\omega + \int_{C_2}\omega "
            r"+ \int_{C_3}\omega + \int_{C_4}\omega",
            sp.latex(int_dm),
        ),
    )
    related = [
        ResultItem(
            MathPayload(str(int_m), sp.latex(int_m)), "Integral interior ∫_M dω"
        ),
        ResultItem(
            MathPayload(str(int_dm), sp.latex(int_dm)), "Integral frontera ∫_{∂M} ω"
        ),
    ]
    approx = numeric_approx_text(int_m)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación decimal"))
    return VectorWorkedResult(
        canonical_text=str(int_m),
        latex=sp.latex(int_m),
        label="Stokes generalizado (1-forma · Green en rectángulo)",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
    )


def _stokes_2form_ball(
    omega: DifferentialForm, raw_domain: tuple[Any, ...]
) -> VectorWorkedResult:
    """Caso 2-forma en bola 3D [R] o [x0, y0, z0, R] (Teorema de Gauss)."""
    if len(raw_domain) == 1:
        x0 = y0 = z0 = sp.Integer(0)
        r_raw = extract_scalar(raw_domain[0])
    else:
        x0, y0, z0, r_raw = (extract_scalar(item) for item in raw_domain)

    r_pos, r_orig, warnings = _check_positive_radius(r_raw)
    r_var = sp.Symbol("_r", positive=True)
    p_var = sp.Symbol("_p", real=True)
    t_var = sp.Symbol("_t", real=True)

    d_omega = exterior_d(omega)
    ball_map = (
        x0 + r_var * sp.sin(p_var) * sp.cos(t_var),
        y0 + r_var * sp.sin(p_var) * sp.sin(t_var),
        z0 + r_var * sp.cos(p_var),
    )
    pulled_dw = pullback(d_omega, ball_map, (_X, _Y, _Z), (r_var, p_var, t_var))
    vol_integrand = pulled_dw.coeffs.get((0, 1, 2), sp.Integer(0))
    int_m = _check_evaluated_integral(
        sp.integrate(
            vol_integrand, (r_var, 0, r_pos), (p_var, 0, sp.pi), (t_var, 0, 2 * sp.pi)
        ),
        "∫_M dω en la bola",
    )

    sphere_map = (
        x0 + r_pos * sp.sin(p_var) * sp.cos(t_var),
        y0 + r_pos * sp.sin(p_var) * sp.sin(t_var),
        z0 + r_pos * sp.cos(p_var),
    )
    pulled_w = pullback(omega, sphere_map, (_X, _Y, _Z), (p_var, t_var))
    surf_integrand = pulled_w.coeffs.get((0, 1), sp.Integer(0))
    int_dm = _check_evaluated_integral(
        sp.integrate(surf_integrand, (p_var, 0, sp.pi), (t_var, 0, 2 * sp.pi)),
        "∫_{∂M} ω en la esfera",
    )

    if r_orig is not None:
        int_m = _simplify_form_expr(int_m.subs(r_pos, r_orig))
        int_dm = _simplify_form_expr(int_dm.subs(r_pos, r_orig))

    if exact_zero_check(int_m - int_dm) is not True:
        raise ValueError(
            "No coincidieron ∫_M dω y ∫_{∂M} ω en la bola 3D."
        )

    steps = (
        EducationalStep(
            "stokes_gauss_ball_d",
            "Derivada exterior dω en R³ (Teorema de Gauss)",
            "Para ω = A dy∧dz + B dz∧dx + C dx∧dy, dω = (∇·F) dx∧dy∧dz.",
            rf"\omega = {omega.format_latex()}",
            rf"d\omega = {d_omega.format_latex()}",
        ),
        EducationalStep(
            "stokes_gauss_ball_bulk",
            "Integral de volumen ∫_M dω vía pullback esférico",
            "Se evalúa el pullback esférico sobre r ∈ [0, R], φ ∈ [0, π], θ ∈ [0, 2π].",
            rf"\iiint_M d\omega = \int_0^{{2\pi}}\!\int_0^{{\pi}}\!"
            rf"\int_0^{{{sp.latex(r_raw)}}} {sp.latex(vol_integrand)}"
            r"\,dr\,d\varphi\,d\theta",
            sp.latex(int_m),
        ),
        EducationalStep(
            "stokes_gauss_ball_boundary",
            "Flujo en la esfera frontera ∫_{∂M} ω",
            "Se calcula el pullback de ω sobre la esfera orientada hacia afuera.",
            rf"\iint_{{\partial M}} \omega = \int_0^{{2\pi}}\!\int_0^{{\pi}} "
            rf"{sp.latex(surf_integrand)}\,d\varphi\,d\theta",
            sp.latex(int_dm),
        ),
    )
    related = [
        ResultItem(MathPayload(str(int_m), sp.latex(int_m)), "Integral volumen ∫_M dω"),
        ResultItem(
            MathPayload(str(int_dm), sp.latex(int_dm)), "Flujo frontera ∫_{∂M} ω"
        ),
    ]
    approx = numeric_approx_text(int_m)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación decimal"))
    return VectorWorkedResult(
        canonical_text=str(int_m),
        latex=sp.latex(int_m),
        label="Stokes generalizado (2-forma · Gauss en bola)",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
        warnings=warnings,
    )


def _stokes_2form_box(
    omega: DifferentialForm, raw_domain: tuple[Any, ...]
) -> VectorWorkedResult:
    """Caso 2-forma en caja 3D [[x0, x1], [y0, y1], [z0, z1]] (Teorema de Gauss)."""
    x0, x1 = extract_interval(raw_domain[0], name="intervalo x")
    y0, y1 = extract_interval(raw_domain[1], name="intervalo y")
    z0, z1 = extract_interval(raw_domain[2], name="intervalo z")
    _check_oriented_interval(x0, x1, "x")
    _check_oriented_interval(y0, y1, "y")
    _check_oriented_interval(z0, z1, "z")

    d_omega = exterior_d(omega)
    density = d_omega.coeffs.get((0, 1, 2), sp.Integer(0))
    int_m = _check_evaluated_integral(
        sp.integrate(density, (_X, x0, x1), (_Y, y0, y1), (_Z, z0, z1)),
        "∫_M dω en la caja 3D",
    )

    u_var = sp.Symbol("_u", real=True)
    v_var = sp.Symbol("_v", real=True)
    faces = (
        ((x1, u_var, v_var), y0, y1, z0, z1, 1),
        ((x0, u_var, v_var), y0, y1, z0, z1, -1),
        ((v_var, y1, u_var), z0, z1, x0, x1, 1),
        ((v_var, y0, u_var), z0, z1, x0, x1, -1),
        ((u_var, v_var, z1), x0, x1, y0, y1, 1),
        ((u_var, v_var, z0), x0, x1, y0, y1, -1),
    )
    flux_sum = sp.Integer(0)
    for face_map, u0, u1, v0, v1, sign in faces:
        pulled_face = pullback(omega, face_map, (_X, _Y, _Z), (u_var, v_var))
        f_integrand = pulled_face.coeffs.get((0, 1), sp.Integer(0))
        face_val = _check_evaluated_integral(
            sp.integrate(f_integrand, (u_var, u0, u1), (v_var, v0, v1)),
            "cara de ∂M",
        )
        flux_sum = flux_sum + sign * face_val
    int_dm = _simplify_form_expr(flux_sum)

    if exact_zero_check(int_m - int_dm) is not True:
        raise ValueError(
            "No coincidieron ∫_M dω y ∫_{∂M} ω en la caja 3D."
        )

    steps = (
        EducationalStep(
            "stokes_gauss_box_d",
            "Derivada exterior dω en R³ (Teorema de Gauss)",
            "Se calcula dω = (∂A/∂x + ∂B/∂y + ∂C/∂z) dx∧dy∧dz.",
            rf"\omega = {omega.format_latex()}",
            rf"d\omega = {d_omega.format_latex()}",
        ),
        EducationalStep(
            "stokes_gauss_box_bulk",
            "Integral triple ∫_M dω sobre la caja",
            f"Se integra en [{x0}, {x1}] × [{y0}, {y1}] × [{z0}, {z1}].",
            rf"\iiint_M {sp.latex(density)}\,dx\,dy\,dz",
            sp.latex(int_m),
        ),
        EducationalStep(
            "stokes_gauss_box_boundary",
            "Flujo total ∫_{∂M} ω por las 6 caras orientadas hacia afuera",
            "Se suman los pullbacks de ω sobre las seis caras de la frontera ∂M.",
            r"\iint_{\partial M} \omega = \sum_{i=1}^{6} \iint_{S_i} \omega",
            sp.latex(int_dm),
        ),
    )
    related = [
        ResultItem(MathPayload(str(int_m), sp.latex(int_m)), "Integral volumen ∫_M dω"),
        ResultItem(
            MathPayload(str(int_dm), sp.latex(int_dm)), "Flujo frontera ∫_{∂M} ω"
        ),
    ]
    approx = numeric_approx_text(int_m)
    if approx is not None:
        related.append(ResultItem(MathPayload(approx, approx), "Aproximación decimal"))
    return VectorWorkedResult(
        canonical_text=str(int_m),
        latex=sp.latex(int_m),
        label="Stokes generalizado (2-forma · Gauss en caja)",
        steps=steps,
        related=tuple(related),
        verification=VERIFIED_OK,
    )


def op_generalized_stokes(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Verifica `∫_{∂M} ω = ∫_M dω` para 0-formas, 1-formas y 2-formas orientables."""
    raw_form, raw_domain = require_items(
        value,
        2,
        "Usa [f, [x, a, b]], [[P, Q], [x0, y0, R]], [[P, Q], [[x0, x1], [y0, y1]]], "
        "[[A, B, C], [R]] o [[A, B, C], [[x0, x1], [y0, y1], [z0, z1]]].",
    )
    if not isinstance(raw_domain, tuple):
        raise ValueError(
            "El dominio M debe especificarse como una lista estructurada."
        )

    # 0-forma en intervalo 1D (FTC): [f_expr, [x, a, b]]
    if not isinstance(raw_form, tuple):
        f_expr = extract_scalar(raw_form)
        if len(raw_domain) != 3:
            raise NotImplementedError(
                "Solo se admite una 0-forma sobre un intervalo orientado [x, a, b]."
            )
        return _stokes_0form(f_expr, raw_domain)

    # 1-forma en disco o rectángulo 2D (Green)
    if len(raw_form) == 2:
        p_c, q_c = (extract_scalar(item) for item in raw_form)
        omega_1 = DifferentialForm.from_components(2, 1, (p_c, q_c), (_X, _Y))
        if len(raw_domain) == 3 and not any(
            isinstance(item, tuple) for item in raw_domain
        ):
            return _stokes_1form_disk(omega_1, raw_domain)
        if len(raw_domain) == 2 and all(isinstance(item, tuple) for item in raw_domain):
            return _stokes_1form_rectangle(omega_1, raw_domain)
        raise NotImplementedError(
            "Dominio no orientable o no soportado para 1-forma en R² "
            "(usa disco [x0, y0, R] o rectángulo [[x0, x1], [y0, y1]])."
        )

    # 2-forma en bola o caja 3D (Gauss)
    if len(raw_form) == 3:
        a_c, b_c, c_c = (extract_scalar(item) for item in raw_form)
        omega_2 = DifferentialForm.from_components(3, 2, (a_c, b_c, c_c), (_X, _Y, _Z))
        if len(raw_domain) in (1, 4) and not any(
            isinstance(item, tuple) for item in raw_domain
        ):
            return _stokes_2form_ball(omega_2, raw_domain)
        if len(raw_domain) == 3 and all(isinstance(item, tuple) for item in raw_domain):
            return _stokes_2form_box(omega_2, raw_domain)
        raise NotImplementedError(
            "Dominio no orientable o no soportado para 2-forma en R³ "
            "(usa bola [R] o caja [[x0, x1], [y0, y1], [z0, z1]])."
        )

    raise NotImplementedError(
        "Variedad o grado de forma no soportado (o no orientable) "
        "en Stokes generalizado."
    )
