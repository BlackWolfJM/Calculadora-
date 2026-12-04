"""Inspector simbólico de identidades vectoriales de Maxwell (ADV-03).

Evalúa exactamente las cuatro identidades diferenciales de Maxwell para campos
(E, B) en vacío o con fuentes (ρ, J). No resuelve EDP electromagnéticas generales.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from src.domain.math_types.typed_input import (
    VectorWorkedResult,
    exact_zero_check,
    extract_scalar,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
)
from src.domain.responses import MathPayload, ResultItem
from src.domain.steps import EducationalStep

VERIFIED_OK = "Verificado matemáticamente con éxito."
SCOPE_DISCLAIMER = (
    "Inspector simbólico de identidades de Maxwell "
    "(no es un solucionador general de EDP electromagnéticas)."
)

_X = sp.Symbol("x", real=True)
_Y = sp.Symbol("y", real=True)
_Z = sp.Symbol("z", real=True)
_T = sp.Symbol("t", real=True)
_C = sp.Symbol("c", real=True)
_SPACETIME = frozenset({_X, _Y, _Z, _T})

EPS0 = sp.Symbol("epsilon_0", positive=True)
MU0 = sp.Symbol("mu_0", positive=True)


def _simplify_em(expr: sp.Expr) -> sp.Expr:
    val = sp.simplify(expr)
    if val.has(sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh):
        val = sp.simplify(sp.trigsimp(val))
    return val


def _div_3d(field: sp.Matrix) -> sp.Expr:
    return _simplify_em(
        sp.diff(field[0], _X) + sp.diff(field[1], _Y) + sp.diff(field[2], _Z)
    )


def _curl_3d(field: sp.Matrix) -> sp.Matrix:
    return sp.Matrix(
        [
            _simplify_em(sp.diff(field[2], _Y) - sp.diff(field[1], _Z)),
            _simplify_em(sp.diff(field[0], _Z) - sp.diff(field[2], _X)),
            _simplify_em(sp.diff(field[1], _X) - sp.diff(field[0], _Y)),
        ]
    )


def _diff_t(field: sp.Matrix) -> sp.Matrix:
    return sp.Matrix([_simplify_em(sp.diff(comp, _T)) for comp in field])


def _scalar_residual_status(expr: sp.Expr) -> str:
    """Clasifica un residuo escalar en 'satisfied', 'conditional' o 'violated'."""
    simp = _simplify_em(expr)
    if exact_zero_check(simp) is True:
        return "satisfied"
    syms = simp.free_symbols
    if syms and syms.isdisjoint(_SPACETIME) and exact_zero_check(simp) is None:
        return "conditional"
    return "violated"


def _vector_residual_status(vec: sp.Matrix) -> str:
    """Clasifica un residuo vectorial 3D."""
    statuses = [_scalar_residual_status(comp) for comp in vec]
    if all(s == "satisfied" for s in statuses):
        return "satisfied"
    if any(s == "violated" for s in statuses):
        return "violated"
    return "conditional"


def _status_tag(state: str) -> str:
    if state == "satisfied":
        return "satisfecha"
    if state == "conditional":
        return "condicional"
    return "violada"


def op_maxwell_inspector(value: Any, _params: dict[str, Any]) -> VectorWorkedResult:
    """Inspecciona los 4 residuos simbólicos de las ecuaciones de Maxwell."""
    if not isinstance(value, tuple) or len(value) not in (2, 4):
        raise ValueError(
            "Usa [E, B] para verificación en vacío o [E, B, rho, J] con fuentes."
        )

    vacuum_mode = len(value) == 2
    e_vec = extract_vector(value[0], allowed_dims=(3,), name="campo eléctrico E")
    b_vec = extract_vector(value[1], allowed_dims=(3,), name="campo magnético B")

    if vacuum_mode:
        rho_given: sp.Expr = sp.Integer(0)
        j_given = sp.Matrix([0, 0, 0])
    else:
        rho_given = extract_scalar(value[2])
        j_given = extract_vector(
            value[3], allowed_dims=(3,), name="densidad de corriente J"
        )

    all_symbols: set[sp.Basic] = set()
    for expr in (*e_vec, *b_vec, rho_given, *j_given):
        all_symbols.update(expr.free_symbols)
    use_c_relation = _C in all_symbols
    mu0_eps0: sp.Expr = sp.Integer(1) / (_C**2) if use_c_relation else MU0 * EPS0

    # 1. Ley de Gauss eléctrica: div(E) - rho / eps0 = 0
    div_e = _div_3d(e_vec)
    implied_rho = _simplify_em(EPS0 * div_e)
    r_gauss_e = _simplify_em(div_e - rho_given / EPS0)
    st_gauss_e = _scalar_residual_status(r_gauss_e)

    # 2. Ley de Gauss magnética: div(B) = 0
    div_b = _div_3d(b_vec)
    r_gauss_b = div_b
    st_gauss_b = _scalar_residual_status(r_gauss_b)

    # 3. Ley de Faraday: curl(E) + dB/dt = 0
    curl_e = _curl_3d(e_vec)
    db_dt = _diff_t(b_vec)
    r_faraday = (curl_e + db_dt).applyfunc(_simplify_em)
    st_faraday = _vector_residual_status(r_faraday)

    # 4. Ley de Ampère-Maxwell: curl(B) - mu0*J - mu0*eps0*dE/dt = 0
    curl_b = _curl_3d(b_vec)
    de_dt = _diff_t(e_vec)
    implied_mu0_j = (curl_b - mu0_eps0 * de_dt).applyfunc(_simplify_em)
    r_ampere = (curl_b - MU0 * j_given - mu0_eps0 * de_dt).applyfunc(_simplify_em)
    st_ampere = _vector_residual_status(r_ampere)

    checks = (
        ("Gauss eléctrica", st_gauss_e, str(r_gauss_e), sp.latex(r_gauss_e)),
        ("Gauss magnética", st_gauss_b, str(r_gauss_b), sp.latex(r_gauss_b)),
        (
            "Faraday",
            st_faraday,
            format_vector_canonical(r_faraday),
            format_vector_latex(r_faraday),
        ),
        (
            "Ampère-Maxwell",
            st_ampere,
            format_vector_canonical(r_ampere),
            format_vector_latex(r_ampere),
        ),
    )

    satisfied_count = sum(1 for _, st, _, _ in checks if st == "satisfied")
    violated = [name for name, st, _, _ in checks if st == "violated"]
    conditional = [name for name, st, _, _ in checks if st == "conditional"]

    warnings: list[str] = [SCOPE_DISCLAIMER]
    if st_gauss_b == "violated":
        warnings.append(
            f"Viola la ley de Gauss magnética (no existen monopolos magnéticos): "
            f"∇·B = {r_gauss_b} ≠ 0."
        )
    if st_gauss_e == "violated":
        warnings.append(
            f"Residuo no nulo en ley de Gauss eléctrica: ∇·E − ρ/ε₀ = {r_gauss_e}."
        )
    if st_faraday == "violated":
        warnings.append(
            f"Viola la ley de Faraday: ∇×E + ∂B/∂t = "
            f"{format_vector_canonical(r_faraday)} ≠ (0, 0, 0)."
        )
    if st_ampere == "violated":
        warnings.append(
            f"Residuo no nulo en Ampère-Maxwell: "
            f"{format_vector_canonical(r_ampere)} ≠ (0, 0, 0)."
        )
    if conditional:
        warnings.append(
            "Ecuaciones condicionales dependientes de parámetros: "
            + ", ".join(conditional)
            + "."
        )

    if satisfied_count == 4:
        summary_txt = "Consistente con Maxwell (4/4 ecuaciones satisfechas)"
        summary_tex = r"\text{Consistente con Maxwell (4/4 ecuaciones satisfechas)}"
        verification = VERIFIED_OK
    elif violated:
        failed_list = ", ".join(violated)
        summary_txt = (
            f"Inconsistente con Maxwell ({satisfied_count}/4; falla: {failed_list})"
        )
        summary_tex = (
            rf"\text{{Inconsistente con Maxwell ({satisfied_count}/4; "
            rf"falla: {failed_list})}}"
        )
        verification = "Se detectaron residuos no nulos en las ecuaciones de Maxwell."
    else:
        cond_list = ", ".join(conditional)
        summary_txt = (
            f"Condicional ({satisfied_count}/4 exactas; condicional: {cond_list})"
        )
        summary_tex = (
            rf"\text{{Condicional ({satisfied_count}/4 exactas; "
            rf"condicional: {cond_list})}}"
        )
        verification = "Cumplimiento condicional según los parámetros simbólicos."

    const_tex = r"\frac{1}{c^{2}}" if use_c_relation else r"\mu_{0}\epsilon_{0}"
    mode_tex = (
        r"\text{Modo: vacío}"
        if vacuum_mode
        else r"\text{Modo: con fuentes } (\rho, \mathbf{J})"
    )
    faraday_tag = _status_tag(st_faraday)
    ampere_tag = _status_tag(st_ampere)
    steps = (
        EducationalStep(
            "maxwell_scope",
            "Alcance del inspector y campos de entrada",
            SCOPE_DISCLAIMER,
            rf"\mathbf{{E}} = {format_vector_latex(e_vec)},\quad "
            rf"\mathbf{{B}} = {format_vector_latex(b_vec)}",
            mode_tex,
        ),
        EducationalStep(
            "maxwell_gauss_e",
            "1. Ley de Gauss eléctrica (∇·E − ρ/ε₀)",
            f"Estado: {_status_tag(st_gauss_e)}. "
            f"Densidad implícita ρ = ε₀(∇·E) = {implied_rho}.",
            rf"\nabla \cdot \mathbf{{E}} - \frac{{\rho}}{{\epsilon_{{0}}}} = "
            rf"{sp.latex(r_gauss_e)}",
            rf"{sp.latex(r_gauss_e)} \quad (\text{{{_status_tag(st_gauss_e)}}})",
        ),
        EducationalStep(
            "maxwell_gauss_b",
            "2. Ley de Gauss magnética (∇·B = 0)",
            f"Estado: {_status_tag(st_gauss_b)}.",
            rf"\nabla \cdot \mathbf{{B}} = {sp.latex(r_gauss_b)}",
            rf"{sp.latex(r_gauss_b)} \quad (\text{{{_status_tag(st_gauss_b)}}})",
        ),
        EducationalStep(
            "maxwell_faraday",
            "3. Ley de Faraday (∇×E + ∂B/∂t = 0)",
            f"Estado: {faraday_tag}.",
            r"\nabla \times \mathbf{E} + \frac{\partial \mathbf{B}}{\partial t} = "
            rf"{format_vector_latex(curl_e)} + {format_vector_latex(db_dt)}",
            rf"{format_vector_latex(r_faraday)} \quad (\text{{{faraday_tag}}})",
        ),
        EducationalStep(
            "maxwell_ampere",
            "4. Ley de Ampère–Maxwell (∇×B − μ₀J − μ₀ε₀ ∂E/∂t = 0)",
            f"Estado: {ampere_tag}."
            + (" Usando relación c² = 1/(μ₀ε₀)." if use_c_relation else ""),
            rf"\nabla \times \mathbf{{B}} - \mu_{{0}}\mathbf{{J}} - "
            rf"{const_tex}\frac{{\partial \mathbf{{E}}}}{{\partial t}}",
            rf"{format_vector_latex(r_ampere)} \quad (\text{{{ampere_tag}}})",
        ),
    )

    related = [
        ResultItem(
            MathPayload(
                f"{r_gauss_e} ({_status_tag(st_gauss_e)})",
                rf"{sp.latex(r_gauss_e)}\;(\text{{{_status_tag(st_gauss_e)}}})",
            ),
            "Gauss eléctrica (∇·E − ρ/ε₀)",
        ),
        ResultItem(
            MathPayload(
                f"{r_gauss_b} ({_status_tag(st_gauss_b)})",
                rf"{sp.latex(r_gauss_b)}\;(\text{{{_status_tag(st_gauss_b)}}})",
            ),
            "Gauss magnética (∇·B)",
        ),
        ResultItem(
            MathPayload(
                f"{format_vector_canonical(r_faraday)} ({_status_tag(st_faraday)})",
                rf"{format_vector_latex(r_faraday)}\;(\text{{{_status_tag(st_faraday)}}})",
            ),
            "Faraday (∇×E + ∂B/∂t)",
        ),
        ResultItem(
            MathPayload(
                f"{format_vector_canonical(r_ampere)} ({_status_tag(st_ampere)})",
                rf"{format_vector_latex(r_ampere)}\;(\text{{{_status_tag(st_ampere)}}})",
            ),
            "Ampère–Maxwell (∇×B − μ₀J − μ₀ε₀∂E/∂t)",
        ),
    ]
    if vacuum_mode:
        related.append(
            ResultItem(
                MathPayload(str(implied_rho), sp.latex(implied_rho)),
                "Densidad de carga implícita ρ = ε₀(∇·E)",
            )
        )
        related.append(
            ResultItem(
                MathPayload(
                    format_vector_canonical(implied_mu0_j),
                    format_vector_latex(implied_mu0_j),
                ),
                "Corriente implícita μ₀J = ∇×B − μ₀ε₀∂E/∂t",
            )
        )

    return VectorWorkedResult(
        canonical_text=summary_txt,
        latex=summary_tex,
        label="Inspector de identidades de Maxwell",
        steps=steps,
        related=tuple(related),
        verification=verification,
        warnings=tuple(warnings),
    )
