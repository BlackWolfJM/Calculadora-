"""Pasos didácticos minuciosos para ecuaciones lineales reales y reducibles.

Depende solamente de SymPy y del contrato EducationalStep existente.
No analiza texto del usuario: recibe exclusivamente expresiones ya validadas.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lcm

import sympy as sp

from src.domain.steps import EducationalStep, StepCoverage


@dataclass(frozen=True)
class LinearTrace:
    steps: tuple[EducationalStep, ...]
    coverage: StepCoverage
    conditional_latex: str | None = None
    conditional_text: str | None = None


def _eq(left: sp.Expr, right: sp.Expr) -> str:
    """No permitir que SymPy reduzca una igualdad a True/False al mostrarla."""
    return sp.latex(sp.Eq(left, right, evaluate=False))


def _child(
    code: str, name: str, text: str, before: str, after: str
) -> EducationalStep:
    return EducationalStep(code, name, text, before, after)


def _exact_decimal(expr: sp.Expr) -> sp.Expr:
    """La traza educativa interpreta Float como decimal finito (no binario)."""
    doubles = {n: sp.Rational(str(n)) for n in expr.atoms(sp.Float)}
    return expr.xreplace(doubles) if doubles else expr


def _numeric_denominators_lcm(left: sp.Expr, right: sp.Expr) -> int:
    """Calcula el m.c.m. positivo de denominadores enteros explícitos."""
    denoms: list[int] = []
    for expr in (left, right):
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Rational) and node.q > 1:
                denoms.append(int(node.q))
            elif (
                isinstance(node, sp.Pow)
                and node.exp == -1
                and isinstance(node.base, sp.Integer)
                and int(node.base) != 0
            ):
                denoms.append(abs(int(node.base)))
    if not denoms:
        return 1
    result = 1
    for value in denoms:
        result = lcm(result, value)
    return result


def _has_higher_degree_power(expr: sp.Expr, variable: sp.Symbol) -> bool:
    """Detecta potencias explícitas de grado >= 2 sobre la incógnita."""
    for node in sp.preorder_traversal(expr):
        if (
            isinstance(node, sp.Pow)
            and node.base == variable
            and isinstance(node.exp, sp.Integer)
            and int(node.exp) >= 2
        ):
            return True
    return False


def _distribution_steps(expr: sp.Expr, side: str) -> list[EducationalStep]:
    out: list[EducationalStep] = []
    seen: set[str] = set()
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Mul) or not any(
            term.is_Add for term in node.args
        ):
            continue
        expanded = sp.expand_mul(node)
        if expanded == node:
            continue
        key = sp.srepr(node)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            _child(
                f"lineal_dist_{side}_{len(out) + 1}",
                f"Aplicar distributiva ({side})",
                (
                    "Multiplicamos cada término dentro del paréntesis por el "
                    "factor exterior."
                ),
                sp.latex(node),
                sp.latex(expanded),
            )
        )
    return out


def _balanced_moves(
    left: sp.Expr, right: sp.Expr, variable: sp.Symbol
) -> list[EducationalStep]:
    """Explicita traslados del término variable y luego de las constantes."""
    try:
        left_poly = sp.Poly(sp.expand(left.doit()), variable)
        right_poly = sp.Poly(sp.expand(right.doit()), variable)
        if any(
            p.degree() not in (sp.S.NegativeInfinity, 0, 1)
            for p in (left_poly, right_poly)
        ):
            return []
    except (sp.PolynomialError, ValueError, TypeError):
        return []
    al = sp.simplify(left_poly.coeff_monomial(variable))
    bl = sp.simplify(left_poly.coeff_monomial(1))
    ar = sp.simplify(right_poly.coeff_monomial(variable))
    br = sp.simplify(right_poly.coeff_monomial(1))
    results: list[EducationalStep] = []
    if ar != 0:
        move = sp.Mul(ar, variable, evaluate=False)
        before = (
            rf"{sp.latex(left)}-({sp.latex(move)})="
            rf"{sp.latex(right)}-({sp.latex(move)})"
        )
        after = _eq(sp.expand((al - ar) * variable + bl), br)
        results.append(
            _child(
                "lineal_move_variable",
                "Restar el término variable en ambos miembros",
                (
                    "Restamos el mismo término con la incógnita en ambos "
                    "lados y simplificamos."
                ),
                before,
                after,
            )
        )
    if br != 0:
        right_tex = sp.latex(br)
        left_after_var = sp.expand((al - ar) * variable + bl)
        results.append(
            _child(
                "lineal_move_constant",
                "Restar la constante en ambos miembros",
                "Restamos el mismo término independiente en ambos miembros.",
                (
                    rf"{sp.latex(left_after_var)}-({right_tex})="
                    rf"{right_tex}-({right_tex})"
                ),
                _eq(sp.expand(left_after_var - br), sp.S.Zero),
            )
        )
    return results


def _has_unsafe_power_expansion(expr: sp.Expr) -> bool:
    """Evita expansiones combinatorias costosas como (x + a + b + c + d)^10."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and node.base.is_Add:
            exp = node.exp
            if exp.is_Integer and abs(int(exp)) > 6:
                return True
    return False


def _has_non_finite(expr: sp.Expr) -> bool:
    """Detecta valores no finitos (zoo, nan, oo, -oo) antes de construir Poly."""
    return bool(expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo))


def _strip_zero_leading_coeffs(
    expr: sp.Expr, variable: sp.Symbol
) -> tuple[sp.Poly, sp.Expr] | None:
    """Construye Poly y simplifica coeficientes que sean simbólicamente cero."""
    try:
        poly = sp.Poly(expr, variable)
    except (sp.PolynomialError, ValueError, TypeError):
        return None
    if poly.degree() in (sp.S.NegativeInfinity, 0, 1):
        return poly, expr
    if poly.degree() > 4:
        return None
    coeffs = [sp.simplify(c) for c in poly.all_coeffs()]
    deg = poly.degree()
    rebuilt = sum(
        c * (variable ** (deg - idx))
        for idx, c in enumerate(coeffs)
        if c != 0
    )
    rebuilt_expr = sp.sympify(rebuilt) if rebuilt != 0 else sp.S.Zero
    try:
        return sp.Poly(rebuilt_expr, variable), rebuilt_expr
    except (sp.PolynomialError, ValueError, TypeError):
        return None


def build_linear_trace(
    left: sp.Expr,
    right: sp.Expr,
    variable: sp.Symbol,
    original_domain: sp.Set,
    solver_set: sp.Set,
) -> LinearTrace | None:
    """Genera una traza solo si el numerador del residual es de grado <= 1.

    Para denominadores variables se impone el dominio original antes de
    interpretar el numerador como una ecuación equivalente.
    """
    if not isinstance(left, sp.Expr) or not isinstance(right, sp.Expr):
        return None
    if _has_unsafe_power_expansion(left) or _has_unsafe_power_expansion(right):
        return None
    left0, right0 = left, right
    left, right = _exact_decimal(left), _exact_decimal(right)
    eval_diff = left.doit() - right.doit()
    if _has_non_finite(eval_diff):
        return None
    numeric_lcm = _numeric_denominators_lcm(left, right)
    together = sp.together(eval_diff)
    if _has_non_finite(together):
        return None
    cancelled = sp.cancel(together)
    if _has_non_finite(cancelled):
        return None
    orig_denom = sp.fraction(together)[1]
    numerator, denominator = sp.fraction(cancelled)
    param_denom = (
        orig_denom
        if orig_denom != 1
        and not orig_denom.has(variable)
        and bool(orig_denom.free_symbols)
        else denominator
        if denominator != 1
        and not denominator.has(variable)
        and bool(denominator.free_symbols)
        else sp.S.One
    )
    if numeric_lcm > 1 and not denominator.has(variable) and param_denom == 1:
        scaled_num = sp.expand(numeric_lcm * cancelled)
        stripped = _strip_zero_leading_coeffs(scaled_num, variable)
        if stripped is None:
            return None
        poly, numerator = stripped
    else:
        stripped = _strip_zero_leading_coeffs(sp.expand(numerator), variable)
        if stripped is None:
            return None
        poly, numerator = stripped
    if poly.degree() not in (sp.S.NegativeInfinity, 0, 1):
        return None

    coef_a = sp.simplify(poly.coeff_monomial(variable))
    coef_b = sp.simplify(poly.coeff_monomial(1))
    standard = sp.expand(coef_a * variable + coef_b)
    original_tex = _eq(left0, right0)
    standard_tex = _eq(standard, sp.S.Zero)
    domain_tex = sp.latex(original_domain)
    extra_params = sorted(
        (left.free_symbols | right.free_symbols) - {variable},
        key=lambda sym: sym.name,
    )

    standard_sub: list[EducationalStep] = []
    if original_domain != sp.S.Reals:
        standard_sub.append(
            _child(
                "lineal_original_domain",
                "Conservar el dominio original",
                (
                    "Expresión reducible sobre su dominio inicial: las "
                    "simplificaciones posteriores no pueden recuperar valores "
                    "prohibidos."
                ),
                original_tex,
                rf"D={domain_tex}",
            )
        )

    if (
        (_has_higher_degree_power(left0, variable)
         or _has_higher_degree_power(right0, variable))
        and not denominator.has(variable)
        and sp.fraction(together)[1] == 1
    ):
        standard_sub.append(
            _child(
                "lineal_cancel_higher_degree",
                "Reducir términos de grado superior que se cancelan",
                (
                    "Los términos de grado mayor o igual que 2 se anulan "
                    "entre sí, dejando una ecuación lineal equivalente."
                ),
                original_tex,
                _eq(sp.expand(left), sp.expand(right)),
            )
        )

    standard_sub.extend(_distribution_steps(left, "izquierdo"))
    standard_sub.extend(_distribution_steps(right, "derecho"))

    if together != cancelled:
        original_denominator = sp.fraction(together)[1]
        cancelled_rational = original_denominator.has(variable)
        if cancelled_rational or numeric_lcm == 1:
            standard_sub.append(
                _child(
                    "lineal_simplify_residual",
                    (
                        "Cancelar factores conservando el dominio"
                        if cancelled_rational
                        else "Desarrollar y simplificar el residual"
                    ),
                    (
                        "Cancelamos factores únicamente en el dominio permitido."
                        if cancelled_rational
                        else "Desarrollamos y reducimos la expresión algebraica."
                    ),
                    rf"{sp.latex(together)}=0",
                    rf"{sp.latex(cancelled)}=0\quad "
                    rf"({sp.latex(variable)}\in {domain_tex})",
                )
            )

    work_left, work_right = left, right
    if numeric_lcm > 1 and not denominator.has(variable):
        cleared_left = sp.expand(numeric_lcm * left)
        cleared_right = sp.expand(numeric_lcm * right)
        standard_sub.append(
            _child(
                "lineal_clear_denominator",
                "Eliminar denominadores con el m.c.m.",
                (
                    f"Multiplicamos ambos miembros por el m.c.m. de los "
                    f"denominadores (m.c.m. = {numeric_lcm}, distinto de cero) "
                    f"para eliminar las fracciones conservando la equivalencia."
                ),
                (
                    rf"{numeric_lcm}\left({sp.latex(left)}\right)="
                    rf"{numeric_lcm}\left({sp.latex(right)}\right)"
                ),
                _eq(cleared_left, cleared_right),
            )
        )
        work_left, work_right = cleared_left, cleared_right

    balanced = _balanced_moves(work_left, work_right, variable)
    if balanced:
        standard_sub.extend(balanced)
    elif work_right != 0:
        standard_sub.append(
            _child(
                "lineal_rest_equal",
                "Restar en ambos miembros",
                (
                    "Restamos el mismo segundo miembro en ambos lados; "
                    "la igualdad se conserva."
                ),
                _eq(work_left, work_right),
                (
                    rf"{sp.latex(work_left)}-\left({sp.latex(work_right)}\right)="
                    rf"{sp.latex(work_right)}-\left({sp.latex(work_right)}\right)"
                ),
            )
        )

    if denominator != 1 and (denominator.has(variable) or param_denom != 1):
        denom_cond = param_denom if param_denom != 1 else denominator
        standard_sub.append(
            _child(
                "lineal_clear_denominator",
                "Eliminar denominadores con condiciones",
                (
                    "El denominador paramétrico debe ser distinto de cero para "
                    "que la expresión esté definida y pueda eliminarse."
                    if param_denom != 1
                    else "En el dominio original, el denominador es distinto "
                    "de cero. Por ello el residual es cero exactamente cuando "
                    "su numerador lo es."
                ),
                rf"\frac{{{sp.latex(numerator)}}}{{{sp.latex(denominator)}}}=0",
                rf"{sp.latex(numerator)}=0\quad({sp.latex(denom_cond)}\neq 0)",
            )
        )

    standard_sub.append(
        _child(
            "lineal_collect",
            "Reducir términos semejantes",
            "Agrupamos las apariciones de la incógnita y los términos independientes.",
            sp.latex(numerator),
            standard_tex,
        )
    )

    standard_explanation = (
        "Reducimos la expresión sobre su dominio original para obtener "
        "A·x+B=0 sin perder restricciones."
        if original_domain != sp.S.Reals
        else "Transformamos la igualdad en A·x+B=0 mediante operaciones "
        "equivalentes sobre su dominio, sin perder restricciones."
    )
    standard_step = EducationalStep(
        "step_eq_standard",
        "Forma estándar",
        standard_explanation,
        original_tex,
        standard_tex,
        standard_sub,
    )

    param_note = ""
    if extra_params:
        names = ", ".join(sym.name for sym in extra_params)
        param_note = (
            f" Se considera {names} como parámetro real constante respecto "
            f"de la incógnita {variable.name}."
        )
    coeff_step = EducationalStep(
        "step_eq_linear_coefficients",
        "Coeficientes de la ecuación lineal",
        (
            "Identificamos el coeficiente de la incógnita y el término "
            f"independiente.{param_note}"
        ),
        standard_tex,
        rf"A={sp.latex(coef_a)},\quad B={sp.latex(coef_b)},\quad D={domain_tex}",
        [
            _child(
                "lineal_coeff_formula",
                "Comparar con la forma A·x+B=0",
                (
                    "No hay que conocer el grado antes de escribir la ecuación; "
                    f"la clasificación se obtiene automáticamente.{param_note}"
                ),
                rf"A\,{sp.latex(variable)}+B=0",
                rf"A={sp.latex(coef_a)},\quad B={sp.latex(coef_b)}",
            )
        ],
    )

    solve_children: list[EducationalStep] = []
    coverage = StepCoverage.COMPLETE
    conditional_latex: str | None = None
    conditional_text: str | None = None

    if coef_a.is_zero is False:
        candidate = sp.simplify(-coef_b / coef_a)
        a_tex = sp.latex(coef_a)
        b_tex = sp.latex(coef_b)
        v_tex = sp.latex(variable)
        cand_tex = sp.latex(candidate)
        solve_children.append(
            _child(
                "lineal_balance_subtraction",
                "Restar B en ambos miembros",
                (
                    "Restar el mismo número o expresión en ambos miembros "
                    "mantiene la igualdad."
                ),
                standard_tex,
                rf"{a_tex}{v_tex}+({b_tex})-({b_tex})=0-({b_tex})",
            )
        )
        solve_children.append(
            _child(
                "lineal_isolate_product",
                "Simplificar la resta",
                "Cancelamos +B y −B del primer miembro.",
                rf"{a_tex}{v_tex}+({b_tex})-({b_tex})=0-({b_tex})",
                rf"{a_tex}{v_tex}=-({b_tex})",
            )
        )
        solve_children.append(
            _child(
                "lineal_balance_division",
                "Dividir ambos miembros entre A",
                "Solo dividimos cuando hemos comprobado que A no es cero.",
                rf"{a_tex}{v_tex}=-({b_tex})",
                rf"\frac{{{a_tex}{v_tex}}}{{{a_tex}}}=\frac{{-({b_tex})}}{{{a_tex}}}",
            )
        )
        solve_children.append(
            _child(
                "lineal_simplify_root",
                "Simplificar el cociente",
                "Realizamos la operación final y conservamos el valor exacto.",
                rf"{v_tex}=\frac{{-({b_tex})}}{{{a_tex}}}",
                rf"{v_tex}={cand_tex}",
            )
        )
        member = sp.simplify(original_domain.contains(candidate))
        left_at = sp.simplify(left.subs(variable, candidate))
        right_at = sp.simplify(right.subs(variable, candidate))
        equality = sp.simplify(left_at - right_at)
        if member is sp.S.false:
            solve_children.append(
                _child(
                    "lineal_excluded",
                    "Descartar candidato fuera del dominio",
                    (
                        "El candidato satisface la ecuación transformada, pero "
                        "no pertenece al dominio de la expresión original."
                    ),
                    rf"{v_tex}={cand_tex}",
                    rf"{cand_tex}\notin {domain_tex}\Rightarrow S=\varnothing",
                )
            )
            conclusion = rf"{cand_tex}\notin {domain_tex}\Rightarrow S=\varnothing"
        elif param_denom != 1:
            pd_tex = sp.latex(param_denom)
            coverage = StepCoverage.PARTIAL
            conditional_latex = (
                r"S=\begin{cases}"
                rf"\left\{{{cand_tex}\right\}}&{pd_tex}\neq 0\\"
                rf"\text{{Indefinida}}&{pd_tex}=0"
                r"\end{cases}"
            )
            conditional_text = (
                f"Si {param_denom}!=0: {variable.name} = {candidate}; "
                f"si {param_denom}=0: indefinida (denominador nulo)."
            )
            solve_children.append(
                _child(
                    "lineal_param_denom_condition",
                    "Condición de denominador paramétrico",
                    (
                        "La solución exige que el denominador paramétrico no "
                        "se anule."
                    ),
                    rf"{v_tex}={cand_tex}",
                    conditional_latex,
                )
            )
            conclusion = conditional_latex
        elif member is sp.S.true and equality == 0:
            solve_children.append(
                _child(
                    "lineal_verify",
                    "Comprobar en la igualdad original",
                    (
                        "Sustituimos el resultado en ambos miembros originales "
                        "y comprobamos la igualdad y el dominio."
                    ),
                    original_tex,
                    (
                        rf"{sp.latex(left_at)}={sp.latex(right_at)}\quad"
                        rf"({cand_tex}\in {domain_tex})"
                    ),
                )
            )
            conclusion = (
                rf"{v_tex} = {cand_tex}\quad "
                rf"\left({v_tex}\in{sp.latex(solver_set)}\right)"
            )
        else:
            coverage = StepCoverage.PARTIAL
            solve_children.append(
                _child(
                    "lineal_verify_conditional",
                    "Comprobación condicionada",
                    (
                        "El candidato requiere comprobar restricciones o "
                        "simplificaciones que el sistema no pudo certificar "
                        "simbólicamente."
                    ),
                    original_tex,
                    rf"{v_tex}={cand_tex},\quad {cand_tex}\in {domain_tex}\;?",
                )
            )
            conclusion = (
                rf"{v_tex} = {cand_tex}\quad "
                rf"({v_tex}\in{sp.latex(solver_set)})"
            )
    elif coef_a.is_zero is True:
        if coef_b.is_zero is True:
            explanation = (
                "Se obtiene 0=0 para todo valor permitido: es una identidad "
                "en el dominio original."
            )
            after = rf"0=0\Rightarrow S={domain_tex}"
        elif coef_b.is_zero is False:
            explanation = (
                "Se obtiene una igualdad falsa para todos los valores "
                "permitidos: no hay soluciones."
            )
            after = rf"{sp.latex(coef_b)}=0\Rightarrow S=\varnothing"
        else:
            explanation = (
                "El resultado depende de si el término independiente es cero."
            )
            after = (
                rf"S=\begin{{cases}}{domain_tex}&{sp.latex(coef_b)}=0\\"
                rf"\varnothing&{sp.latex(coef_b)}\neq0\end{{cases}}"
            )
            conditional_latex = after
            conditional_text = (
                f"Si {coef_b}=0: S={original_domain}; "
                f"si {coef_b}!=0: S=EmptySet"
            )
            coverage = StepCoverage.PARTIAL
        solve_children.append(
            _child(
                "lineal_degenerate",
                "Clasificación sin dividir por cero",
                explanation,
                standard_tex,
                after,
            )
        )
        conclusion = after
    else:
        a_tex = sp.latex(coef_a)
        b_tex = sp.latex(coef_b)
        conditional_latex = (
            r"S=\begin{cases}"
            rf"{domain_tex}\cap\left\{{\frac{{-{b_tex}}}{{{a_tex}}}\right\}}"
            rf"&{a_tex}\neq0\\"
            rf"{domain_tex}&{a_tex}=0\land {b_tex}=0\\"
            rf"\varnothing&{a_tex}=0\land {b_tex}\neq0"
            r"\end{cases}"
        )
        conditional_text = (
            f"Si {coef_a}!=0: D ∩ {{-({coef_b})/({coef_a})}}; "
            f"si {coef_a}=0 y {coef_b}=0: D; si {coef_a}=0 y {coef_b}!=0: EmptySet."
        )
        coverage = StepCoverage.PARTIAL
        solve_children.append(
            _child(
                "lineal_parameter_branches",
                "Analizar el coeficiente paramétrico",
                (
                    "No se puede dividir por A sin asumir A distinto de cero. "
                    "Se separan las condiciones y se conserva el dominio original."
                ),
                standard_tex,
                conditional_latex,
            )
        )
        conclusion = conditional_latex

    solve_step = EducationalStep(
        "step_eq_linear_root",
        "Despeje de la incógnita",
        (
            "Aislamos la incógnita justificando las operaciones o "
            "clasificamos el caso degenerado sin dividir por cero."
        ),
        standard_tex,
        conclusion,
        solve_children,
    )
    return LinearTrace(
        (standard_step, coeff_step, solve_step),
        coverage,
        conditional_latex,
        conditional_text,
    )
