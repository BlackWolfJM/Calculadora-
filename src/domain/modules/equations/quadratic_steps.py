"""Desglose pedagógico de ecuaciones polinómicas de grado 2 sobre R.

Recibe únicamente objetos SymPy construidos desde el AST seguro, NO texto libre.
No cambia el resultado del CAS. No declara completa la traza si el coeficiente
principal, el discriminante o la pertenencia al dominio son condicionales.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from src.domain.steps import EducationalStep, StepCoverage


@dataclass(frozen=True)
class QuadraticWorkedTrace:
    steps: list[EducationalStep]
    coverage: StepCoverage
    warnings: tuple[str, ...] = ()


def _s(
    step_id: str,
    title: str,
    why: str,
    before: str,
    after: str,
    children: list[EducationalStep] | None = None,
) -> EducationalStep:
    return EducationalStep(
        step_id=step_id,
        rule_name=title,
        explanation=why,
        before_latex=before,
        after_latex=after,
        sub_steps=children or [],
    )


def _as_sympy_expr(value: sp.Expr | int | float) -> sp.Expr:
    """Convierte solo objetos SymPy o literales numéricos (nunca cadenas)."""
    if isinstance(value, sp.Expr):
        return value
    if isinstance(value, bool):
        raise TypeError("No se admiten booleanos como expresiones algebraicas.")
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, float):
        return sp.Rational(str(value))
    raise TypeError(f"Tipo no admitido para traza cuadrática: {type(value).__name__}")


def _equation(lhs: sp.Expr, rhs: sp.Expr) -> str:
    """Eq(..., evaluate=False) no convierte identidades en booleanos."""
    return sp.latex(sp.Eq(lhs, rhs, evaluate=False))


def _verify_candidate(
    lhs: sp.Expr,
    rhs: sp.Expr,
    x: sp.Symbol,
    candidate: sp.Expr,
    domain: sp.Set,
) -> tuple[bool | None, str, sp.Expr | None, sp.Expr | None]:
    """Compara ambos miembros y verifica pertenencia al dominio original."""
    try:
        included = sp.simplify(domain.contains(candidate))
        left = sp.simplify(lhs.subs(x, candidate))
        right = sp.simplify(rhs.subs(x, candidate))
        if included is sp.S.false:
            return False, "El candidato NO pertenece al dominio original.", left, right
        match = sp.simplify(left - right)
        if included is sp.S.true and (match == 0 or match.is_zero is True):
            return (
                True,
                "Las sustituciones en ambos miembros coinciden y el candidato "
                "pertenece al dominio.",
                left,
                right,
            )
        if match.is_zero is False:
            return (
                False,
                "La sustitución no satisface la igualdad original.",
                left,
                right,
            )
        return (
            None,
            "No se pudo concluir completamente la pertenencia al dominio "
            "o la igualdad.",
            left,
            right,
        )
    except (TypeError, ValueError, NotImplementedError):
        return (
            None,
            "No se pudo evaluar de forma concluyente la comprobación simbólica.",
            None,
            None,
        )


def _has_unsafe_power_expansion(expr: sp.Expr) -> bool:
    """Evita expansiones combinatorias costosas como (x + a + b + c + d)^10."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and node.base.is_Add:
            exp = node.exp
            if exp.is_Integer and abs(int(exp)) > 6:
                return True
    return False


def _finite_solutions(solutions: sp.Set) -> list[sp.Expr] | None:
    if solutions is sp.S.EmptySet:
        return []
    if not isinstance(solutions, sp.FiniteSet):
        return None
    return sorted(list(solutions), key=sp.default_sort_key)


def build_quadratic_worked_steps(
    lhs: sp.Expr | int | float,
    rhs: sp.Expr | int | float,
    variable: sp.Symbol,
    original_domain: sp.Set,
    solution_set: sp.Set,
    *,
    allow_factoring: bool = True,
) -> QuadraticWorkedTrace | None:
    """Genera pasos para un cuadrático real verificado o retorna None.

    Requisitos:
    - lhs/rhs provienen de la entrada original VALIDADA por Lark/AST.
    - original_domain proviene de real_domain(original_ast, ...).
    - solution_set ya contiene la intersección con original_domain.
    - Si hay denominadores variables en el AST de entrada, el llamador debe
      impedir esta ruta, salvo que implemente antes una reducción racional segura.
    """
    x = variable
    lhs_expr = _as_sympy_expr(lhs)
    rhs_expr = _as_sympy_expr(rhs)
    if _has_unsafe_power_expansion(lhs_expr) or _has_unsafe_power_expansion(rhs_expr):
        return None
    eval_lhs = lhs_expr.doit()
    eval_rhs = rhs_expr.doit()
    if eval_lhs.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or eval_rhs.has(
        sp.zoo, sp.nan, sp.oo, -sp.oo
    ):
        return None
    try:
        residual = sp.expand(eval_lhs - eval_rhs)
        poly = sp.Poly(residual, x)
    except (sp.PolynomialError, TypeError, ValueError):
        return None
    if poly.degree() != 2:
        return None

    a, b, c = (sp.simplify(z) for z in poly.all_coeffs())
    if a.is_zero is True:
        return None  # La rama lineal es responsabilidad del generador lineal.
    if any(coeff.is_real is False or coeff.has(sp.I) for coeff in (a, b, c)):
        return None  # Solo cuadráticas con coeficientes reales en esta ruta.

    v_tex = sp.latex(x)
    base_eq = _equation(lhs_expr, rhs_expr)
    standard_eq = _equation(residual, sp.Integer(0))
    generic_eq = rf"a{v_tex}^2+b{v_tex}+c=0"
    domain_tex = sp.latex(original_domain)
    children_standard = [
        _s(
            "quad_domain",
            "Dominio de partida",
            "Conservar el dominio de la ecuación original evita soluciones espurias.",
            base_eq,
            rf"D={domain_tex}",
        ),
    ]
    expanded_lhs = sp.expand(eval_lhs)
    expanded_rhs = sp.expand(eval_rhs)
    expanded_eq = _equation(expanded_lhs, expanded_rhs)
    if expanded_eq != base_eq:
        children_standard.append(
            _s(
                "quad_expand",
                "Aplicar distributiva y eliminar agrupaciones",
                (
                    "Expandimos productos y potencias en cada miembro antes "
                    "de reunir los términos."
                ),
                base_eq,
                expanded_eq,
            )
        )
    children_standard.extend(
        [
            _s(
                "quad_reorganize",
                "Restar el segundo miembro",
                (
                    "Restamos el segundo miembro a ambos lados y simplificamos "
                    "hasta dejar cero a la derecha."
                ),
                expanded_eq,
                standard_eq,
            ),
            _s(
                "quad_coeff",
                "Identificar coeficientes",
                "Comparamos con ax²+bx+c=0; a debe ser no nulo.",
                generic_eq,
                rf"a={sp.latex(a)},\quad b={sp.latex(b)},\quad c={sp.latex(c)}",
            ),
        ]
    )
    steps = [
        _s(
            "step_eq_standard",
            "Forma estándar",
            (
                "Llevamos la ecuación a ax²+bx+c=0 sin cambiar el conjunto "
                "solución dentro del dominio."
            ),
            base_eq,
            standard_eq,
            children_standard,
        )
    ]

    discriminant = sp.expand(b * b - 4 * a * c)
    discriminant_simplified = sp.simplify(discriminant)
    delta_tex = sp.latex(discriminant_simplified)
    delta_intermediate = (
        rf"({sp.latex(b)})^2-4\cdot({sp.latex(a)})\cdot({sp.latex(c)})"
    )
    squared_b = sp.simplify(b * b)
    four_ac = sp.simplify(4 * a * c)
    delta_split_tex = (
        rf"\Delta={sp.latex(squared_b)}-\left({sp.latex(four_ac)}\right)"
    )
    delta_children = [
        _s(
            "quad_delta_formula",
            "Fórmula del discriminante",
            "Se calcula Δ=b²−4ac para clasificar las raíces reales.",
            r"\Delta=b^2-4ac",
            rf"\Delta={delta_intermediate}",
        ),
        _s(
            "quad_delta_product",
            "Evaluar b² y 4ac por separado",
            (
                "Calculamos primero la potencia b² y el producto 4ac, "
                "incluyendo los signos negativos."
            ),
            rf"\Delta={delta_intermediate}",
            delta_split_tex,
        ),
        _s(
            "quad_delta_eval",
            "Restar ambos resultados",
            (
                "Efectuamos b²−4ac; restar un número negativo equivale a "
                "sumar su opuesto."
            ),
            delta_split_tex,
            rf"\Delta={delta_tex}",
        ),
    ]
    is_a_certified = a.is_zero is False
    is_delta_positive = discriminant_simplified.is_positive
    is_delta_negative = discriminant_simplified.is_negative
    is_delta_zero = discriminant_simplified.is_zero
    warnings: list[str] = []
    complete = True
    if not is_a_certified:
        complete = False
        warnings.append(
            "El coeficiente a depende de parámetros: separar a≠0 de a=0 "
            "y resolver esta última como lineal."
        )
        delta_children.append(
            _s(
                "quad_param_a",
                "Condición del coeficiente principal",
                "La fórmula cuadrática solo es válida para a distinto de cero.",
                rf"a={sp.latex(a)}",
                rf"{sp.latex(a)}\ne 0",
            )
        )
    if is_delta_positive:
        delta_desc = "Δ>0: hay dos raíces reales distintas si a≠0."
        delta_after = rf"\Delta={delta_tex}>0"
    elif is_delta_zero:
        delta_desc = "Δ=0: hay una raíz real doble si a≠0."
        delta_after = rf"\Delta={delta_tex}=0"
    elif is_delta_negative:
        delta_desc = "Δ<0: no hay raíces reales cuando a≠0."
        delta_after = rf"\Delta={delta_tex}<0"
    else:
        delta_desc = (
            "El signo del discriminante depende de parámetros; no se debe "
            "afirmar un número fijo de raíces reales."
        )
        delta_after = (
            rf"\Delta={delta_tex}\quad "
            r"(\Delta\gtrless 0\;\text{según parámetros})"
        )
        complete = False
        warnings.append(
            "Signo del discriminante indeterminado simbólicamente; "
            "requiere ramas condicionales."
        )
    delta_children.append(
        _s(
            "quad_delta_sign",
            "Interpretación del discriminante",
            delta_desc,
            rf"\Delta={delta_tex}",
            delta_after,
        )
    )
    steps.append(
        _s(
            "step_eq_quadratic_discriminant",
            "Discriminante",
            delta_desc,
            rf"a={sp.latex(a)},\quad b={sp.latex(b)},\quad c={sp.latex(c)}",
            rf"\Delta={delta_tex}",
            delta_children,
        )
    )

    # Factorización opcional: mostrarla solo cuando se verifica una factorización
    # exacta en factores lineales. Nunca inventar factores por aproximación.
    if allow_factoring and is_a_certified:
        try:
            coefficient, factors = sp.factor_list(residual, x)
            linears = bool(factors) and all(
                sp.Poly(f, x).degree() == 1 for f, _ in factors
            )
            mul_args = [f**n for f, n in factors]
            if coefficient != 1:
                mul_args.insert(0, coefficient)
            factored = (
                mul_args[0]
                if len(mul_args) == 1
                else sp.Mul(*mul_args, evaluate=False)
            )
            if linears and sp.simplify(sp.expand(factored) - residual) == 0:
                factor_tex = sp.latex(factored)
                factor_children = [
                    _s(
                        "quad_factor_check",
                        "Comprobar factores",
                        (
                            "Multiplicamos los factores para reconstruir el "
                            "polinomio original."
                        ),
                        factor_tex,
                        sp.latex(residual),
                    ),
                    _s(
                        "quad_zero_product",
                        "Producto nulo",
                        (
                            "Si el producto es cero y el coeficiente global es "
                            "no nulo, al menos un factor lineal debe anularse."
                        ),
                        rf"{factor_tex}=0",
                        r"\text{Resolver cada factor lineal}=0",
                    ),
                ]
                for idx, (factor, _) in enumerate(factors, 1):
                    px = sp.Poly(factor, x)
                    aa, bb = px.all_coeffs()
                    root = sp.simplify(-bb / aa)
                    factor_children.append(
                        _s(
                            f"quad_factor_root_{idx}",
                            f"Resolver factor {idx}",
                            (
                                "Restamos el término independiente y dividimos "
                                "entre el coeficiente no nulo."
                            ),
                            _equation(factor, sp.S.Zero),
                            rf"{sp.latex(x)}={sp.latex(root)}",
                        )
                    )
                steps.append(
                    _s(
                        "quad_factoring",
                        "Factorización (método alternativo)",
                        (
                            "Factorización exacta comprobada; desarrolla el "
                            "principio del producto nulo."
                        ),
                        standard_eq,
                        rf"{factor_tex}=0",
                        factor_children,
                    )
                )
        except (sp.PolynomialError, TypeError, ValueError, NotImplementedError):
            pass

    # Completación de cuadrados: 4a(ax²+bx+c)=0 => (2ax+b)²=b²-4ac=Δ (bajo a≠0).
    if is_a_certified:
        aa, bb, cc, xx = sp.latex(a), sp.latex(b), sp.latex(c), sp.latex(x)
        expression_square = rf"\left(2({aa}){xx}+({bb})\right)^2"
        square_expand = (
            rf"4({aa})^2{xx}^2+4({aa})({bb}){xx}+4({aa})({cc})=0"
        )
        square_added = (
            rf"4({aa})^2{xx}^2+4({aa})({bb}){xx}+({bb})^2="
            rf"({bb})^2-4({aa})({cc})"
        )
        square_children = [
            _s(
                "quad_square_mult",
                "Multiplicar por 4a",
                (
                    "Como a≠0, multiplicamos ambos miembros por 4a; la igualdad "
                    "sigue siendo equivalente."
                ),
                standard_eq,
                rf"4({aa})\left({sp.latex(residual)}\right)=0",
            ),
            _s(
                "quad_square_distribute",
                "Distribuir el factor 4a",
                (
                    "Multiplicamos cada término del trinomio por 4a, "
                    "conservando sus signos."
                ),
                rf"4({aa})\left({sp.latex(residual)}\right)=0",
                square_expand,
            ),
            _s(
                "quad_square_add",
                "Añadir b² a ambos miembros",
                (
                    "Restamos 4ac y sumamos b² en ambos miembros para "
                    "completar el cuadrado."
                ),
                square_expand,
                square_added,
            ),
            _s(
                "quad_square_perfect",
                "Reconocer trinomio cuadrado perfecto",
                "Los términos 4a²x²+4abx+b² son el cuadrado de 2ax+b.",
                square_added,
                rf"{expression_square}={delta_tex}",
            ),
        ]
        steps.append(
            _s(
                "quad_square",
                "Completación de cuadrados (derivación)",
                "Desarrollamos la identidad que conduce a la fórmula cuadrática.",
                standard_eq,
                rf"{expression_square}={delta_tex}",
                square_children,
            )
        )

    formula_tex = rf"{v_tex}=\frac{{-b\pm\sqrt{{b^2-4ac}}}}{{2a}}"
    substituted_tex = (
        rf"{v_tex}=\frac{{-({sp.latex(b)})\pm"
        rf"\sqrt{{{delta_tex}}}}}{{2({sp.latex(a)})}}"
    )
    formula_children = [
        _s(
            "quad_formula_general",
            "Escribir fórmula general",
            "Aplicamos la fórmula solo si a≠0.",
            generic_eq,
            formula_tex,
        ),
        _s(
            "quad_formula_substitute",
            "Sustituir valores",
            "Sustituimos a,b,c sin perder los signos, y usamos Δ calculado.",
            formula_tex,
            substituted_tex,
        ),
    ]
    if is_delta_negative:
        formula_children.append(
            _s(
                "quad_complex",
                "Distinguir dominio real",
                "Como Δ es negativo, ninguna raíz de la fórmula es real.",
                rf"\Delta={delta_tex}<0",
                r"S_{\mathbb R}=\varnothing",
            )
        )
    elif not is_a_certified:
        linear_fallback = _equation(sp.expand(b * x + c), sp.S.Zero)
        formula_children.append(
            _s(
                "quad_conditional",
                "Separar casos por parámetros",
                (
                    "Si a=0 se trata de una ecuación lineal; si a≠0 se estudia "
                    "el signo de Δ."
                ),
                rf"a={sp.latex(a)}",
                (
                    rf"\begin{{cases}}{linear_fallback}&{sp.latex(a)}=0\\"
                    rf"\Delta={delta_tex}&{sp.latex(a)}\ne 0\end{{cases}}"
                ),
            )
        )
    else:
        formula_children.append(
            _s(
                "quad_formula_signs",
                "Separar los signos ±",
                (
                    "Calculamos cada signo por separado; si Δ=0 ambos dan "
                    "la misma raíz."
                ),
                substituted_tex,
                (
                    rf"{v_tex}_+=\frac{{-b+\sqrt\Delta}}{{2a}},\quad "
                    rf"{v_tex}_-=\frac{{-b-\sqrt\Delta}}{{2a}}"
                ),
            )
        )

    expected_roots: sp.Set | None = None
    if is_a_certified and (
        is_delta_positive or is_delta_zero or is_delta_negative
    ):
        try:
            expected_roots = sp.solveset(
                residual, x, domain=sp.S.Reals
            ).intersect(original_domain)
            if (
                expected_roots is sp.S.EmptySet
                or isinstance(expected_roots, sp.FiniteSet)
            ) and expected_roots != solution_set:
                complete = False
                warnings.append(
                    "El conjunto del CAS no coincide con la solución del "
                    "polinomio filtrada por el dominio original."
                )
        except (TypeError, ValueError, NotImplementedError):
            complete = False
            warnings.append(
                "No se pudo contrastar globalmente el conjunto de raíces "
                "con el dominio original."
            )

    roots = _finite_solutions(solution_set)
    if roots is None:
        complete = False
        result_text = sp.latex(solution_set)
        warnings.append(
            "El conjunto solución no es finito explícito; no se puede verificar "
            "cada candidato como raíz individual."
        )
    elif not roots:
        result_text = r"\varnothing"
    else:
        result_text = sp.latex(sp.FiniteSet(*roots))
        already: list[sp.Expr] = []
        for sign, sign_label, sign_token in (
            (1, "más", "+"),
            (-1, "menos", "-"),
        ):
            if not is_a_certified or not (is_delta_positive or is_delta_zero):
                break
            candidate = sp.simplify(
                (-b + sign * sp.sqrt(discriminant_simplified)) / (2 * a)
            )
            if any(sp.simplify(candidate - old) == 0 for old in already):
                continue
            if not any(sp.simplify(candidate - root) == 0 for root in roots):
                continue
            already.append(candidate)
            numerator = sp.simplify(
                -b + sign * sp.sqrt(discriminant_simplified)
            )
            denominator = sp.simplify(2 * a)
            signed_expression = (
                rf"{sp.latex(x)}=\frac{{-({sp.latex(b)})"
                rf"{sign_token}\sqrt{{{delta_tex}}}}}{{2({sp.latex(a)})}}"
            )
            quotient_tex = (
                rf"{sp.latex(x)}=\frac{{{sp.latex(numerator)}}}"
                rf"{{{sp.latex(denominator)}}}"
            )
            group = [
                _s(
                    f"quad_choose_{sign_label}",
                    f"Elegir el signo {sign_token}",
                    (
                        "Se toma una rama de la fórmula general y se conserva "
                        "el signo del coeficiente b."
                    ),
                    substituted_tex,
                    signed_expression,
                ),
                _s(
                    f"quad_numerator_{sign_label}",
                    f"Calcular numerador y denominador ({sign_token})",
                    (
                        "Evaluamos el radical, la suma/resta del numerador y "
                        "el producto 2a por separado."
                    ),
                    signed_expression,
                    quotient_tex,
                ),
                _s(
                    f"quad_simplify_{sign_label}",
                    f"Simplificar la raíz ({sign_token})",
                    (
                        "Simplificamos el cociente y conservamos fracciones "
                        "o radicales exactos."
                    ),
                    quotient_tex,
                    rf"{sp.latex(x)}={sp.latex(candidate)}",
                ),
            ]
            formula_children.append(
                _s(
                    f"quad_root_{sign_label}",
                    f"Desarrollar la raíz con signo {sign_token}",
                    (
                        "Separamos los cálculos para que el alumno pueda "
                        "seguir la rama completa."
                    ),
                    signed_expression,
                    rf"{sp.latex(x)}={sp.latex(candidate)}",
                    group,
                )
            )
        if not already:
            for idx, root in enumerate(roots, 1):
                formula_children.append(
                    _s(
                        f"quad_conditional_root_{idx}",
                        f"Candidata simbólica {idx}",
                        (
                            "La correspondencia con las ramas depende de "
                            "condiciones aún por demostrar."
                        ),
                        substituted_tex,
                        rf"{sp.latex(x)}={sp.latex(root)}",
                    )
                )

    steps.append(
        _s(
            "step_eq_quadratic_roots",
            "Fórmula general",
            (
                "Obtenemos las soluciones reales, sin convertir "
                "prematuramente a decimales."
            ),
            rf"\Delta={delta_tex}",
            rf"\Delta={delta_tex},\quad S={result_text}",
            formula_children,
        )
    )

    verify_children: list[EducationalStep] = []
    if roots is not None:
        # Registrar cualquier raíz del polinomio excluida por el dominio original
        # (incluso si otra raíz sí pertenece al dominio).
        try:
            raw = sp.solveset(residual, x, domain=sp.S.Reals)
            if isinstance(raw, sp.FiniteSet):
                excluded_idx = 0
                for candidate in sorted(raw, key=sp.default_sort_key):
                    is_in_domain = sp.simplify(
                        original_domain.contains(candidate)
                    )
                    if is_in_domain is sp.S.false:
                        excluded_idx += 1
                        cand_tex = sp.latex(candidate)
                        verify_children.append(
                            _s(
                                f"quad_excluded_{excluded_idx}",
                                "Descartar candidata fuera del dominio",
                                (
                                    "La candidata resuelve el polinomio reducido "
                                    "pero infringe la restricción original."
                                ),
                                rf"{v_tex}={cand_tex},\quad D={domain_tex}",
                                rf"{cand_tex}\notin D",
                            )
                        )
        except (TypeError, ValueError, NotImplementedError):
            pass

    if roots is not None and len(roots) > 0:
        for idx, candidate in enumerate(roots, 1):
            checked, why, lval, rval = _verify_candidate(
                lhs_expr, rhs_expr, x, candidate, original_domain
            )
            if checked is not True:
                complete = False
                warnings.append(
                    f"La comprobación de la raíz {idx} no fue concluyente "
                    "o resultó falsa."
                )
            if lval is None:
                lval = sp.simplify(lhs_expr.subs(x, candidate))
            if rval is None:
                rval = sp.simplify(rhs_expr.subs(x, candidate))
            cand_tex = sp.latex(candidate)
            verify_children.extend(
                [
                    _s(
                        f"quad_check_l_{idx}",
                        f"Sustituir candidato {idx} en el primer miembro",
                        (
                            "Sustituimos el valor en el miembro izquierdo de "
                            "la ecuación original."
                        ),
                        rf"\text{{L.I.}}={sp.latex(lhs_expr)}",
                        (
                            rf"\left.\text{{L.I.}}\right|_{{{v_tex}="
                            rf"{cand_tex}}}={sp.latex(lval)}"
                        ),
                    ),
                    _s(
                        f"quad_check_r_{idx}",
                        f"Sustituir candidato {idx} en el segundo miembro",
                        (
                            "Sustituimos el mismo valor en el miembro derecho "
                            "de la ecuación original."
                        ),
                        rf"\text{{L.D.}}={sp.latex(rhs_expr)}",
                        (
                            rf"\left.\text{{L.D.}}\right|_{{{v_tex}="
                            rf"{cand_tex}}}={sp.latex(rval)}"
                        ),
                    ),
                    _s(
                        f"quad_check_domain_{idx}",
                        f"Verificación de igualdad y dominio {idx}",
                        why,
                        rf"{sp.latex(lval)}\;\stackrel{{?}}{{=}}\;{sp.latex(rval)}",
                        (
                            rf"{v_tex}={cand_tex}\in D"
                            if checked is True
                            else r"\text{Comprobación no concluyente}"
                        ),
                    ),
                ]
            )
    elif roots == []:
        justification = (
            "Como Δ<0 y a≠0, la ecuación no tiene soluciones reales."
            if is_delta_negative and is_a_certified
            else (
                "No hay candidatos que satisfagan simultáneamente la ecuación "
                "y su dominio original; comprobar la exclusión con el CAS."
            )
        )
        verify_children.append(
            _s(
                "quad_no_real",
                "Justificar ausencia de raíces reales",
                justification,
                rf"\Delta={delta_tex},\quad D={domain_tex}",
                rf"S={result_text}",
            )
        )
    else:
        verify_children.append(
            _s(
                "quad_param_branches",
                "Cobertura condicional",
                (
                    "No afirmar una clasificación universal sin estudiar todas "
                    "las ramas de parámetros."
                ),
                rf"D={domain_tex}",
                (
                    rf"\begin{{cases}}2\text{{ raíces reales}}&{delta_tex}>0\\"
                    rf"1\text{{ raíz doble}}&{delta_tex}=0\\"
                    rf"\varnothing&{delta_tex}<0\end{{cases}}"
                    if is_a_certified
                    else rf"S={result_text}"
                ),
            )
        )

    steps.append(
        _s(
            "quad_verification",
            "Comprobación en la ecuación original",
            (
                "Comparamos ambos miembros para cada solución y respetamos "
                "el dominio original."
            ),
            base_eq,
            rf"S={result_text}",
            verify_children,
        )
    )

    if not is_a_certified:
        complete = False
    return QuadraticWorkedTrace(
        steps=steps,
        coverage=StepCoverage.COMPLETE if complete else StepCoverage.PARTIAL,
        warnings=tuple(dict.fromkeys(warnings)),
    )
