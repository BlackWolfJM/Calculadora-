"""Adaptación de AST ya validado sin perder agrupaciones pedagógicas."""

from __future__ import annotations

import sympy as sp

from src.domain.expressions.ast_nodes import (
    Add,
    Constant,
    Divide,
    Equals,
    ExpressionNode,
    FunctionCall,
    Multiply,
    Negate,
    NumberLiteral,
    Power,
    Subtract,
    Symbol,
)
from src.domain.math_engine import MathEngine

_MAX_AST_DEPTH = 40


def _collect_add_terms(
    node: ExpressionNode, adapter: MathEngine, depth: int = 0
) -> list[sp.Expr]:
    """Aplana cadenas asociativas de suma/resta sin perder agrupaciones de producto."""
    if depth > _MAX_AST_DEPTH:
        raise ValueError("La expresión excede la profundidad máxima permitida.")
    if isinstance(node, Add):
        return _collect_add_terms(
            node.left, adapter, depth + 1
        ) + _collect_add_terms(node.right, adapter, depth + 1)
    if isinstance(node, Subtract):
        right_expr = preserve_ast(node.right, adapter, depth + 1)
        return _collect_add_terms(node.left, adapter, depth + 1) + [
            sp.Mul(-1, right_expr, evaluate=False)
        ]
    return [preserve_ast(node, adapter, depth + 1)]


def preserve_ast(
    node: ExpressionNode, adapter: MathEngine, depth: int = 0
) -> sp.Expr:
    """Convierte un nodo AST validado a SymPy preservando agrupaciones y signos."""
    if depth > _MAX_AST_DEPTH:
        raise ValueError("La expresión excede la profundidad máxima permitida.")
    if isinstance(node, NumberLiteral):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        val = float(node.value)
        if val == 0.0 or 1e-12 <= abs(val) <= 1e12:
            return sp.Rational(str(node.value))
        return sp.Float(node.value)
    if isinstance(node, Symbol):
        return sp.Symbol(node.name, real=True)
    if isinstance(node, Constant):
        return adapter.ast_to_sympy(node)
    if isinstance(node, (Add, Subtract)):
        return sp.Add(*_collect_add_terms(node, adapter, depth), evaluate=False)
    if isinstance(node, Multiply):
        return sp.Mul(
            preserve_ast(node.left, adapter, depth + 1),
            preserve_ast(node.right, adapter, depth + 1),
            evaluate=False,
        )
    if isinstance(node, Divide):
        if (
            isinstance(node.left, NumberLiteral)
            and isinstance(node.left.value, int)
            and isinstance(node.right, NumberLiteral)
            and isinstance(node.right.value, int)
            and node.right.value != 0
        ):
            return sp.Rational(node.left.value, node.right.value)
        return sp.Mul(
            preserve_ast(node.left, adapter, depth + 1),
            sp.Pow(
                preserve_ast(node.right, adapter, depth + 1),
                -1,
                evaluate=False,
            ),
            evaluate=False,
        )
    if isinstance(node, Power):
        base = preserve_ast(node.base, adapter, depth + 1)
        exp = preserve_ast(node.exponent, adapter, depth + 1)
        # Reutilizar la validación segura de potencias del adaptador.
        adapter.ast_to_sympy(node)
        return sp.Pow(base, exp, evaluate=False)
    if isinstance(node, Negate):
        return sp.Mul(
            -1, preserve_ast(node.operand, adapter, depth + 1), evaluate=False
        )
    if isinstance(node, FunctionCall):
        return adapter.ast_to_sympy(node)
    raise TypeError(f"AST inesperado para esta operación: {type(node).__name__}")


def original_sides(
    ast: ExpressionNode, adapter: MathEngine
) -> tuple[sp.Expr, sp.Expr]:
    """Devuelve ambos miembros de la igualdad conservando su estructura original."""
    if isinstance(ast, Equals):
        return preserve_ast(ast.left, adapter), preserve_ast(ast.right, adapter)
    return preserve_ast(ast, adapter), sp.S.Zero
