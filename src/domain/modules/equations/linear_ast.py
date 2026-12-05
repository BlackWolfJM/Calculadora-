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


def _collect_add_terms(node: ExpressionNode, adapter: MathEngine) -> list[sp.Expr]:
    """Aplana cadenas asociativas de suma/resta sin perder agrupaciones de producto."""
    if isinstance(node, Add):
        return _collect_add_terms(node.left, adapter) + _collect_add_terms(
            node.right, adapter
        )
    if isinstance(node, Subtract):
        right_expr = preserve_ast(node.right, adapter)
        return _collect_add_terms(node.left, adapter) + [
            sp.Mul(-1, right_expr, evaluate=False)
        ]
    return [preserve_ast(node, adapter)]


def preserve_ast(node: ExpressionNode, adapter: MathEngine) -> sp.Expr:
    """Convierte un nodo AST validado a SymPy preservando agrupaciones y signos."""
    if isinstance(node, NumberLiteral):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        return sp.Rational(str(node.value))
    if isinstance(node, Symbol):
        return sp.Symbol(node.name, real=True)
    if isinstance(node, Constant):
        return adapter.ast_to_sympy(node)
    if isinstance(node, (Add, Subtract)):
        return sp.Add(*_collect_add_terms(node, adapter), evaluate=False)
    if isinstance(node, Multiply):
        return sp.Mul(
            preserve_ast(node.left, adapter),
            preserve_ast(node.right, adapter),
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
            preserve_ast(node.left, adapter),
            sp.Pow(preserve_ast(node.right, adapter), -1, evaluate=False),
            evaluate=False,
        )
    if isinstance(node, Power):
        return sp.Pow(
            preserve_ast(node.base, adapter),
            preserve_ast(node.exponent, adapter),
            evaluate=False,
        )
    if isinstance(node, Negate):
        return sp.Mul(-1, preserve_ast(node.operand, adapter), evaluate=False)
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
