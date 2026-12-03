"""Contratos tipados seguros para entradas vectoriales y geométricas."""

from src.domain.math_types.typed_input import (
    TypedModuleBase,
    ast_to_nested,
    check_nonzero_scalar,
    check_nonzero_vector,
    exact_zero_check,
    extract_scalar,
    extract_vector,
    format_vector_canonical,
    format_vector_latex,
    numeric_approx_text,
    parse_safe_expr,
    require_items,
)

__all__ = [
    "TypedModuleBase",
    "ast_to_nested",
    "check_nonzero_scalar",
    "check_nonzero_vector",
    "exact_zero_check",
    "extract_scalar",
    "extract_vector",
    "format_vector_canonical",
    "format_vector_latex",
    "numeric_approx_text",
    "parse_safe_expr",
    "require_items",
]
