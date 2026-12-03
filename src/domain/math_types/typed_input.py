"""Validadores tipados y helpers compartidos para módulos de cálculo vectorial.

Toda entrada textual se analiza únicamente a través de MathParser + SympyAdapter
(nunca con `eval`, `exec` ni `sympify` sobre cadenas de usuario).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from src.domain.expressions.ast_nodes import ExpressionNode, ListLiteral
from src.domain.responses import (
    CalculationBlock,
    MathPayload,
    ResolutionStatus,
    ResultItem,
    SolutionResponse,
)
from src.domain.steps import EducationalStep, StepCoverage, StepOutcome, StepStatus
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


@dataclass(frozen=True)
class VectorWorkedResult:
    """Resultado estructurado común para operaciones vectoriales/geométricas."""

    canonical_text: str
    latex: str
    label: str
    steps: tuple[EducationalStep, ...]
    related: tuple[ResultItem, ...] = ()
    verification: str | None = None
    warnings: tuple[str, ...] = ()
    coverage: StepCoverage = StepCoverage.COMPLETE
    status: ResolutionStatus | None = None


def parse_safe_expr(
    raw: object,
    *,
    allowed_vars: frozenset[str] | None = None,
    parser: MathParser | None = None,
    adapter: SympyAdapter | None = None,
) -> sp.Expr:
    """Convierte una expresión escalar validada mediante AST seguro."""
    if isinstance(raw, bool):
        raise ValueError("Se esperaba una expresión matemática, no un booleano.")
    if isinstance(raw, int):
        expr: sp.Expr = sp.Integer(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise ValueError("Se requieren valores reales finitos.")
        expr = sp.nsimplify(raw, rational=False)
    elif isinstance(raw, sp.Expr):
        expr = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("La expresión no puede estar vacía.")
        ast_node = (parser or MathParser()).parse(text)
        expr = (adapter or SympyAdapter()).ast_to_sympy(ast_node)
    else:
        raise ValueError("Formato de expresión no soportado.")

    if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        raise ValueError("Usa expresiones reales finitas sin valores indefinidos.")
    if allowed_vars is not None:
        extra = {s.name for s in expr.free_symbols} - allowed_vars
        if extra:
            names = ", ".join(sorted(extra))
            raise ValueError(f"Variables no permitidas en esta operación: {names}.")
    return expr


def ast_to_nested(node: ExpressionNode, adapter: SympyAdapter) -> Any:
    """Convierte un AST con ListLiteral en tuplas anidadas de expresiones SymPy."""
    if isinstance(node, ListLiteral):
        return tuple(ast_to_nested(item, adapter) for item in node.items)
    return adapter.ast_to_sympy(node)


def require_items(value: Any, count: int, hint: str = "") -> tuple[Any, ...]:
    if not isinstance(value, tuple) or len(value) != count:
        suffix = f" {hint}" if hint else ""
        raise ValueError(f"Se requiere una lista de {count} elementos.{suffix}")
    return value


def extract_scalar(value: Any, *, real_only: bool = True) -> sp.Expr:
    if not isinstance(value, sp.Expr):
        raise ValueError("Se esperaba una expresión escalar.")
    if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I):
        raise ValueError("Las componentes y escalares deben ser reales y finitos.")
    if real_only and value.is_real is False:
        raise ValueError("Se requieren valores reales.")
    return sp.simplify(value)


def extract_vector(
    value: Any,
    *,
    allowed_dims: tuple[int, ...] = (2, 3),
    name: str = "vector",
) -> sp.Matrix:
    """Valida un vector 2D o 3D y lo devuelve como matriz columna SymPy."""
    if not isinstance(value, tuple):
        raise ValueError(f"El {name} debe escribirse como lista, ej. [1, 2, 3].")
    if len(value) not in allowed_dims:
        dims_txt = " o ".join(str(d) for d in allowed_dims)
        raise ValueError(
            f"El {name} debe tener dimensión {dims_txt} (recibido: {len(value)})."
        )
    comps = [extract_scalar(item) for item in value]
    return sp.Matrix(comps)


def exact_zero_check(expr: sp.Expr) -> bool | None:
    """Devuelve True si expr == 0, False si != 0, None si depende de parámetros."""
    simplified = sp.simplify(expr)
    if simplified == 0 or simplified.is_zero is True:
        return True
    if simplified.is_zero is False:
        return False
    if not simplified.free_symbols:
        try:
            num = complex(simplified.evalf(25))
            if math.isfinite(num.real):
                return abs(num) < 1e-12
        except Exception:
            pass
    return None


def check_nonzero_scalar(expr: sp.Expr, message: str) -> tuple[str, ...]:
    """Lanza ValueError si es cero exacto; devuelve advertencia si es simbólico."""
    zero_state = exact_zero_check(expr)
    if zero_state is True:
        raise ValueError(message)
    if zero_state is None:
        return (
            f"Resultado condicional: válido cuando {sp.latex(expr)} ≠ 0.",
        )
    return ()


def check_nonzero_vector(vec: sp.Matrix, label: str) -> tuple[str, ...]:
    """Valida que un vector no sea el vector nulo."""
    sq_norm = sp.simplify(vec.dot(vec))
    return check_nonzero_scalar(
        sq_norm, f"El {label} no puede ser el vector nulo."
    )


def format_vector_canonical(vec: sp.Matrix) -> str:
    return "(" + ", ".join(str(sp.simplify(c)) for c in vec) + ")"


def format_vector_latex(vec: sp.Matrix) -> str:
    body = r",\; ".join(sp.latex(sp.simplify(c)) for c in vec)
    return rf"\left({body}\right)"


def numeric_approx_text(expr: sp.Expr, digits: int = 6) -> str | None:
    """Devuelve aproximación decimal legible solo para constantes numéricas."""
    if expr.free_symbols:
        return None
    try:
        val = complex(expr.evalf(digits + 4))
        if not math.isfinite(val.real) or abs(val.imag) > 1e-10:
            return None
        return f"{val.real:.{digits}g}"
    except Exception:
        return None


@dataclass
class TypedModuleBase:
    """Base común para módulos de cálculo vectorial con `parse_mode = 'structured'`."""

    module_id: str
    adapter: SympyAdapter
    handlers: dict[str, Any] = field(default_factory=dict)
    parse_mode: str = "structured"

    def get_id(self) -> str:
        return self.module_id

    def solve(
        self, expression: ExpressionNode, parameters: dict[str, Any]
    ) -> SolutionResponse:
        operation = parameters.get("operation")
        if not isinstance(operation, str) or operation not in self.handlers:
            operation = next(iter(self.handlers))
        handler = self.handlers.get(operation)
        if handler is None:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.UNSUPPORTED,
                error="Operación no disponible en este módulo.",
            )
        try:
            nested = ast_to_nested(expression, self.adapter)
            worked: VectorWorkedResult = handler(nested, parameters)
        except ValueError as exc:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.INVALID_INPUT,
                error=str(exc),
            )
        except NotImplementedError:
            return SolutionResponse(
                response_id="",
                status=ResolutionStatus.UNSUPPORTED,
                error="Esta variante todavía no está soportada por el motor.",
            )

        status = worked.status or (
            ResolutionStatus.SUCCESS_WITH_WARNINGS
            if worked.warnings
            else ResolutionStatus.SUCCESS
        )
        return SolutionResponse(
            response_id="",
            status=status,
            calculation=CalculationBlock(
                status=status.value,
                primary_result=ResultItem(
                    value=MathPayload(
                        canonical_text=worked.canonical_text,
                        latex=worked.latex,
                    ),
                    label=worked.label,
                ),
                related_results=list(worked.related),
            ),
            procedure=StepOutcome(
                status=StepStatus.SUCCESS,
                coverage=worked.coverage,
                steps=list(worked.steps),
            ),
            verification=worked.verification,
            warnings=list(worked.warnings),
        )
