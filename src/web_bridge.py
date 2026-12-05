"""Puente JSON puro entre el núcleo matemático Python y el frontend web (Pyodide).

No importa PySide6, SQLite ni multiprocessing para ejecutarse íntegramente
dentro de un Web Worker en WebAssembly (Pyodide) o en pruebas locales.
"""

from __future__ import annotations

import dataclasses
import json
import math
from functools import lru_cache
from typing import Any

import numpy as np
import sympy as sp  # type: ignore[import-untyped]

from src.application.build_math_runtime import build_math_runtime
from src.application.solve_expression import SolveExpressionUseCase
from src.domain.errors import StructuredMathError
from src.domain.expressions.ast_nodes import Equals
from src.domain.modules.equations.linear_ast import original_sides
from src.domain.responses import ResolutionStatus, SolutionResponse
from src.domain.steps import StepCoverage, StepStatus
from src.infrastructure.graphing_workspace import (
    build_graph,
    evaluate_function_table,
)
from src.infrastructure.parsing.matrix_parser import parse_matrix_input
from src.infrastructure.parsing.normalizer import MathNormalizer
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.plotting import build_plot
from src.infrastructure.sympy_adapter import SympyAdapter
from src.presentation.structured_catalog import MODULES as STRUCTURED_MODULES

SCHEMA_VERSION = 1

_CORE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "derivatives",
        "title": "Derivadas",
        "navigation": "Derivadas",
        "category": "calculus",
        "kind": "symbolic",
        "description": "Encuentra la derivada de orden 1 a 5 y estudia cada regla.",
        "example": "x^2 + 3x",
        "operations": [
            {
                "id": "diff",
                "name": "Derivada simbólica",
                "instruction": "Escribe f(x), elige la variable y el orden (1–5).",
                "example": "x^3 + sin(2x)",
                "input_kind": "expression",
            }
        ],
    },
    {
        "id": "integrals",
        "title": "Integrales",
        "navigation": "Integrales",
        "category": "calculus",
        "kind": "symbolic",
        "description": (
            "Calcula antiderivadas e integrales con sustitución u/du paso a paso."
        ),
        "example": "sin(x)",
        "operations": [
            {
                "id": "integrate",
                "name": "Integral indefinida",
                "instruction": "Escribe el integrando f(x) respecto a la variable.",
                "example": "2*x*cos(x^2)",
                "input_kind": "expression",
            }
        ],
    },
    {
        "id": "equations",
        "title": "Ecuaciones",
        "navigation": "Ecuaciones",
        "category": "algebra",
        "kind": "symbolic",
        "description": (
            "Resuelve ecuaciones reales con desglose de pasos desplegables."
        ),
        "example": "x^2 - 5x + 6 = 0",
        "operations": [
            {
                "id": "solve",
                "name": "Resolver ecuación",
                "instruction": "Escribe una ecuación como x^2 - 5x + 6 = 0.",
                "example": "x^2 - 5x + 6 = 0",
                "input_kind": "expression",
            }
        ],
    },
    {
        "id": "multivariable",
        "title": "Cálculo multivariable",
        "navigation": "Multivariable",
        "category": "calculus",
        "kind": "multivariable",
        "description": (
            "Calcula valor en un punto, parciales, gradiente ∇f, "
            "derivada direccional y laplaciano ∇²f."
        ),
        "example": "x^2*y + y^3",
        "operations": [
            {
                "id": "multivariable_value",
                "name": "Evaluar en un punto",
                "instruction": "Evalúa f(x, y, ...) en el punto indicado.",
                "example": "x^2*y + y^3",
                "input_kind": "expression",
            },
            {
                "id": "partial",
                "name": "Derivada parcial",
                "instruction": "Deriva parcialmente respecto a una variable.",
                "example": "x^2*y + sin(x*y)",
                "input_kind": "expression",
            },
            {
                "id": "gradient",
                "name": "Gradiente ∇f",
                "instruction": "Calcula el vector de derivadas parciales.",
                "example": "x^2*y + y^3",
                "input_kind": "expression",
            },
            {
                "id": "directional",
                "name": "Derivada direccional",
                "instruction": "Evalúa la tasa de cambio en una dirección.",
                "example": "x^2*y + y^3",
                "input_kind": "expression",
            },
            {
                "id": "laplacian",
                "name": "Laplaciano ∇²f",
                "instruction": "Suma las segundas derivadas parciales puras.",
                "example": "x^3 + y^3 + z^2",
                "input_kind": "expression",
            },
        ],
    },
)


@lru_cache(maxsize=1)
def _get_runtime() -> SolveExpressionUseCase:
    return build_math_runtime()


@lru_cache(maxsize=1)
def _get_parser() -> MathParser:
    return MathParser()


@lru_cache(maxsize=1)
def _get_normalizer() -> MathNormalizer:
    return MathNormalizer()


@lru_cache(maxsize=1)
def _get_adapter() -> SympyAdapter:
    return SympyAdapter()


def _sanitize_json(value: Any) -> Any:
    """Convierte dataclasses, enums, arreglos NumPy y NaN/Inf a JSON estricto."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (ResolutionStatus, StepStatus, StepCoverage)):
        return value.value
    if isinstance(value, StructuredMathError):
        return {
            "code": value.code,
            "message": value.message,
            "line": value.line,
            "column": value.column,
            "end_line": value.end_line,
            "end_column": value.end_column,
            "fragment": value.fragment,
            "suggestion": value.suggestion,
            "internal_cause": value.internal_cause,
        }
    if isinstance(value, np.ndarray):
        return [_sanitize_json(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _sanitize_json(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    return value


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(_sanitize_json(payload), ensure_ascii=False, allow_nan=False)


def _loads(payload_json: str) -> dict[str, Any]:
    parsed = json.loads(payload_json)
    if not isinstance(parsed, dict):
        raise ValueError("La carga JSON debe ser un objeto.")
    return parsed


def serialize_solution(response: SolutionResponse) -> dict[str, Any]:
    """Serializa una SolutionResponse en diccionario JSON puro."""
    data = _sanitize_json(response)
    assert isinstance(data, dict)
    return data


def catalog_json() -> str:
    """Devuelve el catálogo unificado de los 11 módulos y sus operaciones."""
    modules: list[dict[str, Any]] = list(_CORE_CATALOG)
    for module_id, mod in STRUCTURED_MODULES.items():
        operations = [
            {
                "id": op_id,
                "name": op.name,
                "instruction": op.instruction,
                "example": op.example,
                "input_kind": op.input_kind,
            }
            for op_id, op in mod.operations.items()
        ]
        first_example = operations[0]["example"] if operations else ""
        modules.append(
            {
                "id": module_id,
                "title": mod.title,
                "navigation": mod.navigation,
                "category": "linear_algebra" if module_id == "matrices" else "applied",
                "kind": "matrix" if module_id == "matrices" else "structured",
                "description": operations[0]["instruction"] if operations else "",
                "example": first_example,
                "operations": operations,
            }
        )
    return _dumps({"schema_version": SCHEMA_VERSION, "ok": True, "data": {
        "modules": modules,
    }})


def solve_json(payload_json: str) -> str:
    """Resuelve una expresión matemática a partir de una petición JSON."""
    try:
        request = _loads(payload_json)
        expression = request.get("expression", "")
        module_id = request.get("module_id", "derivatives")
        parameters = request.get("parameters") or {}
        if not isinstance(expression, str) or not isinstance(module_id, str):
            raise ValueError("Los campos 'expression' y 'module_id' deben ser texto.")
        if not isinstance(parameters, dict):
            raise ValueError("El campo 'parameters' debe ser un objeto.")

        use_case = _get_runtime()
        response = use_case.execute(expression, module_id, parameters)

        if (
            (request.get("include_graph") or parameters.get("include_graph"))
            and not response.graph_data
        ):
            try:
                traces = build_plot(expression, module_id, parameters, response)
                response = dataclasses.replace(response, graph_data=traces)
            except Exception:
                response = dataclasses.replace(
                    response,
                    warnings=[
                        *response.warnings,
                        "La gráfica no está disponible para esta expresión.",
                    ],
                )

        request_id = request.get("request_id")
        if isinstance(request_id, str) and request_id:
            response = dataclasses.replace(response, response_id=request_id)

        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "data": serialize_solution(response),
            }
        )
    except Exception as exc:
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": str(exc) or "Error procesando la petición JSON.",
            }
        )


def preview_latex_json(payload_json: str) -> str:
    """Valida la expresión por AST (sin eval) y devuelve LaTeX y variables."""
    try:
        request = _loads(payload_json)
        expression = request.get("expression", "")
        module_id = request.get("module_id", "derivatives")
        if not isinstance(expression, str):
            raise ValueError("El campo 'expression' debe ser texto.")
        if not expression.strip():
            return _dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "ok": True,
                    "valid": False,
                    "empty": True,
                    "latex": "",
                    "variables": [],
                }
            )

        if module_id == "matrices":
            parsed_matrix = parse_matrix_input(expression)
            return _dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "ok": True,
                    "valid": True,
                    "normalized": parsed_matrix.source,
                    "latex": "",
                    "variables": [],
                }
            )

        structured = module_id in STRUCTURED_MODULES and module_id != "matrices"
        if module_id == "quadrics" or (
            module_id == "coordinates" and "=" in expression
        ):
            structured = False
        normalized = _get_normalizer().normalize(expression)
        parser = _get_parser()
        ast_node = parser.parse(expression, structured=structured)
        variables = sorted(parser.extract_variables(ast_node))
        latex = ""
        if not structured:
            adapter = _get_adapter()
            if isinstance(ast_node, Equals):
                try:
                    left_side, right_side = original_sides(ast_node, adapter)
                    latex = str(
                        sp.latex(sp.Eq(left_side, right_side, evaluate=False))
                    )
                except (TypeError, ValueError):
                    sympy_expr = adapter.ast_to_sympy(ast_node)
                    latex = str(sp.latex(sympy_expr))
            else:
                sympy_expr = adapter.ast_to_sympy(ast_node)
                latex = str(sp.latex(sympy_expr))

        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "valid": True,
                "normalized": normalized,
                "latex": latex,
                "variables": variables,
            }
        )
    except StructuredMathError as err:
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "valid": False,
                "error": err.message,
                "structured_error": err,
                "variables": [],
            }
        )
    except ValueError as err:
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "valid": False,
                "error": str(err),
                "variables": [],
            }
        )
    except Exception as exc:
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": str(exc) or "Error validando la expresión.",
            }
        )


def build_graph_json(payload_json: str) -> str:
    """Genera trazas Plotly, puntos notables y parámetros en JSON estricto."""
    try:
        request = _loads(payload_json)
        expressions = request.get("expressions", [])
        if not isinstance(expressions, list) or not all(
            isinstance(item, str) for item in expressions
        ):
            raise ValueError("El campo 'expressions' debe ser una lista de textos.")
        parameters = request.get("parameters") or {}
        x_range = tuple(float(v) for v in request.get("x_range", (-10.0, 10.0)))
        y_range = tuple(float(v) for v in request.get("y_range", (-10.0, 10.0)))
        t_range = tuple(float(v) for v in request.get("t_range", (0.0, math.tau)))
        view = str(request.get("view", "2d"))
        hidden_rows = [int(i) for i in request.get("hidden_rows", [])]

        if len(x_range) != 2 or len(y_range) != 2 or len(t_range) != 2:
            raise ValueError("Los rangos deben tener exactamente dos valores.")

        result = build_graph(
            expressions,
            {str(k): float(v) for k, v in parameters.items()},
            x_range=(x_range[0], x_range[1]),
            y_range=(y_range[0], y_range[1]),
            t_range=(t_range[0], t_range[1]),
            view=view,
            hidden_rows=hidden_rows,
        )
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "data": {
                    "traces": result.traces,
                    "errors": result.errors,
                    "parameters": list(result.parameters),
                    "details": result.details,
                    "notable_points": result.notable_points,
                },
            }
        )
    except Exception as exc:
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": str(exc) or "No se pudo construir la gráfica.",
            }
        )


def evaluate_table_json(payload_json: str) -> str:
    """Evalúa la tabla de valores (x, f1(x), ...) en JSON estricto."""
    try:
        request = _loads(payload_json)
        expressions = request.get("expressions", [])
        if not isinstance(expressions, list) or not all(
            isinstance(item, str) for item in expressions
        ):
            raise ValueError("El campo 'expressions' debe ser una lista de textos.")
        parameters = request.get("parameters") or {}
        headers, rows = evaluate_function_table(
            expressions,
            {str(k): float(v) for k, v in parameters.items()},
            x_start=float(request.get("x_start", -5.0)),
            x_end=float(request.get("x_end", 5.0)),
            step=float(request.get("step", 1.0)),
            hidden_rows=[int(i) for i in request.get("hidden_rows", [])],
        )
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "data": {"headers": headers, "rows": rows},
            }
        )
    except Exception as exc:
        return _dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": str(exc) or "No se pudo generar la tabla de valores.",
            }
        )
