import json

import pytest

from src.web_bridge import (
    build_graph_json,
    catalog_json,
    evaluate_table_json,
    preview_latex_json,
    solve_json,
)


def test_catalog_exposes_all_eleven_modules_and_matrix_operations() -> None:
    payload = json.loads(catalog_json())
    assert payload["schema_version"] == 1
    assert payload["ok"] is True

    modules = {item["id"]: item for item in payload["data"]["modules"]}
    expected_ids = {
        "derivatives",
        "integrals",
        "equations",
        "multivariable",
        "definite_integrals",
        "vector_calculus",
        "ode",
        "matrices",
        "geometry",
        "analytic_geometry",
        "discrete",
    }
    assert expected_ids.issubset(modules.keys())
    assert len(modules["matrices"]["operations"]) == 26
    assert len(modules["multivariable"]["operations"]) == 5


@pytest.mark.parametrize(
    ("module_id", "expression", "parameters", "expected_substring"),
    [
        ("derivatives", "x^3 + 2x", {"variable": "x", "order": 1}, "3*x**2 + 2"),
        ("integrals", "2*x", {"variable": "x"}, "x**2 + C"),
        ("equations", "x^2 - 4 = 0", {"variable": "x"}, "x = 2"),
        (
            "multivariable",
            "x^2*y + y^3",
            {"operation": "gradient", "variables": ["x", "y"]},
            "2*x*y",
        ),
        ("definite_integrals", "[x^2, 0, 3]", {"operation": "definite"}, "9"),
        (
            "vector_calculus",
            "[x^2, y^2, z^2]",
            {"operation": "divergence"},
            "2*x + 2*y + 2*z",
        ),
        ("ode", "[2, 0]", {"operation": "linear"}, "exp(-2*x)"),
        (
            "matrices",
            "[[[2, 1], [1, -1]], [[5], [1]]]",
            {"operation": "gauss"},
            "[[2], [1]]",
        ),
        ("geometry", "[3, 4, 5]", {"operation": "triangle_area"}, "6"),
        ("analytic_geometry", "[[0, 0], [3, 4]]", {"operation": "distance"}, "5"),
        ("discrete", "[10, 3]", {"operation": "combinations"}, "120"),
        (
            "quadrics",
            "z = x^2 - y^2",
            {"operation": "classify_quadric"},
            "Paraboloide hiperbólico",
        ),
        (
            "vector_functions",
            "[[cos(t), sin(t), t], t]",
            {"operation": "curvature_torsion"},
            "1/2",
        ),
        (
            "multivariable_analysis",
            "[x + y, x^2 + y^2 = 1, [x, y]]",
            {"operation": "lagrange_multipliers"},
            "sqrt(2)",
        ),
        (
            "multiple_integrals",
            "[x + y, [y, 0, x], [x, 0, 1]]",
            {"operation": "double_cartesian"},
            "1/2",
        ),
        (
            "vector_fields",
            "[[-y/2, x/2], [0, 0, 1]]",
            {"operation": "greens_theorem"},
            "pi",
        ),
        (
            "surface_integrals",
            "[[y, y*z, z^2], [2, 5]]",
            {"operation": "gauss_divergence"},
            "150*pi",
        ),
        (
            "differential_forms",
            "[[-y, x], 1]",
            {"operation": "exterior_derivative"},
            "2",
        ),
    ],
)
def test_solve_json_covers_all_eleven_calculator_modules(
    module_id: str,
    expression: str,
    parameters: dict[str, object],
    expected_substring: str,
) -> None:
    raw = solve_json(
        json.dumps(
            {
                "expression": expression,
                "module_id": module_id,
                "parameters": parameters,
            }
        )
    )
    payload = json.loads(raw)
    assert payload["ok"] is True
    data = payload["data"]
    assert data["status"] in {"success", "success_with_warnings"}
    primary = data["calculation"]["primary_result"]
    assert expected_substring in primary["value"]["canonical_text"]
    assert primary["value"]["latex"]
    assert data["procedure"]["steps"]


def test_solve_json_preserves_nested_substeps_for_quadratic_equation() -> None:
    raw = solve_json(
        json.dumps(
            {
                "expression": "x^2 - 5x + 6 = 0",
                "module_id": "equations",
                "parameters": {"variable": "x"},
            }
        )
    )
    payload = json.loads(raw)
    assert payload["ok"] is True
    root_step = payload["data"]["procedure"]["steps"][0]
    assert len(root_step["sub_steps"]) >= 3


def test_solve_json_rejects_invalid_json_and_unsafe_input_cleanly() -> None:
    malformed = json.loads(solve_json("{not-json"))
    assert malformed["ok"] is False
    assert malformed["error"]

    unsafe = json.loads(
        solve_json(
            json.dumps(
                {
                    "expression": "__import__('os').system('echo pwn')",
                    "module_id": "derivatives",
                    "parameters": {"variable": "x", "order": 1},
                }
            )
        )
    )
    assert unsafe["ok"] is True
    assert unsafe["data"]["status"] == "invalid_input"


def test_preview_latex_json_returns_latex_variables_or_structured_error() -> None:
    ok_res = json.loads(
        preview_latex_json(
            json.dumps({"expression": "x^2 + sin(y)", "module_id": "derivatives"})
        )
    )
    assert ok_res["ok"] is True
    assert ok_res["valid"] is True
    assert ok_res["latex"]
    assert ok_res["variables"] == ["x", "y"]

    bad_res = json.loads(
        preview_latex_json(
            json.dumps({"expression": "x^2 + * 3", "module_id": "derivatives"})
        )
    )
    assert bad_res["ok"] is True
    assert bad_res["valid"] is False
    assert bad_res["error"]


def test_build_graph_json_and_table_emit_strict_json_without_nan() -> None:
    graph_raw = build_graph_json(
        json.dumps(
            {
                "expressions": ["y = x^2 - 4", "y < x + 1"],
                "x_range": [-6, 6],
                "y_range": [-6, 6],
                "view": "2d",
            }
        )
    )
    assert "NaN" not in graph_raw
    assert "Infinity" not in graph_raw
    graph = json.loads(graph_raw)
    assert graph["ok"] is True
    assert graph["data"]["traces"]
    assert graph["data"]["notable_points"]

    table = json.loads(
        evaluate_table_json(
            json.dumps(
                {
                    "expressions": ["y = x^2"],
                    "x_start": -2,
                    "x_end": 2,
                    "step": 1,
                }
            )
        )
    )
    assert table["ok"] is True
    assert table["data"]["headers"] == ["x", "y = x^2"]
    assert len(table["data"]["rows"]) == 5


def test_bundle_math_core_contains_pure_python_engine_without_qt(tmp_path) -> None:
    import ast
    import zipfile

    from scripts.bundle_math_core import build_bundle

    out_zip = tmp_path / "math-core.zip"
    path, count, size = build_bundle(out_zip)
    assert path == out_zip
    assert count > 20
    assert size > 10_000

    with zipfile.ZipFile(out_zip) as archive:
        names = set(archive.namelist())
        assert "src/web_bridge.py" in names
        assert "src/infrastructure/parsing/grammar.lark" in names
        assert "lark/__init__.py" in names
        assert not any("PySide" in name or "sqlite" in name for name in names)
        for name in names:
            if name.endswith(".py"):
                ast.parse(archive.read(name), filename=name, feature_version=(3, 12))

