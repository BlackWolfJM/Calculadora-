"""Empaqueta el núcleo matemático Python puro en `web/public/math-core.zip`.

Incluye únicamente el motor desacoplado de PySide6/SQLite (`src/domain`,
`src/application`, `src/infrastructure/parsing` + `grammar.lark`,
`sympy_adapter.py`, `graphing_workspace.py`, `plotting.py`,
`src/presentation/structured_catalog.py`, `src/web_bridge.py`) y el paquete
puro `lark` para evitar depender de `micropip` / PyPI en el navegador.
"""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "web" / "public" / "math-core.zip"
FIXED_TIME = (2026, 1, 1, 0, 0, 0)

EXPLICIT_FILES = (
    "src/__init__.py",
    "src/web_bridge.py",
    "src/application/__init__.py",
    "src/application/build_math_runtime.py",
    "src/application/solve_expression.py",
    "src/infrastructure/__init__.py",
    "src/infrastructure/sympy_adapter.py",
    "src/infrastructure/plotting.py",
    "src/infrastructure/graphing_workspace.py",
    "src/presentation/__init__.py",
    "src/presentation/structured_catalog.py",
)

TREE_ROOTS = (
    "src/domain",
    "src/infrastructure/parsing",
)


def _iter_project_files() -> list[tuple[Path, str]]:
    entries: dict[str, Path] = {}
    for rel in EXPLICIT_FILES:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"Archivo requerido no encontrado: {rel}")
        entries[rel] = path

    for tree_rel in TREE_ROOTS:
        base = ROOT / tree_rel
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            if path.suffix not in {".py", ".lark"}:
                continue
            arcname = path.relative_to(ROOT).as_posix()
            entries[arcname] = path

    return [(entries[key], key) for key in sorted(entries)]


def _iter_lark_files() -> list[tuple[Path, str]]:
    spec = importlib.util.find_spec("lark")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("No se encontró el paquete 'lark' en el entorno Python.")
    lark_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
    files: list[tuple[Path, str]] = []
    for path in sorted(lark_dir.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.suffix not in {".py", ".lark"}:
            continue
        arcname = (Path("lark") / path.relative_to(lark_dir)).as_posix()
        files.append((path, arcname))
    return files


def build_bundle(output_path: Path = DEFAULT_OUTPUT) -> tuple[Path, int, int]:
    """Construye `math-core.zip` determinista y devuelve (ruta, archivos, bytes)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_entries = _iter_project_files() + _iter_lark_files()

    with zipfile.ZipFile(
        output_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for src_path, arcname in all_entries:
            info = zipfile.ZipInfo(arcname, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, src_path.read_bytes())

    return output_path, len(all_entries), output_path.stat().st_size


if __name__ == "__main__":
    out, count, size = build_bundle()
    print(f"BUNDLE_OK path={out} files={count} bytes={size}")
