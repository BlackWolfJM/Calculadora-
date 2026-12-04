"""Generadores puros de trazas Plotly (2D/3D) acotadas y JSON-estrictas.

Todo cálculo numérico ocurre en Python (SymPy + NumPy) con rejillas acotadas
y conversión de valores no finitos a `None` (compatibles con `allow_nan=False`).
Nunca usa `eval`, `exec` ni `sympify` sobre cadenas externas.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp


def _clean_float(val: Any) -> float | None:
    try:
        c = complex(val)
    except Exception:
        return None
    if abs(c.imag) > 1e-8 or not math.isfinite(c.real):
        return None
    return float(c.real)


def _clean_array_1d(arr: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for item in np.asarray(arr).ravel():
        out.append(_clean_float(item))
    return out


def _clean_array_2d(arr: np.ndarray) -> list[list[float | None]]:
    matrix = np.asarray(arr)
    return [[_clean_float(cell) for cell in row] for row in matrix]


def _safe_eval_1d(expr: sp.Expr, var: sp.Symbol, samples: np.ndarray) -> np.ndarray:
    if expr.free_symbols - {var}:
        return np.full(samples.shape, np.nan, dtype=float)
    try:
        fn = sp.lambdify(var, expr, modules="numpy", docstring_limit=0)
        with np.errstate(all="ignore"):
            raw = fn(samples)
            arr = np.broadcast_to(np.asarray(raw), samples.shape)
            if np.iscomplexobj(arr):
                arr = np.where(np.abs(arr.imag) < 1e-8, arr.real, np.nan)
            return np.asarray(arr, dtype=float)
    except Exception:
        return np.full(samples.shape, np.nan, dtype=float)


def _safe_eval_2d(
    expr: sp.Expr,
    u: sp.Symbol,
    v: sp.Symbol,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
) -> np.ndarray:
    if expr.free_symbols - {u, v}:
        return np.full(u_grid.shape, np.nan, dtype=float)
    try:
        fn = sp.lambdify((u, v), expr, modules="numpy", docstring_limit=0)
        with np.errstate(all="ignore"):
            raw = fn(u_grid, v_grid)
            arr = np.broadcast_to(np.asarray(raw), u_grid.shape)
            if np.iscomplexobj(arr):
                arr = np.where(np.abs(arr.imag) < 1e-8, arr.real, np.nan)
            return np.asarray(arr, dtype=float)
    except Exception:
        return np.full(u_grid.shape, np.nan, dtype=float)


def _safe_eval_3d(
    expr: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    z: sp.Symbol,
    xg: np.ndarray,
    yg: np.ndarray,
    zg: np.ndarray,
) -> np.ndarray:
    if expr.free_symbols - {x, y, z}:
        return np.full(xg.shape, np.nan, dtype=float)
    try:
        fn = sp.lambdify((x, y, z), expr, modules="numpy", docstring_limit=0)
        with np.errstate(all="ignore"):
            raw = fn(xg, yg, zg)
            arr = np.broadcast_to(np.asarray(raw), xg.shape)
            if np.iscomplexobj(arr):
                arr = np.where(np.abs(arr.imag) < 1e-8, arr.real, np.nan)
            return np.asarray(arr, dtype=float)
    except Exception:
        return np.full(xg.shape, np.nan, dtype=float)


def _eval_vec_at(
    vec: sp.Matrix, var: sp.Symbol, t0: float
) -> tuple[float, ...] | None:
    vals: list[float] = []
    for comp in vec:
        if comp.free_symbols - {var}:
            return None
        val = _clean_float(comp.subs(var, t0).evalf(15))
        if val is None:
            return None
        vals.append(val)
    return tuple(vals)


def build_curve_plot(
    r_vec: sp.Matrix,
    t_sym: sp.Symbol,
    a: float,
    b: float,
    *,
    t0: float | None = None,
    tangent: sp.Matrix | None = None,
    normal: sp.Matrix | None = None,
    binormal: sp.Matrix | None = None,
    velocity: sp.Matrix | None = None,
    acceleration: sp.Matrix | None = None,
    osculating: bool = True,
    num_samples: int = 200,
) -> tuple[dict[str, Any], ...]:
    """Construye trazas Plotly 2D/3D de r(t), triedro T/N/B y plano osculador."""
    dim = r_vec.rows
    if dim not in (2, 3) or not (math.isfinite(a) and math.isfinite(b)) or a >= b:
        return ()
    n = max(20, min(num_samples, 250))
    ts = np.linspace(a, b, n)
    coords = [_safe_eval_1d(r_vec[i], t_sym, ts) for i in range(dim)]
    valid = np.ones(n, dtype=bool)
    for arr in coords:
        valid &= np.isfinite(arr)
    if not np.any(valid):
        return ()

    traces: list[dict[str, Any]] = []
    if dim == 2:
        xs = [float(coords[0][i]) if valid[i] else None for i in range(n)]
        ys = [float(coords[1][i]) if valid[i] else None for i in range(n)]
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Trayectoria r(t)",
                "x": xs,
                "y": ys,
                "connectgaps": False,
                "line": {"color": "#1E6F5C", "width": 3},
            }
        )
    else:
        xs = [float(coords[0][i]) if valid[i] else None for i in range(n)]
        ys = [float(coords[1][i]) if valid[i] else None for i in range(n)]
        zs = [float(coords[2][i]) if valid[i] else None for i in range(n)]
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": "Trayectoria r(t)",
                "x": xs,
                "y": ys,
                "z": zs,
                "connectgaps": False,
                "line": {"color": "#1E6F5C", "width": 5},
            }
        )

    if t0 is not None and math.isfinite(t0):
        p0 = _eval_vec_at(r_vec, t_sym, t0)
        if p0 is not None:
            if dim == 2:
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "name": f"r({t0:.3g})",
                        "x": [p0[0]],
                        "y": [p0[1]],
                        "marker": {"size": 9, "color": "#C84B31"},
                    }
                )
            else:
                traces.append(
                    {
                        "type": "scatter3d",
                        "mode": "markers",
                        "name": f"r({t0:.3g})",
                        "x": [p0[0]],
                        "y": [p0[1]],
                        "z": [p0[2]],
                        "marker": {"size": 6, "color": "#C84B31"},
                    }
                )

            scale = 1.0
            named_vecs = [
                ("T (tangente)", tangent, "#D97706"),
                ("N (normal)", normal, "#2563EB"),
                ("B (binormal)", binormal, "#7C3AED"),
                ("v (velocidad)", velocity, "#059669"),
                ("a (aceleración)", acceleration, "#DC2626"),
            ]
            t_num: tuple[float, ...] | None = None
            n_num: tuple[float, ...] | None = None
            for label, vec, color in named_vecs:
                if vec is None or vec.rows != dim:
                    continue
                v_num = _eval_vec_at(vec, t_sym, t0)
                if v_num is None:
                    continue
                mag = math.sqrt(sum(c * c for c in v_num))
                if mag < 1e-12:
                    continue
                if label.startswith("T"):
                    t_num = tuple(c / mag for c in v_num)
                elif label.startswith("N"):
                    n_num = tuple(c / mag for c in v_num)
                if dim == 2:
                    ex = _clean_float(p0[0] + scale * v_num[0])
                    ey = _clean_float(p0[1] + scale * v_num[1])
                    if ex is None or ey is None:
                        continue
                    traces.append(
                        {
                            "type": "scatter",
                            "mode": "lines+markers",
                            "name": label,
                            "x": [p0[0], ex],
                            "y": [p0[1], ey],
                            "line": {"color": color, "width": 3},
                            "marker": {"size": [4, 8], "color": color},
                        }
                    )
                else:
                    ex = _clean_float(p0[0] + scale * v_num[0])
                    ey = _clean_float(p0[1] + scale * v_num[1])
                    ez = _clean_float(p0[2] + scale * v_num[2])
                    if ex is None or ey is None or ez is None:
                        continue
                    traces.append(
                        {
                            "type": "scatter3d",
                            "mode": "lines",
                            "name": label,
                            "x": [p0[0], ex],
                            "y": [p0[1], ey],
                            "z": [p0[2], ez],
                            "line": {"color": color, "width": 6},
                        }
                    )

            if dim == 3 and osculating and t_num is not None and n_num is not None:
                grid = np.linspace(-0.9, 0.9, 5)
                aa, bb = np.meshgrid(grid, grid)
                px = p0[0] + aa * t_num[0] + bb * n_num[0]
                py = p0[1] + aa * t_num[1] + bb * n_num[1]
                pz = p0[2] + aa * t_num[2] + bb * n_num[2]
                traces.append(
                    {
                        "type": "surface",
                        "name": "Plano osculador",
                        "x": _clean_array_2d(px),
                        "y": _clean_array_2d(py),
                        "z": _clean_array_2d(pz),
                        "opacity": 0.32,
                        "showscale": False,
                        "colorscale": [[0, "#F59E0B"], [1, "#F59E0B"]],
                    }
                )
    return tuple(traces)


def build_region_2d_plot(
    outer_sym: sp.Symbol,
    inner_sym: sp.Symbol,
    a: float,
    b: float,
    g1: sp.Expr,
    g2: sp.Expr,
    *,
    outer_is_x: bool = True,
    polar: bool = False,
    num_samples: int = 100,
) -> tuple[dict[str, Any], ...]:
    """Construye trazas Plotly 2D de una región de integración sombreada."""
    if not (math.isfinite(a) and math.isfinite(b)) or a >= b:
        return ()
    n = max(20, min(num_samples, 160))
    s = np.linspace(a, b, n)
    low = _safe_eval_1d(g1, outer_sym, s)
    high = _safe_eval_1d(g2, outer_sym, s)
    mask = np.isfinite(low) & np.isfinite(high)
    if not np.any(mask):
        return ()
    s_v, l_v, h_v = s[mask], low[mask], high[mask]

    if polar:
        # outer_sym = theta, inner_sym = r
        x_lo, y_lo = l_v * np.cos(s_v), l_v * np.sin(s_v)
        x_hi, y_hi = h_v * np.cos(s_v), h_v * np.sin(s_v)
    elif outer_is_x:
        x_lo, y_lo = s_v, l_v
        x_hi, y_hi = s_v, h_v
    else:
        x_lo, y_lo = l_v, s_v
        x_hi, y_hi = h_v, s_v

    poly_x = np.concatenate([x_lo, x_hi[::-1], [x_lo[0]]])
    poly_y = np.concatenate([y_lo, y_hi[::-1], [y_lo[0]]])

    return (
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Región D",
            "x": _clean_array_1d(poly_x),
            "y": _clean_array_1d(poly_y),
            "fill": "toself",
            "fillcolor": "rgba(30, 111, 92, 0.24)",
            "line": {"color": "#1E6F5C", "width": 2},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Frontera inferior ({inner_sym.name})",
            "x": _clean_array_1d(x_lo),
            "y": _clean_array_1d(y_lo),
            "line": {"color": "#2563EB", "width": 2.5},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Frontera superior ({inner_sym.name})",
            "x": _clean_array_1d(x_hi),
            "y": _clean_array_1d(y_hi),
            "line": {"color": "#D97706", "width": 2.5, "dash": "dash"},
        },
    )


def build_region_3d_plot(
    x_sym: sp.Symbol,
    y_sym: sp.Symbol,
    x_range: tuple[float, float],
    y_lower: sp.Expr,
    y_upper: sp.Expr,
    z_lower: sp.Expr,
    z_upper: sp.Expr,
    *,
    grid_n: int = 22,
) -> tuple[dict[str, Any], ...]:
    """Construye superficies 3D superior/inferior acotadas para un volumen W."""
    ax, bx = x_range
    if not (math.isfinite(ax) and math.isfinite(bx)) or ax >= bx:
        return ()
    n = max(10, min(grid_n, 28))
    xs = np.linspace(ax, bx, n)
    yl = _safe_eval_1d(y_lower, x_sym, xs)
    yh = _safe_eval_1d(y_upper, x_sym, xs)
    u_frac = np.linspace(0.0, 1.0, n)
    xg = np.broadcast_to(xs[:, None], (n, n))
    yg = yl[:, None] + (yh - yl)[:, None] * u_frac[None, :]
    z1 = _safe_eval_2d(z_lower, x_sym, y_sym, xg, yg)
    z2 = _safe_eval_2d(z_upper, x_sym, y_sym, xg, yg)

    return (
        {
            "type": "surface",
            "name": "Techo z₂(x,y)",
            "x": _clean_array_2d(xg),
            "y": _clean_array_2d(yg),
            "z": _clean_array_2d(z2),
            "opacity": 0.55,
            "showscale": False,
            "colorscale": [[0, "#1E6F5C"], [1, "#34D399"]],
        },
        {
            "type": "surface",
            "name": "Base z₁(x,y)",
            "x": _clean_array_2d(xg),
            "y": _clean_array_2d(yg),
            "z": _clean_array_2d(z1),
            "opacity": 0.45,
            "showscale": False,
            "colorscale": [[0, "#2563EB"], [1, "#93C5FD"]],
        },
    )


def build_vector_field_plot(
    field_vec: sp.Matrix,
    vars_tuple: tuple[sp.Symbol, ...],
    bounds: tuple[tuple[float, float], ...],
    *,
    potential: sp.Expr | None = None,
    grid_2d: int = 11,
    grid_3d: int = 5,
) -> tuple[dict[str, Any], ...]:
    """Construye trazas Plotly para campos vectoriales 2D/3D y equipotenciales."""
    dim = field_vec.rows
    if dim not in (2, 3) or len(vars_tuple) != dim or len(bounds) != dim:
        return ()
    for lo, hi in bounds:
        if (
            not (math.isfinite(lo) and math.isfinite(hi))
            or lo >= hi
            or not math.isfinite(hi - lo)
        ):
            return ()

    traces: list[dict[str, Any]] = []
    if dim == 2:
        x_sym, y_sym = vars_tuple
        (x0, x1), (y0, y1) = bounds
        n = max(5, min(grid_2d, 15))
        xs = np.linspace(x0, x1, n)
        ys = np.linspace(y0, y1, n)
        xg, yg = np.meshgrid(xs, ys)
        u = _safe_eval_2d(field_vec[0], x_sym, y_sym, xg, yg)
        v = _safe_eval_2d(field_vec[1], x_sym, y_sym, xg, yg)
        mags = np.hypot(u, v)
        step = min((x1 - x0) / max(n - 1, 1), (y1 - y0) / max(n - 1, 1)) * 0.72
        if not math.isfinite(step) or step <= 0:
            return ()
        shaft_x: list[float | None] = []
        shaft_y: list[float | None] = []
        for i in range(n):
            for j in range(n):
                ux, vy, m = float(u[i, j]), float(v[i, j]), float(mags[i, j])
                if not (math.isfinite(ux) and math.isfinite(vy) and m > 1e-12):
                    continue
                dx = (ux / m) * step
                dy = (vy / m) * step
                px, py = float(xg[i, j]), float(yg[i, j])
                ex, ey = px + dx, py + dy
                ah = 0.28
                lx = ex - ah * (dx + 0.5 * dy)
                ly = ey - ah * (dy - 0.5 * dx)
                rx = ex - ah * (dx - 0.5 * dy)
                ry = ey - ah * (dy + 0.5 * dx)
                coords_ok = all(
                    math.isfinite(c) for c in (px, py, ex, ey, lx, ly, rx, ry)
                )
                if not coords_ok:
                    continue
                shaft_x.extend([px, ex, None, lx, ex, rx, None])
                shaft_y.extend([py, ey, None, ly, ey, ry, None])

        if potential is not None:
            cn = 35
            cxs = np.linspace(x0, x1, cn)
            cys = np.linspace(y0, y1, cn)
            cxg, cyg = np.meshgrid(cxs, cys)
            phi_vals = _safe_eval_2d(potential, x_sym, y_sym, cxg, cyg)
            traces.append(
                {
                    "type": "contour",
                    "name": "Equipotenciales φ(x,y)=c",
                    "x": _clean_array_1d(cxs),
                    "y": _clean_array_1d(cys),
                    "z": _clean_array_2d(phi_vals),
                    "contours": {"coloring": "lines"},
                    "showscale": False,
                    "opacity": 0.65,
                }
            )
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Campo vectorial F(x,y)",
                "x": shaft_x,
                "y": shaft_y,
                "connectgaps": False,
                "line": {"color": "#1E6F5C", "width": 2},
            }
        )
    else:
        x_sym, y_sym, z_sym = vars_tuple[0], vars_tuple[1], vars_tuple[2]
        x0, x1 = bounds[0]
        y0, y1 = bounds[1]
        z0, z1 = bounds[2]
        n = max(3, min(grid_3d, 6))
        xs = np.linspace(x0, x1, n)
        ys = np.linspace(y0, y1, n)
        zs = np.linspace(z0, z1, n)
        xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
        u = _safe_eval_3d(field_vec[0], x_sym, y_sym, z_sym, xg, yg, zg)
        v = _safe_eval_3d(field_vec[1], x_sym, y_sym, z_sym, xg, yg, zg)
        w = _safe_eval_3d(field_vec[2], x_sym, y_sym, z_sym, xg, yg, zg)
        valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
        if np.any(valid):
            traces.append(
                {
                    "type": "cone",
                    "name": "Campo F(x,y,z)",
                    "x": _clean_array_1d(xg[valid]),
                    "y": _clean_array_1d(yg[valid]),
                    "z": _clean_array_1d(zg[valid]),
                    "u": _clean_array_1d(u[valid]),
                    "v": _clean_array_1d(v[valid]),
                    "w": _clean_array_1d(w[valid]),
                    "sizemode": "scaled",
                    "sizeref": 0.6,
                    "colorscale": "Viridis",
                }
            )
    return tuple(traces)


def build_surface_plot(
    r_vec: sp.Matrix,
    u_sym: sp.Symbol,
    v_sym: sp.Symbol,
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    *,
    normal_sign: int = 1,
    field_vec: sp.Matrix | None = None,
    xyz: tuple[sp.Symbol, sp.Symbol, sp.Symbol] | None = None,
    grid_n: int = 26,
) -> tuple[dict[str, Any], ...]:
    """Construye trazas Plotly 3D para superficie r(u,v), normales, borde y flujo."""
    if r_vec.rows != 3:
        return ()
    u0, u1 = u_range
    v0, v1 = v_range
    if not all(math.isfinite(val) for val in (u0, u1, v0, v1)) or u0 >= u1 or v0 >= v1:
        return ()

    n = max(12, min(grid_n, 35))
    us = np.linspace(u0, u1, n)
    vs = np.linspace(v0, v1, n)
    ug, vg = np.meshgrid(us, vs)
    xg = _safe_eval_2d(r_vec[0], u_sym, v_sym, ug, vg)
    yg = _safe_eval_2d(r_vec[1], u_sym, v_sym, ug, vg)
    zg = _safe_eval_2d(r_vec[2], u_sym, v_sym, ug, vg)

    ru = r_vec.diff(u_sym)
    rv = r_vec.diff(v_sym)
    cross = sp.Integer(1 if normal_sign >= 0 else -1) * ru.cross(rv)

    surface_trace: dict[str, Any] = {
        "type": "surface",
        "name": "Superficie S",
        "x": _clean_array_2d(xg),
        "y": _clean_array_2d(yg),
        "z": _clean_array_2d(zg),
        "opacity": 0.78,
        "showscale": False,
        "colorscale": "Teal",
    }

    if field_vec is not None and xyz is not None and field_vec.rows == 3:
        sub = {xyz[0]: r_vec[0], xyz[1]: r_vec[1], xyz[2]: r_vec[2]}
        norm_c = sp.sqrt(cross.dot(cross))
        flux_density = field_vec.subs(sub, simultaneous=True).dot(cross) / norm_c
        sc = _safe_eval_2d(flux_density, u_sym, v_sym, ug, vg)
        surface_trace["surfacecolor"] = _clean_array_2d(sc)
        surface_trace["colorscale"] = "RdBu"
        surface_trace["showscale"] = True

    traces: list[dict[str, Any]] = [surface_trace]

    # Frontera ∂S (4 lados del dominio de parámetros)
    bx = (
        list(xg[0, :])
        + [np.nan]
        + list(xg[-1, :])
        + [np.nan]
        + list(xg[:, 0])
        + [np.nan]
        + list(xg[:, -1])
    )
    by = (
        list(yg[0, :])
        + [np.nan]
        + list(yg[-1, :])
        + [np.nan]
        + list(yg[:, 0])
        + [np.nan]
        + list(yg[:, -1])
    )
    bz = (
        list(zg[0, :])
        + [np.nan]
        + list(zg[-1, :])
        + [np.nan]
        + list(zg[:, 0])
        + [np.nan]
        + list(zg[:, -1])
    )
    traces.append(
        {
            "type": "scatter3d",
            "mode": "lines",
            "name": "Frontera ∂S",
            "x": [_clean_float(val) for val in bx],
            "y": [_clean_float(val) for val in by],
            "z": [_clean_float(val) for val in bz],
            "connectgaps": False,
            "line": {"color": "#D97706", "width": 5},
        }
    )

    # Normales unitarias submuestreadas (5×5)
    sn = 5
    sus = np.linspace(u0, u1, sn + 2)[1:-1]
    svs = np.linspace(v0, v1, sn + 2)[1:-1]
    sug, svg = np.meshgrid(sus, svs)
    sxg = _safe_eval_2d(r_vec[0], u_sym, v_sym, sug, svg)
    syg = _safe_eval_2d(r_vec[1], u_sym, v_sym, sug, svg)
    szg = _safe_eval_2d(r_vec[2], u_sym, v_sym, sug, svg)
    nx = _safe_eval_2d(cross[0], u_sym, v_sym, sug, svg)
    ny = _safe_eval_2d(cross[1], u_sym, v_sym, sug, svg)
    nz = _safe_eval_2d(cross[2], u_sym, v_sym, sug, svg)
    nmag = np.sqrt(nx * nx + ny * ny + nz * nz)
    scale = 0.45
    nlx: list[float | None] = []
    nly: list[float | None] = []
    nlz: list[float | None] = []
    for i in range(sn):
        for j in range(sn):
            m = float(nmag[i, j])
            px, py, pz = float(sxg[i, j]), float(syg[i, j]), float(szg[i, j])
            if not (
                math.isfinite(m)
                and m > 1e-10
                and math.isfinite(px)
                and math.isfinite(py)
                and math.isfinite(pz)
            ):
                continue
            ex = _clean_float(px + scale * float(nx[i, j]) / m)
            ey = _clean_float(py + scale * float(ny[i, j]) / m)
            ez = _clean_float(pz + scale * float(nz[i, j]) / m)
            if ex is None or ey is None or ez is None:
                continue
            nlx.extend([px, ex, None])
            nly.extend([py, ey, None])
            nlz.extend([pz, ez, None])
    if nlx:
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": "Normales orientadas n̂",
                "x": nlx,
                "y": nly,
                "z": nlz,
                "connectgaps": False,
                "line": {"color": "#DC2626", "width": 4},
            }
        )
    return tuple(traces)
