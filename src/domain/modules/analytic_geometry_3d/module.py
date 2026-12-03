"""Módulo registrado `analytic_geometry_3d` (VEC-03 y VEC-04)."""

from __future__ import annotations

from src.domain.math_types.typed_input import TypedModuleBase
from src.domain.modules.analytic_geometry_3d.operations import (
    op_angle_line_plane,
    op_angle_planes,
    op_dist_lines,
    op_dist_point_line,
    op_dist_point_plane,
    op_line_point_dir,
    op_line_two_points,
    op_plane_point_normal,
    op_plane_three_points,
    op_planes_intersection,
)
from src.infrastructure.sympy_adapter import SympyAdapter


class AnalyticGeometry3DModule(TypedModuleBase):
    """Rectas, planos, distancias y ángulos en R³ (VEC-03, VEC-04)."""

    def __init__(self, adapter: SympyAdapter) -> None:
        super().__init__(
            module_id="analytic_geometry_3d",
            adapter=adapter,
            handlers={
                "line_point_dir": op_line_point_dir,
                "line_two_points": op_line_two_points,
                "plane_point_normal": op_plane_point_normal,
                "plane_three_points": op_plane_three_points,
                "planes_intersection": op_planes_intersection,
                "dist_point_line": op_dist_point_line,
                "dist_point_plane": op_dist_point_plane,
                "dist_lines": op_dist_lines,
                "angle_planes": op_angle_planes,
                "angle_line_plane": op_angle_line_plane,
            },
        )
