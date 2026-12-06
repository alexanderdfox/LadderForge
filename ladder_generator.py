"""Blender script & add-on to convert SVG files and 2D lines, arcs, and polygons into 3D ladders with rungs.

Supports:
- SVG files (.svg): <line>, <polyline>, <polygon>, <rect>, <circle>, <ellipse>, <path>
  (M/L/H/V/C/S/Q/T/A/Z commands), <g> groups, <use>, and SVG transforms.
- Mesh objects: single 2D lines, open polylines, subdivided arcs, closed edge loops,
  planar polygon faces (n-gons or triangulated boundary outlines), and branching wireframes.
- Curve objects: POLY, BEZIER, and NURBS splines (open lines/arcs and cyclic polygons/circles).

Usage:
1. Blender UI / Text Editor:
   - Open this file in Blender's Scripting workspace and click "Run Script"
     (or install it via Edit > Preferences > Add-ons > Install from Disk).
   - Open the 3D Viewport Sidebar (N) -> "Ladder" tab:
     * Pick an .svg file and click "Import SVG & Build Ladders", OR
     * Select 2D Mesh/Curve objects and click "Convert 2D to 3D Ladders".
2. Command line (headless):
   blender --background --python ladder_generator.py -- --svg drawing.svg --output /tmp/ladders.blend
   blender --background your_scene.blend --python ladder_generator.py -- --convert
   blender --background --python ladder_generator.py -- --demo --output /tmp/ladders.blend
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Iterable, Sequence

import bmesh
import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector
from mathutils.geometry import interpolate_bezier

bl_info = {
    "name": "2D / SVG to 3D Ladder Converter",
    "author": "Antigravity",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Ladder",
    "description": "Convert SVGs and 2D lines, arcs, and polygons into 3D ladders with rungs",
    "category": "Mesh",
}

EPSILON = 1e-6
SHARP_CORNER_DEG = 20.0


@dataclass(frozen=True)
class LadderConfig:
    """Configuration parameters for 3D ladder mesh generation."""

    ladder_width: float = 0.50
    offset_mode: str = "IN_PLANE"  # 'IN_PLANE' or 'NORMAL'
    plane_mode: str = "AUTO"  # 'AUTO', 'XY', 'XZ', 'YZ'

    rail_profile: str = "ROUND"  # 'ROUND' or 'RECTANGLE'
    rail_radius: float = 0.025
    rail_depth: float = 0.035
    rail_segments: int = 12

    rung_spacing: float = 0.30
    rung_profile: str = "ROUND"  # 'ROUND' or 'RECTANGLE'
    rung_radius: float = 0.015
    rung_depth: float = 0.015
    rung_segments: int = 10
    end_margin: float = 0.15
    rung_extension: float = 0.0
    corner_rungs: bool = False

    curve_resolution: int = 16
    miter_limit: float = 2.5
    separate_outputs: str = "PER_OBJECT"  # 'PER_OBJECT' or 'PER_SHAPE'
    keep_source: bool = True
    hide_source: bool = False

    svg_scale_mode: str = "FIXED"  # 'FIXED' or 'AUTO_FIT'
    svg_scale: float = 0.01
    svg_fit_size: float = 5.0
    svg_center: bool = True

    auto_export_stl: bool = True
    stl_output_path: str = ""
    stl_export_mode: str = "COMBINED"  # 'COMBINED' or 'PER_OBJECT'
    stl_scale: float = 1.0
    stl_ascii: bool = False


@dataclass
class Path2D:
    """A single polyline path extracted from an SVG, 2D mesh, or curve."""

    points: list[Vector]
    closed: bool
    label: str = ""


# ---------------------------------------------------------------------------
# Path Extraction (Curves & Meshes)
# ---------------------------------------------------------------------------


def _deduplicate_consecutive(points: Sequence[Vector], tol: float = 1e-5) -> list[Vector]:
    """Remove consecutive near-duplicate points from a sequence."""
    result: list[Vector] = []
    for pt in points:
        if not result or (pt - result[-1]).length > tol:
            result.append(pt.copy())
    return result


def _simplify_collinear(points: list[Vector], closed: bool, angle_tol: float = 1e-4) -> list[Vector]:
    """Merge consecutive collinear segments while preserving corners and curve detail."""
    n = len(points)
    if n <= 2:
        return points

    keep: list[Vector] = []
    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            keep.append(points[i])
            continue
        prev_pt = points[(i - 1) % n]
        curr_pt = points[i]
        next_pt = points[(i + 1) % n]
        v1 = curr_pt - prev_pt
        v2 = next_pt - curr_pt
        if v1.length <= EPSILON or v2.length <= EPSILON:
            continue
        if v1.normalized().cross(v2.normalized()).length > angle_tol or v1.dot(v2) < 0.0:
            keep.append(curr_pt)
    return keep if len(keep) >= (3 if closed else 2) else points


def _extract_bezier_spline(spline, resolution_override: int) -> Path2D | None:
    """Sample a Blender BEZIER spline into a Path2D."""
    bps = spline.bezier_points
    count = len(bps)
    if count < 2:
        return None

    res = resolution_override if resolution_override > 0 else max(1, spline.resolution_u)
    closed = bool(spline.use_cyclic_u)
    # Blender's io_curve_svg marks 2-point <line> curves as cyclic; treat straight 2-point
    # cyclic splines as open 2-point lines instead of degenerate loops.
    if count == 2 and closed:
        p0, p1 = bps[0], bps[1]
        straight_fwd = p0.handle_right_type == "VECTOR" and p1.handle_left_type == "VECTOR"
        straight_back = p1.handle_right_type == "VECTOR" and p0.handle_left_type == "VECTOR"
        if straight_fwd and straight_back:
            return Path2D(points=[p0.co.copy(), p1.co.copy()], closed=False)
        seg_a = interpolate_bezier(p0.co, p0.handle_right, p1.handle_left, p1.co, res + 1)
        seg_b = interpolate_bezier(p1.co, p1.handle_right, p0.handle_left, p0.co, res + 1)
        all_pts = _deduplicate_consecutive(seg_a + seg_b[1:])
        simplified = _simplify_collinear(all_pts, closed=False)
        if len(simplified) == 2:
            return Path2D(points=simplified, closed=False)
    seg_count = count if closed else count - 1

    pts: list[Vector] = []
    for i in range(seg_count):
        bp0 = bps[i]
        bp1 = bps[(i + 1) % count]
        if bp0.handle_right_type == "VECTOR" and bp1.handle_left_type == "VECTOR":
            seg_pts = [bp0.co.copy(), bp1.co.copy()]
        else:
            seg_pts = interpolate_bezier(bp0.co, bp0.handle_right, bp1.handle_left, bp1.co, res + 1)
        if i == 0:
            pts.extend(seg_pts)
        else:
            pts.extend(seg_pts[1:])

    pts = _deduplicate_consecutive(pts)
    if closed and len(pts) > 2 and (pts[-1] - pts[0]).length <= 1e-5:
        pts.pop()

    pts = _simplify_collinear(pts, closed)
    min_pts = 3 if closed else 2
    return Path2D(points=pts, closed=closed) if len(pts) >= min_pts else None


def _extract_nurbs_spline_via_mesh(
    obj: bpy.types.Object,
    spline_index: int,
    resolution_override: int,
    depsgraph: bpy.types.Depsgraph,
) -> list[Path2D]:
    """Evaluate a single NURBS spline by temporarily converting a 3D wireframe copy."""
    src_spline = obj.data.splines[spline_index]
    temp_curve = bpy.data.curves.new(name="__ladder_tmp_curve", type="CURVE")
    temp_obj = bpy.data.objects.new(name="__ladder_tmp_obj", object_data=temp_curve)
    temp_mesh = None
    try:
        temp_curve.dimensions = "3D"
        temp_curve.bevel_depth = 0.0
        temp_curve.extrude = 0.0
        res = resolution_override if resolution_override > 0 else max(1, src_spline.resolution_u)
        temp_curve.resolution_u = res

        new_spline = temp_curve.splines.new(type="NURBS")
        n_pts = len(src_spline.points)
        if n_pts > 1:
            new_spline.points.add(n_pts - 1)
        for idx, pt in enumerate(src_spline.points):
            new_spline.points[idx].co = pt.co
        new_spline.use_cyclic_u = src_spline.use_cyclic_u
        new_spline.use_bezier_u = src_spline.use_bezier_u
        new_spline.use_endpoint_u = src_spline.use_endpoint_u
        new_spline.order_u = src_spline.order_u
        new_spline.resolution_u = res

        bpy.context.scene.collection.objects.link(temp_obj)
        depsgraph.update()
        eval_obj = temp_obj.evaluated_get(depsgraph)
        temp_mesh = bpy.data.meshes.new_from_object(eval_obj)
        return _extract_paths_from_mesh_data(temp_mesh)
    finally:
        if temp_mesh is not None and temp_mesh.name in bpy.data.meshes:
            bpy.data.meshes.remove(temp_mesh)
        if temp_obj.name in bpy.data.objects:
            bpy.data.objects.remove(temp_obj, do_unlink=True)
        if temp_curve.name in bpy.data.curves:
            bpy.data.curves.remove(temp_curve)


def _extract_paths_from_curve(
    obj: bpy.types.Object,
    curve_resolution: int,
    depsgraph: bpy.types.Depsgraph,
) -> list[Path2D]:
    """Extract all open/closed paths from a Blender CURVE object in object local space."""
    paths: list[Path2D] = []
    for idx, spline in enumerate(obj.data.splines):
        if spline.type == "POLY":
            pts = _deduplicate_consecutive([Vector(p.co[:3]) for p in spline.points])
            closed = bool(spline.use_cyclic_u)
            if closed and len(pts) > 2 and (pts[-1] - pts[0]).length <= 1e-5:
                pts.pop()
            if len(pts) >= (3 if closed else 2):
                paths.append(Path2D(points=pts, closed=closed))
        elif spline.type == "BEZIER":
            path = _extract_bezier_spline(spline, curve_resolution)
            if path is not None:
                paths.append(path)
        elif spline.type == "NURBS":
            paths.extend(_extract_nurbs_spline_via_mesh(obj, idx, curve_resolution, depsgraph))
    return paths


def _trace_edge_graph(verts: list[Vector], edges: list[tuple[int, int]]) -> list[Path2D]:
    """Trace an undirected edge graph into maximal non-branching open paths and closed loops."""
    if not edges:
        return []

    adj: dict[int, list[tuple[int, int]]] = {}
    for edge_idx, (u, v) in enumerate(edges):
        if u == v:
            continue
        adj.setdefault(u, []).append((v, edge_idx))
        adj.setdefault(v, []).append((u, edge_idx))

    visited_edges: set[int] = set()
    paths: list[Path2D] = []

    def walk_chain(start_v: int, first_next: int, first_edge: int) -> Path2D:
        visited_edges.add(first_edge)
        chain_indices = [start_v, first_next]
        prev_v = start_v
        curr_v = first_next

        while True:
            if curr_v == start_v:
                # Returned to start: closed loop
                pts = _deduplicate_consecutive([verts[i] for i in chain_indices[:-1]])
                return Path2D(points=pts, closed=True)

            neighbors = adj.get(curr_v, [])
            if len(neighbors) != 2:
                # Reached endpoint or branching junction
                break

            picked = None
            for nxt_v, e_idx in neighbors:
                if e_idx not in visited_edges:
                    picked = (nxt_v, e_idx)
                    break
            if picked is None:
                break

            nxt_v, e_idx = picked
            visited_edges.add(e_idx)
            chain_indices.append(nxt_v)
            prev_v, curr_v = curr_v, nxt_v

        pts = _deduplicate_consecutive([verts[i] for i in chain_indices])
        return Path2D(points=pts, closed=False)

    # 1. Start from all non-degree-2 vertices (open ends and junctions)
    for v_idx, neighbors in sorted(adj.items()):
        if len(neighbors) == 2:
            continue
        for nxt_v, e_idx in neighbors:
            if e_idx not in visited_edges:
                path = walk_chain(v_idx, nxt_v, e_idx)
                if len(path.points) >= (3 if path.closed else 2):
                    paths.append(path)

    # 2. Remaining unvisited edges form pure degree-2 closed loops
    for v_idx, neighbors in sorted(adj.items()):
        for nxt_v, e_idx in neighbors:
            if e_idx not in visited_edges:
                path = walk_chain(v_idx, nxt_v, e_idx)
                if len(path.points) >= (3 if path.closed else 2):
                    paths.append(path)

    return paths


def _extract_paths_from_mesh_data(mesh: bpy.types.Mesh) -> list[Path2D]:
    """Extract 2D lines, arcs, and polygon boundary loops from a Mesh datablock."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        verts = [v.co.copy() for v in bm.verts]
        has_faces = len(bm.faces) > 0

        # Wire edges (no faces) + polygon boundary edges (1 adjacent face)
        # ignore interior triangulation diagonals (2+ adjacent faces).
        selected_edges: list[tuple[int, int]] = []
        for edge in bm.edges:
            link_count = len(edge.link_faces)
            if link_count == 0 or (has_faces and link_count == 1):
                selected_edges.append((edge.verts[0].index, edge.verts[1].index))

        # Fallback: if a closed 2D surface somehow had no boundary edges (e.g. non-manifold)
        if not selected_edges and bm.edges:
            selected_edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]

        return _trace_edge_graph(verts, selected_edges)
    finally:
        bm.free()


def extract_paths(
    obj: bpy.types.Object,
    curve_resolution: int,
    depsgraph: bpy.types.Depsgraph,
) -> list[Path2D]:
    """Extract Path2D polylines from a Mesh or Curve object in local space."""
    if obj.type == "CURVE":
        return _extract_paths_from_curve(obj, curve_resolution, depsgraph)
    if obj.type == "MESH":
        eval_obj = obj.evaluated_get(depsgraph)
        temp_mesh = bpy.data.meshes.new_from_object(eval_obj)
        try:
            return _extract_paths_from_mesh_data(temp_mesh)
        finally:
            bpy.data.meshes.remove(temp_mesh)
    return []


# ---------------------------------------------------------------------------
# SVG Parsing & Path Extraction
# ---------------------------------------------------------------------------

_SVG_CMD_OR_NUM_RE = re.compile(
    r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
)
_SVG_NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_SVG_TRANSFORM_RE = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
_SVG_SKIP_CONTAINERS = {"defs", "clipPath", "mask", "pattern", "symbol", "marker", "title", "desc", "metadata"}


def _svg_local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _mat3_mul(a: Matrix, b: Matrix) -> Matrix:
    return a @ b


def _mat3_translate(tx: float, ty: float) -> Matrix:
    return Matrix(((1.0, 0.0, tx), (0.0, 1.0, ty), (0.0, 0.0, 1.0)))


def _mat3_scale(sx: float, sy: float) -> Matrix:
    return Matrix(((sx, 0.0, 0.0), (0.0, sy, 0.0), (0.0, 0.0, 1.0)))


def _mat3_rotate(deg: float, cx: float = 0.0, cy: float = 0.0) -> Matrix:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = Matrix(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
    if cx != 0.0 or cy != 0.0:
        return _mat3_translate(cx, cy) @ rot @ _mat3_translate(-cx, -cy)
    return rot


def _parse_svg_transform(attr: str | None) -> Matrix:
    """Parse an SVG transform attribute string into a 3x3 2D affine Matrix."""
    mat = Matrix.Identity(3)
    if not attr:
        return mat
    for name, raw_args in _SVG_TRANSFORM_RE.findall(attr):
        vals = [float(x) for x in _SVG_NUM_RE.findall(raw_args)]
        fn = name.strip().lower()
        if fn == "matrix" and len(vals) >= 6:
            a, b, c, d, e, f = vals[:6]
            step = Matrix(((a, c, e), (b, d, f), (0.0, 0.0, 1.0)))
        elif fn == "translate" and vals:
            tx = vals[0]
            ty = vals[1] if len(vals) > 1 else 0.0
            step = _mat3_translate(tx, ty)
        elif fn == "scale" and vals:
            sx = vals[0]
            sy = vals[1] if len(vals) > 1 else sx
            step = _mat3_scale(sx, sy)
        elif fn == "rotate" and vals:
            deg = vals[0]
            cx = vals[1] if len(vals) >= 3 else 0.0
            cy = vals[2] if len(vals) >= 3 else 0.0
            step = _mat3_rotate(deg, cx, cy)
        elif fn == "skewx" and vals:
            step = Matrix(((1.0, math.tan(math.radians(vals[0])), 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        elif fn == "skewy" and vals:
            step = Matrix(((1.0, 0.0, 0.0), (math.tan(math.radians(vals[0])), 1.0, 0.0), (0.0, 0.0, 1.0)))
        else:
            continue
        mat = _mat3_mul(mat, step)
    return mat


def _apply_svg_matrix(mat: Matrix, x: float, y: float) -> Vector:
    v = mat @ Vector((x, y, 1.0))
    return Vector((v.x, v.y, 0.0))


def _parse_svg_length(val: str | None, default: float = 0.0) -> float:
    if not val:
        return default
    m = _SVG_NUM_RE.match(val.strip())
    return float(m.group(0)) if m else default


def _sample_svg_cubic(
    p0: Vector, p1: Vector, p2: Vector, p3: Vector, steps: int
) -> list[Vector]:
    """Sample a cubic Bezier segment excluding p0 and including p3."""
    return [
        ((1 - t) ** 3) * p0
        + 3 * ((1 - t) ** 2) * t * p1
        + 3 * (1 - t) * (t ** 2) * p2
        + (t ** 3) * p3
        for t in (i / steps for i in range(1, steps + 1))
    ]


def _sample_svg_quadratic(p0: Vector, p1: Vector, p2: Vector, steps: int) -> list[Vector]:
    """Sample a quadratic Bezier segment excluding p0 and including p2."""
    return [
        ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2
        for t in (i / steps for i in range(1, steps + 1))
    ]


def _vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
    dot = ux * vx + uy * vy
    mag = math.hypot(ux, uy) * math.hypot(vx, vy)
    if mag <= EPSILON:
        return 0.0
    ang = math.acos(max(-1.0, min(1.0, dot / mag)))
    if ux * vy - uy * vx < 0.0:
        ang = -ang
    return ang


def _sample_svg_arc(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
    resolution: int,
) -> list[Vector]:
    """Sample an SVG elliptical arc (W3C center parameterization) excluding start and including end."""
    if math.hypot(x2 - x1, y2 - y1) <= EPSILON:
        return []
    rx = abs(rx)
    ry = abs(ry)
    if rx <= EPSILON or ry <= EPSILON:
        return [Vector((x2, y2, 0.0))]

    phi = math.radians(x_rot_deg % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    dx2 = (x1 - x2) * 0.5
    dy2 = (y1 - y2) * 0.5
    x1p = cos_phi * dx2 + sin_phi * dy2
    y1p = -sin_phi * dx2 + cos_phi * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s_lam = math.sqrt(lam)
        rx *= s_lam
        ry *= s_lam

    rx2 = rx * rx
    ry2 = ry * ry
    x1p2 = x1p * x1p
    y1p2 = y1p * y1p

    denom = rx2 * y1p2 + ry2 * x1p2
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    factor = math.sqrt(num / denom) if denom > EPSILON else 0.0
    if large_arc == sweep:
        factor = -factor

    cxp = factor * (rx * y1p) / ry
    cyp = factor * (-ry * x1p) / rx

    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) * 0.5
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) * 0.5

    ux = (x1p - cxp) / rx
    uy = (y1p - cyp) / ry
    vx = (-x1p - cxp) / rx
    vy = (-y1p - cyp) / ry

    theta1 = _vec_angle(1.0, 0.0, ux, uy)
    dtheta = _vec_angle(ux, uy, vx, vy)
    if sweep == 0 and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep == 1 and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    steps = max(4, int(math.ceil(abs(dtheta) / (math.pi * 0.5) * max(4, resolution))))
    pts: list[Vector] = []
    for i in range(1, steps + 1):
        ang = theta1 + dtheta * (i / steps)
        px = rx * math.cos(ang)
        py = ry * math.sin(ang)
        x = cos_phi * px - sin_phi * py + cx
        y = sin_phi * px + cos_phi * py + cy
        pts.append(Vector((x, y, 0.0)))
    pts[-1] = Vector((x2, y2, 0.0))
    return pts


def _tokenize_svg_path(d: str) -> list[str]:
    """Tokenize SVG path 'd' attribute, handling compact arc flags (e.g. '0150' -> '0','1','50')."""
    tokens: list[str] = []
    i = 0
    n = len(d)
    cmd = ""
    arg_idx = 0

    while i < n:
        ch = d[i]
        if ch.isspace() or ch == ",":
            i += 1
            continue
        if ch in "MmLlHhVvCcSsQqTtAaZz":
            tokens.append(ch)
            cmd = ch
            arg_idx = 0
            i += 1
            continue

        # In A/a commands, arguments 3 and 4 (0-indexed in a 7-arg tuple) are single-digit 0/1 flags
        if cmd in ("A", "a") and (arg_idx % 7) in (3, 4) and ch in ("0", "1"):
            tokens.append(ch)
            arg_idx += 1
            i += 1
            continue

        m = _SVG_NUM_RE.match(d, i)
        if m:
            tokens.append(m.group(0))
            arg_idx += 1
            i = m.end()
        else:
            i += 1

    return tokens


def _parse_svg_path_data(d: str, resolution: int) -> list[tuple[list[Vector], bool]]:
    """Parse an SVG <path d='...'> string into raw (points, closed) subpaths in SVG user space."""
    tokens = _tokenize_svg_path(d)
    subpaths: list[tuple[list[Vector], bool]] = []
    cur_pts: list[Vector] = []
    cx = cy = 0.0
    sx = sy = 0.0
    last_cmd = ""
    last_ctrl: Vector | None = None
    i = 0
    n = len(tokens)
    steps = max(4, resolution)

    def flush_subpath(closed: bool) -> None:
        nonlocal cur_pts
        if cur_pts:
            subpaths.append((cur_pts, closed))
            cur_pts = []

    def next_float() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    def is_num_ahead(needed: int = 1) -> bool:
        if i + needed > n:
            return False
        for k in range(needed):
            if tokens[i + k] in "MmLlHhVvCcSsQqTtAaZz":
                return False
        return True

    cmd = ""
    while i < n:
        tok = tokens[i]
        if tok in "MmLlHhVvCcSsQqTtAaZz":
            cmd = tok
            i += 1
        elif cmd == "":
            i += 1
            continue

        if cmd in ("Z", "z"):
            flush_subpath(closed=True)
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = cmd
            cmd = ""
            continue

        if cmd in ("M", "m"):
            first_pair = True
            while is_num_ahead(2):
                x, y = next_float(), next_float()
                if cmd == "m":
                    x += cx
                    y += cy
                if first_pair:
                    flush_subpath(closed=False)
                    sx, sy = x, y
                    cur_pts = [Vector((x, y, 0.0))]
                    first_pair = False
                else:
                    cur_pts.append(Vector((x, y, 0.0)))
                cx, cy = x, y
                last_ctrl = None
                last_cmd = cmd
            # Subsequent implicit coordinates after M/m behave as L/l
            cmd = "L" if cmd == "M" else "l"
            continue

        if cmd in ("L", "l"):
            while is_num_ahead(2):
                x, y = next_float(), next_float()
                if cmd == "l":
                    x += cx
                    y += cy
                if not cur_pts:
                    cur_pts = [Vector((cx, cy, 0.0))]
                cur_pts.append(Vector((x, y, 0.0)))
                cx, cy = x, y
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("H", "h"):
            while is_num_ahead(1):
                x = next_float() + (cx if cmd == "h" else 0.0)
                if not cur_pts:
                    cur_pts = [Vector((cx, cy, 0.0))]
                cur_pts.append(Vector((x, cy, 0.0)))
                cx = x
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("V", "v"):
            while is_num_ahead(1):
                y = next_float() + (cy if cmd == "v" else 0.0)
                if not cur_pts:
                    cur_pts = [Vector((cx, cy, 0.0))]
                cur_pts.append(Vector((cx, y, 0.0)))
                cy = y
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("C", "c"):
            while is_num_ahead(6):
                x1, y1, x2, y2, x, y = (next_float() for _ in range(6))
                if cmd == "c":
                    x1 += cx
                    y1 += cy
                    x2 += cx
                    y2 += cy
                    x += cx
                    y += cy
                p0 = Vector((cx, cy, 0.0))
                p1 = Vector((x1, y1, 0.0))
                p2 = Vector((x2, y2, 0.0))
                p3 = Vector((x, y, 0.0))
                if not cur_pts:
                    cur_pts = [p0]
                cur_pts.extend(_sample_svg_cubic(p0, p1, p2, p3, steps))
                cx, cy = x, y
                last_ctrl = p2
                last_cmd = cmd
        elif cmd in ("S", "s"):
            while is_num_ahead(4):
                x2, y2, x, y = (next_float() for _ in range(4))
                if cmd == "s":
                    x2 += cx
                    y2 += cy
                    x += cx
                    y += cy
                p0 = Vector((cx, cy, 0.0))
                if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                    p1 = p0 * 2.0 - last_ctrl
                else:
                    p1 = p0
                p2 = Vector((x2, y2, 0.0))
                p3 = Vector((x, y, 0.0))
                if not cur_pts:
                    cur_pts = [p0]
                cur_pts.extend(_sample_svg_cubic(p0, p1, p2, p3, steps))
                cx, cy = x, y
                last_ctrl = p2
                last_cmd = cmd
        elif cmd in ("Q", "q"):
            while is_num_ahead(4):
                x1, y1, x, y = (next_float() for _ in range(4))
                if cmd == "q":
                    x1 += cx
                    y1 += cy
                    x += cx
                    y += cy
                p0 = Vector((cx, cy, 0.0))
                p1 = Vector((x1, y1, 0.0))
                p2 = Vector((x, y, 0.0))
                if not cur_pts:
                    cur_pts = [p0]
                cur_pts.extend(_sample_svg_quadratic(p0, p1, p2, steps))
                cx, cy = x, y
                last_ctrl = p1
                last_cmd = cmd
        elif cmd in ("T", "t"):
            while is_num_ahead(2):
                x, y = next_float(), next_float()
                if cmd == "t":
                    x += cx
                    y += cy
                p0 = Vector((cx, cy, 0.0))
                if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                    p1 = p0 * 2.0 - last_ctrl
                else:
                    p1 = p0
                p2 = Vector((x, y, 0.0))
                if not cur_pts:
                    cur_pts = [p0]
                cur_pts.extend(_sample_svg_quadratic(p0, p1, p2, steps))
                cx, cy = x, y
                last_ctrl = p1
                last_cmd = cmd
        elif cmd in ("A", "a"):
            while is_num_ahead(7):
                rx, ry, rot, large_arc, sweep, x, y = (next_float() for _ in range(7))
                if cmd == "a":
                    x += cx
                    y += cy
                if not cur_pts:
                    cur_pts = [Vector((cx, cy, 0.0))]
                cur_pts.extend(
                    _sample_svg_arc(cx, cy, rx, ry, rot, int(round(large_arc)), int(round(sweep)), x, y, steps)
                )
                cx, cy = x, y
                last_ctrl = None
                last_cmd = cmd
        else:
            break

    flush_subpath(closed=False)
    return subpaths


def _parse_svg_points_attr(raw: str | None) -> list[Vector]:
    nums = [float(x) for x in _SVG_NUM_RE.findall(raw or "")]
    return [Vector((nums[i], nums[i + 1], 0.0)) for i in range(0, len(nums) - 1, 2)]


def _extract_svg_element_shapes(
    elem: ET.Element,
    parent_mat: Matrix,
    id_map: dict[str, ET.Element],
    resolution: int,
    out_shapes: list[tuple[list[Vector], bool, str]],
) -> None:
    """Recursively collect raw SVG shapes (points in SVG coords, closed, label)."""
    tag = _svg_local_tag(elem.tag)
    if tag in _SVG_SKIP_CONTAINERS:
        return
    if elem.attrib.get("display", "").strip().lower() == "none":
        return
    if elem.attrib.get("visibility", "").strip().lower() == "hidden":
        return

    mat = _mat3_mul(parent_mat, _parse_svg_transform(elem.attrib.get("transform")))
    label = elem.attrib.get("id", "").strip() or tag

    if tag in ("svg", "g", "a"):
        for child in elem:
            _extract_svg_element_shapes(child, mat, id_map, resolution, out_shapes)
        return

    if tag == "use":
        href = elem.attrib.get("href") or elem.attrib.get("{http://www.w3.org/1999/xlink}href", "")
        target_id = href.lstrip("#").strip()
        target = id_map.get(target_id)
        if target is not None:
            ux = _parse_svg_length(elem.attrib.get("x"), 0.0)
            uy = _parse_svg_length(elem.attrib.get("y"), 0.0)
            use_mat = _mat3_mul(mat, _mat3_translate(ux, uy)) if (ux or uy) else mat
            _extract_svg_element_shapes(target, use_mat, id_map, resolution, out_shapes)
        return

    raw_items: list[tuple[list[Vector], bool]] = []
    if tag == "line":
        x1 = _parse_svg_length(elem.attrib.get("x1"))
        y1 = _parse_svg_length(elem.attrib.get("y1"))
        x2 = _parse_svg_length(elem.attrib.get("x2"))
        y2 = _parse_svg_length(elem.attrib.get("y2"))
        raw_items.append(([Vector((x1, y1, 0.0)), Vector((x2, y2, 0.0))], False))
    elif tag == "polyline":
        pts = _parse_svg_points_attr(elem.attrib.get("points"))
        if len(pts) >= 2:
            raw_items.append((pts, False))
    elif tag == "polygon":
        pts = _parse_svg_points_attr(elem.attrib.get("points"))
        if len(pts) >= 3:
            raw_items.append((pts, True))
    elif tag == "rect":
        x = _parse_svg_length(elem.attrib.get("x"))
        y = _parse_svg_length(elem.attrib.get("y"))
        w = _parse_svg_length(elem.attrib.get("width"))
        h = _parse_svg_length(elem.attrib.get("height"))
        if w > EPSILON and h > EPSILON:
            rx = min(_parse_svg_length(elem.attrib.get("rx")), w * 0.5)
            ry = min(_parse_svg_length(elem.attrib.get("ry")), h * 0.5)
            if rx > 0.0 and ry <= 0.0:
                ry = min(rx, h * 0.5)
            elif ry > 0.0 and rx <= 0.0:
                rx = min(ry, w * 0.5)
            if rx > EPSILON and ry > EPSILON:
                d_rect = (
                    f"M {x + rx} {y} H {x + w - rx} "
                    f"A {rx} {ry} 0 0 1 {x + w} {y + ry} V {y + h - ry} "
                    f"A {rx} {ry} 0 0 1 {x + w - rx} {y + h} H {x + rx} "
                    f"A {rx} {ry} 0 0 1 {x} {y + h - ry} V {y + ry} "
                    f"A {rx} {ry} 0 0 1 {x + rx} {y} Z"
                )
                raw_items.extend(_parse_svg_path_data(d_rect, max(4, resolution // 2)))
            else:
                raw_items.append(
                    (
                        [
                            Vector((x, y, 0.0)),
                            Vector((x + w, y, 0.0)),
                            Vector((x + w, y + h, 0.0)),
                            Vector((x, y + h, 0.0)),
                        ],
                        True,
                    )
                )
    elif tag == "circle":
        cx = _parse_svg_length(elem.attrib.get("cx"))
        cy = _parse_svg_length(elem.attrib.get("cy"))
        r = _parse_svg_length(elem.attrib.get("r"))
        if r > EPSILON:
            segs = max(16, resolution * 2)
            pts = [
                Vector((cx + r * math.cos(2.0 * math.pi * k / segs), cy + r * math.sin(2.0 * math.pi * k / segs), 0.0))
                for k in range(segs)
            ]
            raw_items.append((pts, True))
    elif tag == "ellipse":
        cx = _parse_svg_length(elem.attrib.get("cx"))
        cy = _parse_svg_length(elem.attrib.get("cy"))
        rx = _parse_svg_length(elem.attrib.get("rx"))
        ry = _parse_svg_length(elem.attrib.get("ry"))
        if rx > EPSILON and ry > EPSILON:
            segs = max(16, resolution * 2)
            pts = [
                Vector((cx + rx * math.cos(2.0 * math.pi * k / segs), cy + ry * math.sin(2.0 * math.pi * k / segs), 0.0))
                for k in range(segs)
            ]
            raw_items.append((pts, True))
    elif tag == "path":
        d = elem.attrib.get("d", "")
        if d.strip():
            raw_items.extend(_parse_svg_path_data(d, resolution))

    for sub_idx, (pts, closed) in enumerate(raw_items):
        transformed = [_apply_svg_matrix(mat, p.x, p.y) for p in pts]
        item_label = f"{label}_{sub_idx + 1:02d}" if len(raw_items) > 1 else label
        out_shapes.append((transformed, closed, item_label))


def extract_paths_from_svg(filepath: str, cfg: LadderConfig) -> list[Path2D]:
    """Parse an SVG file into scaled, Y-flipped Blender XY Path2D objects."""
    abs_path = bpy.path.abspath(filepath)
    tree = ET.parse(abs_path)
    root = tree.getroot()

    id_map: dict[str, ET.Element] = {}
    for el in root.iter():
        el_id = el.attrib.get("id")
        if el_id:
            id_map[el_id] = el

    res = cfg.curve_resolution if cfg.curve_resolution > 0 else 16
    raw_shapes: list[tuple[list[Vector], bool, str]] = []
    _extract_svg_element_shapes(root, Matrix.Identity(3), id_map, res, raw_shapes)
    if not raw_shapes:
        return []

    # Flip Y so SVG +Y (down) becomes Blender +Y (up), then compute global bounds
    flipped_shapes: list[tuple[list[Vector], bool, str]] = []
    all_x: list[float] = []
    all_y: list[float] = []
    for pts, closed, label in raw_shapes:
        f_pts = [Vector((p.x, -p.y, 0.0)) for p in pts]
        flipped_shapes.append((f_pts, closed, label))
        for p in f_pts:
            all_x.append(p.x)
            all_y.append(p.y)

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    cx = (min_x + max_x) * 0.5 if cfg.svg_center else 0.0
    cy = (min_y + max_y) * 0.5 if cfg.svg_center else 0.0

    span = max(max_x - min_x, max_y - min_y)
    if cfg.svg_scale_mode == "AUTO_FIT" and span > EPSILON:
        scale = cfg.svg_fit_size / span
    else:
        scale = cfg.svg_scale

    paths: list[Path2D] = []
    for f_pts, closed, label in flipped_shapes:
        scaled = [Vector(((p.x - cx) * scale, (p.y - cy) * scale, 0.0)) for p in f_pts]
        deduped = _deduplicate_consecutive(scaled, tol=1e-5)
        if closed and len(deduped) > 2 and (deduped[-1] - deduped[0]).length <= 1e-5:
            deduped.pop()
        deduped = _simplify_collinear(deduped, closed)
        if len(deduped) >= (3 if closed else 2):
            paths.append(Path2D(points=deduped, closed=closed, label=label))

    return paths


# ---------------------------------------------------------------------------
# 2D Plane & Offset Math
# ---------------------------------------------------------------------------


def detect_plane_normal(points: Sequence[Vector], plane_mode: str) -> Vector:
    """Determine the 2D plane normal for a path, using Newell's method or explicit axis."""
    if plane_mode == "XY":
        return Vector((0.0, 0.0, 1.0))
    if plane_mode == "XZ":
        return Vector((0.0, 1.0, 0.0))
    if plane_mode == "YZ":
        return Vector((1.0, 0.0, 0.0))

    # AUTO mode: Newell's method gives a robust area-weighted normal for arcs & polygons
    n = len(points)
    if n >= 3:
        newell = Vector((0.0, 0.0, 0.0))
        for i in range(n):
            p0 = points[i]
            p1 = points[(i + 1) % n]
            newell.x += (p0.y - p1.y) * (p0.z + p1.z)
            newell.y += (p0.z - p1.z) * (p0.x + p1.x)
            newell.z += (p0.x - p1.x) * (p0.y + p1.y)
        if newell.length > 1e-6:
            newell.normalize()
            # Keep normal consistently oriented toward +Z (then +Y, then +X)
            if abs(newell.z) > 0.5 and newell.z < 0.0:
                newell.negate()
            elif abs(newell.z) <= 0.5 and abs(newell.y) > 0.5 and newell.y < 0.0:
                newell.negate()
            elif abs(newell.z) <= 0.5 and abs(newell.y) <= 0.5 and newell.x < 0.0:
                newell.negate()
            return newell

    # Fallback for straight 2-point lines or collinear polylines
    if n >= 2:
        for i in range(n - 1):
            d = points[i + 1] - points[i]
            if d.length > EPSILON:
                d.normalize()
                if abs(d.z) < 0.98:
                    # Prefer plane whose normal is closest to +Z and orthogonal to d
                    up = Vector((0.0, 0.0, 1.0))
                    side = d.cross(up).normalized()
                    return side.cross(d).normalized()
                return Vector((0.0, 1.0, 0.0))

    return Vector((0.0, 0.0, 1.0))


def _project_to_plane(points: Sequence[Vector], normal: Vector) -> list[Vector]:
    """Compute segment tangent vectors projected orthogonal to the plane normal."""
    n = len(points)
    result: list[Vector] = []
    for p in points:
        result.append(p - normal * p.dot(normal))
    return result


def _compute_corner_frames(
    points: Sequence[Vector],
    closed: bool,
    normal: Vector,
    miter_limit: float,
) -> tuple[list[Vector], list[Vector], list[float]]:
    """Compute unit tangents, lateral miter vectors (scaled for constant rail width), and turn angles."""
    n = len(points)
    tangents: list[Vector] = []
    miters: list[Vector] = []
    turn_angles: list[float] = []

    def seg_dir(i0: int, i1: int) -> Vector:
        d = points[i1] - points[i0]
        d = d - normal * d.dot(normal)
        return d.normalized() if d.length > EPSILON else Vector((1.0, 0.0, 0.0))

    for i in range(n):
        if closed:
            d_in = seg_dir((i - 1) % n, i)
            d_out = seg_dir(i, (i + 1) % n)
        elif i == 0:
            d_in = seg_dir(0, 1)
            d_out = d_in
        elif i == n - 1:
            d_in = seg_dir(n - 2, n - 1)
            d_out = d_in
        else:
            d_in = seg_dir(i - 1, i)
            d_out = seg_dir(i, i + 1)

        n_in = d_in.cross(normal)
        if n_in.length <= EPSILON:
            n_in = Vector((0.0, 1.0, 0.0))
        else:
            n_in.normalize()

        n_out = d_out.cross(normal)
        if n_out.length <= EPSILON:
            n_out = n_in.copy()
        else:
            n_out.normalize()

        dot = max(-1.0, min(1.0, d_in.dot(d_out)))
        angle = math.acos(dot)
        turn_angles.append(angle)

        avg_tan = d_in + d_out
        if avg_tan.length <= EPSILON:
            # 180-degree reversal fallback
            tangents.append(d_out)
            miters.append(n_out)
            continue

        avg_tan.normalize()
        tangents.append(avg_tan)

        miter_dir = n_in + n_out
        if miter_dir.length <= EPSILON:
            miters.append(n_out)
            continue

        miter_dir.normalize()
        denom = miter_dir.dot(n_out)
        scale = 1.0 / denom if abs(denom) > 1e-4 else miter_limit
        scale = min(scale, miter_limit)
        miters.append(miter_dir * scale)

    return tangents, miters, turn_angles


# ---------------------------------------------------------------------------
# Rung Placement Logic
# ---------------------------------------------------------------------------


def _sample_even_positions(span: float, spacing: float, margin: float, closed: bool) -> list[float]:
    """Return distance offsets along a span of given length for evenly spaced rungs."""
    if span <= EPSILON or spacing <= EPSILON:
        return []

    if closed:
        count = max(3, int(round(span / spacing)))
        step = span / count
        return [i * step for i in range(count)]

    usable = span - 2.0 * margin
    if usable < -EPSILON:
        # Short segment: put a single centered rung if margin isn't overly tight
        return [span * 0.5] if span >= spacing * 0.35 else []
    if usable <= EPSILON:
        return [span * 0.5]

    count = max(1, int(math.floor(usable / spacing)) + 1)
    if count == 1:
        return [span * 0.5]
    actual_step = usable / (count - 1)
    return [margin + i * actual_step for i in range(count)]


def _compute_rungs(
    path: Path2D,
    left_rail: Sequence[Vector],
    right_rail: Sequence[Vector],
    miters: Sequence[Vector],
    turn_angles: Sequence[float],
    normal: Vector,
    cfg: LadderConfig,
) -> list[tuple[Vector, Vector]]:
    """Compute (start_pt, end_pt) pairs for every rung along a ladder path."""
    pts = path.points
    n = len(pts)
    closed = path.closed
    seg_count = n if closed else n - 1
    if seg_count <= 0:
        return []

    sharp_rad = math.radians(SHARP_CORNER_DEG)
    is_sharp = [
        (turn_angles[i] > sharp_rad) if (closed or 0 < i < n - 1) else False
        for i in range(n)
    ]

    rungs: list[tuple[Vector, Vector]] = []
    half_w = cfg.ladder_width * 0.5
    rung_clear = cfg.rung_radius * 1.15

    # Case 1: Smooth closed loop (e.g. circle, ellipse, smooth rounded polygon)
    if closed and not any(is_sharp):
        cum_len = [0.0]
        for i in range(seg_count):
            seg_len = (pts[(i + 1) % n] - pts[i]).length
            cum_len.append(cum_len[-1] + seg_len)
        total_len = cum_len[-1]
        for s in _sample_even_positions(total_len, cfg.rung_spacing, 0.0, closed=True):
            p_l, p_r = _interpolate_rail_pair(left_rail, right_rail, cum_len, s, closed=True)
            rungs.append((p_l, p_r))
        return rungs

    # Case 2: Open path or polygon with corners -> split into smooth chains at sharp corners
    chains = _split_into_smooth_chains(n, closed, is_sharp)
    for chain_indices in chains:
        # Compute trim at start/end if touching a sharp corner
        start_idx = chain_indices[0]
        end_idx = chain_indices[-1]
        start_trim = cfg.end_margin
        end_trim = cfg.end_margin

        if is_sharp[start_idx]:
            if cfg.offset_mode == "IN_PLANE":
                start_trim = half_w * math.tan(min(math.pi * 0.45, turn_angles[start_idx] * 0.5)) + rung_clear
            else:
                start_trim = rung_clear
        if is_sharp[end_idx]:
            if cfg.offset_mode == "IN_PLANE":
                end_trim = half_w * math.tan(min(math.pi * 0.45, turn_angles[end_idx] * 0.5)) + rung_clear
            else:
                end_trim = rung_clear

        cum_len = [0.0]
        for k in range(len(chain_indices) - 1):
            i0 = chain_indices[k]
            i1 = chain_indices[k + 1]
            cum_len.append(cum_len[-1] + (pts[i1] - pts[i0]).length)
        total_len = cum_len[-1]

        usable = total_len - start_trim - end_trim
        if usable <= EPSILON:
            if total_len >= max(start_trim, end_trim) and total_len >= cfg.rung_radius * 2.5:
                s_vals = [total_len * 0.5]
            else:
                s_vals = []
        else:
            count = max(1, int(math.floor(usable / cfg.rung_spacing)) + 1)
            if count == 1:
                s_vals = [start_trim + usable * 0.5]
            else:
                step = usable / (count - 1)
                s_vals = [start_trim + i * step for i in range(count)]

        chain_left = [left_rail[idx] for idx in chain_indices]
        chain_right = [right_rail[idx] for idx in chain_indices]

        # Interpolate rung endpoints; use exact perpendicular projection on segments
        # touching a sharp corner so miter asymmetry never skews the rung.
        seg_count_chain = len(chain_indices) - 1
        for s in s_vals:
            placed = False
            for k in range(seg_count_chain):
                s0 = cum_len[k]
                s1 = cum_len[k + 1]
                if s <= s1 + EPSILON or k == seg_count_chain - 1:
                    i0 = chain_indices[k]
                    i1 = chain_indices[k + 1]
                    if is_sharp[i0] or is_sharp[i1]:
                        p0 = pts[i0]
                        p1 = pts[i1]
                        seg_vec = p1 - p0
                        if seg_vec.length > EPSILON:
                            seg_dir = seg_vec.normalized()
                            if cfg.offset_mode == "IN_PLANE":
                                perp = seg_dir.cross(normal).normalized() * half_w
                            else:
                                perp = normal * half_w
                            center = p0 + seg_dir * max(0.0, min(seg_vec.length, s - s0))
                            rungs.append((center - perp, center + perp))
                            placed = True
                            break
                    span = s1 - s0
                    t = 0.0 if span <= EPSILON else max(0.0, min(1.0, (s - s0) / span))
                    rungs.append((chain_left[k].lerp(chain_left[k + 1], t), chain_right[k].lerp(chain_right[k + 1], t)))
                    placed = True
                    break
            if not placed:
                rungs.append((chain_left[-1].copy(), chain_right[-1].copy()))

    if cfg.corner_rungs:
        for i in range(n):
            if is_sharp[i]:
                rungs.append((left_rail[i].copy(), right_rail[i].copy()))

    return rungs


def _split_into_smooth_chains(n: int, closed: bool, is_sharp: list[bool]) -> list[list[int]]:
    """Split vertex indices [0..n-1] into edge chains bounded by sharp corners."""
    if not closed:
        chains: list[list[int]] = []
        current = [0]
        for i in range(1, n):
            current.append(i)
            if is_sharp[i] and i < n - 1:
                chains.append(current)
                current = [i]
        chains.append(current)
        return chains

    sharp_indices = [i for i in range(n) if is_sharp[i]]
    if not sharp_indices:
        return [list(range(n)) + [0]]

    chains = []
    k_count = len(sharp_indices)
    for k in range(k_count):
        start = sharp_indices[k]
        end = sharp_indices[(k + 1) % k_count]
        chain = [start]
        idx = (start + 1) % n
        while idx != end:
            chain.append(idx)
            idx = (idx + 1) % n
        chain.append(end)
        chains.append(chain)
    return chains


def _interpolate_rail_pair(
    left_rail: Sequence[Vector],
    right_rail: Sequence[Vector],
    cum_len: Sequence[float],
    s: float,
    closed: bool,
) -> tuple[Vector, Vector]:
    """Interpolate corresponding points on left and right rails at arc length s."""
    seg_count = len(cum_len) - 1
    n = len(left_rail)
    for i in range(seg_count):
        s0 = cum_len[i]
        s1 = cum_len[i + 1]
        if s <= s1 + EPSILON or i == seg_count - 1:
            span = s1 - s0
            t = 0.0 if span <= EPSILON else max(0.0, min(1.0, (s - s0) / span))
            i0 = i
            i1 = (i + 1) % n if closed else i + 1
            p_l = left_rail[i0].lerp(left_rail[i1], t)
            p_r = right_rail[i0].lerp(right_rail[i1], t)
            return p_l, p_r
    return left_rail[-1].copy(), right_rail[-1].copy()


# ---------------------------------------------------------------------------
# BMesh Sweep Primitives
# ---------------------------------------------------------------------------


def _unit_profile_offsets(profile: str, segments: int) -> list[tuple[float, float]]:
    """Return normalized 2D cross-section offsets (u_in_plane, v_normal) in [-1, 1]."""
    if profile == "RECTANGLE":
        return [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]

    seg = max(4, segments)
    pts: list[tuple[float, float]] = []
    for i in range(seg):
        theta = 2.0 * math.pi * i / seg
        pts.append((math.cos(theta), math.sin(theta)))
    return pts


def _add_swept_rail(
    bm: bmesh.types.BMesh,
    rail_points: Sequence[Vector],
    miters: Sequence[Vector],
    normal: Vector,
    closed: bool,
    cfg: LadderConfig,
) -> None:
    """Sweep a 3D tube or rectangular bar along a rail path into BMesh."""
    n = len(rail_points)
    if n < (3 if closed else 2):
        return

    unit_pts = _unit_profile_offsets(cfg.rail_profile, cfg.rail_segments)
    smooth_sides = cfg.rail_profile == "ROUND"

    if cfg.rail_profile == "ROUND":
        r_u = cfg.rail_radius
        r_v = cfg.rail_radius
    else:
        r_u = cfg.rail_radius
        r_v = cfg.rail_depth

    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(n):
        center = rail_points[i]
        if cfg.offset_mode == "IN_PLANE":
            # In-plane miter vector keeps constant width around corners; normal is unscaled
            u_vec = miters[i] * r_u
            v_vec = normal * r_v
        else:
            # For normal-offset wall ladders, compute segment perpendicular in plane
            if closed:
                d_in = (rail_points[i] - rail_points[(i - 1) % n])
                d_out = (rail_points[(i + 1) % n] - rail_points[i])
            elif i == 0:
                d_in = d_out = rail_points[1] - rail_points[0]
            elif i == n - 1:
                d_in = d_out = rail_points[-1] - rail_points[-2]
            else:
                d_in = rail_points[i] - rail_points[i - 1]
                d_out = rail_points[i + 1] - rail_points[i]
            n_in = d_in.normalized().cross(normal).normalized() if d_in.length > EPSILON else Vector((1.0, 0.0, 0.0))
            n_out = d_out.normalized().cross(normal).normalized() if d_out.length > EPSILON else n_in
            m_dir = n_in + n_out
            if m_dir.length > EPSILON:
                m_dir.normalize()
                denom = m_dir.dot(n_out)
                scale = min(cfg.miter_limit, 1.0 / denom) if abs(denom) > 1e-4 else cfg.miter_limit
                u_vec = m_dir * (scale * r_u)
            else:
                u_vec = n_out * r_u
            v_vec = normal * r_v

        ring = [bm.verts.new(center + u_vec * u + v_vec * v) for (u, v) in unit_pts]
        rings.append(ring)

    ring_len = len(unit_pts)
    seg_count = n if closed else n - 1
    for i in range(seg_count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        for j in range(ring_len):
            j_next = (j + 1) % ring_len
            face = bm.faces.new((r0[j], r0[j_next], r1[j_next], r1[j]))
            face.smooth = smooth_sides

    if not closed:
        cap_start = bm.faces.new(list(reversed(rings[0])))
        cap_start.smooth = False
        cap_end = bm.faces.new(rings[-1])
        cap_end.smooth = False


def _add_rung(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    p_end: Vector,
    normal: Vector,
    cfg: LadderConfig,
) -> None:
    """Create a 3D cylindrical or rectangular rung between p_start and p_end."""
    axis = p_end - p_start
    length = axis.length
    if length <= EPSILON:
        return

    axis_dir = axis / length
    if cfg.rung_extension != 0.0:
        p_start = p_start - axis_dir * cfg.rung_extension
        p_end = p_end + axis_dir * cfg.rung_extension

    # Orthonormal cross-section basis (u_vec, v_vec) perpendicular to axis_dir
    v_vec = normal - axis_dir * normal.dot(axis_dir)
    if v_vec.length <= EPSILON:
        ref = Vector((1.0, 0.0, 0.0)) if abs(axis_dir.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        v_vec = axis_dir.cross(ref).normalized()
    else:
        v_vec.normalize()
    u_vec = axis_dir.cross(v_vec).normalized()

    unit_pts = _unit_profile_offsets(cfg.rung_profile, cfg.rung_segments)
    smooth_sides = cfg.rung_profile == "ROUND"
    r_u = cfg.rung_radius
    r_v = cfg.rung_radius if cfg.rung_profile == "ROUND" else cfg.rung_depth

    ring0 = [bm.verts.new(p_start + u_vec * (u * r_u) + v_vec * (v * r_v)) for (u, v) in unit_pts]
    ring1 = [bm.verts.new(p_end + u_vec * (u * r_u) + v_vec * (v * r_v)) for (u, v) in unit_pts]

    ring_len = len(unit_pts)
    for j in range(ring_len):
        j_next = (j + 1) % ring_len
        face = bm.faces.new((ring0[j], ring0[j_next], ring1[j_next], ring1[j]))
        face.smooth = smooth_sides

    cap0 = bm.faces.new(list(reversed(ring0)))
    cap0.smooth = False
    cap1 = bm.faces.new(ring1)
    cap1.smooth = False


def build_ladder_bmesh(paths: Sequence[Path2D], cfg: LadderConfig) -> bmesh.types.BMesh:
    """Build a BMesh containing 3D rails and rungs for all provided 2D paths."""
    bm = bmesh.new()
    half_w = cfg.ladder_width * 0.5

    for path in paths:
        pts = path.points
        if len(pts) < (3 if path.closed else 2):
            continue

        normal = detect_plane_normal(pts, cfg.plane_mode)
        _, miters, turn_angles = _compute_corner_frames(pts, path.closed, normal, cfg.miter_limit)

        if cfg.offset_mode == "IN_PLANE":
            left_rail = [p - m * half_w for p, m in zip(pts, miters)]
            right_rail = [p + m * half_w for p, m in zip(pts, miters)]
        else:
            offset = normal * half_w
            left_rail = [p - offset for p in pts]
            right_rail = [p + offset for p in pts]

        _add_swept_rail(bm, left_rail, miters, normal, path.closed, cfg)
        _add_swept_rail(bm, right_rail, miters, normal, path.closed, cfg)

        rungs = _compute_rungs(path, left_rail, right_rail, miters, turn_angles, normal, cfg)
        for p_l, p_r in rungs:
            _add_rung(bm, p_l, p_r, normal, cfg)

    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ---------------------------------------------------------------------------
# Scene Conversion API
# ---------------------------------------------------------------------------


def _create_ladder_object(
    name: str,
    bm: bmesh.types.BMesh,
    matrix_world: Matrix,
    target_collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a new Mesh object from BMesh with the given transform and collection."""
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    mesh.update()

    new_obj = bpy.data.objects.new(name, mesh)
    new_obj.matrix_world = matrix_world.copy()
    target_collection.objects.link(new_obj)
    return new_obj


def _emit_ladder_objects(
    paths: Sequence[Path2D],
    base_name: str,
    matrix_world: Matrix,
    target_col: bpy.types.Collection,
    cfg: LadderConfig,
) -> list[bpy.types.Object]:
    """Build and link 3D ladder objects from a list of Path2D shapes."""
    created: list[bpy.types.Object] = []
    if cfg.separate_outputs == "PER_SHAPE" and len(paths) > 1:
        for idx, path in enumerate(paths, start=1):
            bm = build_ladder_bmesh([path], cfg)
            try:
                if len(bm.verts) > 0:
                    suffix = path.label if path.label else f"{idx:02d}"
                    ladder_obj = _create_ladder_object(
                        f"{base_name}_{suffix}_Ladder",
                        bm,
                        matrix_world,
                        target_col,
                    )
                    created.append(ladder_obj)
            finally:
                bm.free()
    else:
        bm = build_ladder_bmesh(paths, cfg)
        try:
            if len(bm.verts) > 0:
                ladder_obj = _create_ladder_object(f"{base_name}_Ladder", bm, matrix_world, target_col)
                created.append(ladder_obj)
        finally:
            bm.free()
    return created


def _select_created_objects(created: Sequence[bpy.types.Object], ctx: bpy.types.Context) -> None:
    if not created:
        return
    for sel in list(ctx.selected_objects):
        sel.select_set(False)
    for obj in created:
        obj.select_set(True)
    ctx.view_layer.objects.active = created[-1]


def _run_stl_export_op(filepath: str, cfg: LadderConfig) -> None:
    """Invoke Blender's native STL exporter for the currently selected objects."""
    if hasattr(bpy.ops.wm, "stl_export"):
        bpy.ops.wm.stl_export(
            filepath=filepath,
            ascii_format=cfg.stl_ascii,
            export_selected_objects=True,
            global_scale=cfg.stl_scale,
            apply_modifiers=True,
        )
    elif hasattr(bpy.ops.export_mesh, "stl"):
        bpy.ops.export_mesh.stl(
            filepath=filepath,
            ascii=cfg.stl_ascii,
            use_selection=True,
            global_scale=cfg.stl_scale,
            use_mesh_modifiers=True,
        )
    else:
        raise RuntimeError("No STL export operator available in this Blender build.")


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "ladder"


def export_ladders_to_stl(
    objects: Sequence[bpy.types.Object],
    cfg: LadderConfig,
    context: bpy.types.Context | None = None,
    default_dir: str = "",
    default_stem: str = "ladders",
) -> list[str]:
    """Export ladder Mesh objects to one combined STL or one STL per object."""
    ctx = context or bpy.context
    mesh_objs = [o for o in objects if o.type == "MESH"]
    if not mesh_objs:
        return []

    raw_out = cfg.stl_output_path.strip()
    explicit_file = ""
    if raw_out:
        abs_out = bpy.path.abspath(raw_out)
        if abs_out.lower().endswith(".stl"):
            explicit_file = abs_out
            out_dir = os.path.dirname(abs_out) or os.getcwd()
        else:
            out_dir = abs_out
    elif default_dir:
        out_dir = default_dir
    elif bpy.data.filepath:
        out_dir = os.path.dirname(bpy.data.filepath)
    else:
        out_dir = os.path.join(tempfile.gettempdir(), "blender_ladders_stl")

    os.makedirs(out_dir, exist_ok=True)

    prev_selected = list(ctx.selected_objects)
    prev_active = ctx.view_layer.objects.active
    exported: list[str] = []

    try:
        if cfg.stl_export_mode == "PER_OBJECT" and len(mesh_objs) > 1:
            stem_prefix = (
                os.path.splitext(os.path.basename(explicit_file))[0] + "_"
                if explicit_file
                else ""
            )
            for obj in mesh_objs:
                for sel in list(ctx.selected_objects):
                    sel.select_set(False)
                obj.select_set(True)
                ctx.view_layer.objects.active = obj
                out_path = os.path.join(out_dir, f"{stem_prefix}{_sanitize_filename(obj.name)}.stl")
                _run_stl_export_op(out_path, cfg)
                exported.append(out_path)
        else:
            out_path = explicit_file or os.path.join(out_dir, f"{_sanitize_filename(default_stem)}.stl")
            for sel in list(ctx.selected_objects):
                sel.select_set(False)
            for obj in mesh_objs:
                obj.select_set(True)
            ctx.view_layer.objects.active = mesh_objs[-1]
            _run_stl_export_op(out_path, cfg)
            exported.append(out_path)
    finally:
        for sel in list(ctx.selected_objects):
            sel.select_set(False)
        for obj in prev_selected:
            if obj.name in bpy.data.objects:
                obj.select_set(True)
        if prev_active is not None and prev_active.name in bpy.data.objects:
            ctx.view_layer.objects.active = prev_active

    return exported


def convert_objects_to_ladders(
    objects: Iterable[bpy.types.Object],
    cfg: LadderConfig,
    context: bpy.types.Context | None = None,
) -> list[bpy.types.Object]:
    """Convert eligible Mesh and Curve objects into 3D ladder Mesh objects."""
    ctx = context or bpy.context
    depsgraph = ctx.evaluated_depsgraph_get()
    created: list[bpy.types.Object] = []

    for obj in list(objects):
        if obj.type not in {"MESH", "CURVE"}:
            continue

        paths = extract_paths(obj, cfg.curve_resolution, depsgraph)
        if not paths:
            continue

        target_col = obj.users_collection[0] if obj.users_collection else ctx.scene.collection
        obj_created = _emit_ladder_objects(paths, obj.name, obj.matrix_world, target_col, cfg)
        created.extend(obj_created)

        if obj_created:
            if not cfg.keep_source:
                bpy.data.objects.remove(obj, do_unlink=True)
            elif cfg.hide_source:
                obj.hide_set(True)
                obj.hide_render = True

    _select_created_objects(created, ctx)
    if created and cfg.auto_export_stl:
        stem = (
            os.path.splitext(os.path.basename(bpy.data.filepath))[0] + "_ladders"
            if bpy.data.filepath
            else (created[0].name if len(created) == 1 else "ladders")
        )
        exported = export_ladders_to_stl(created, cfg, ctx, default_stem=stem)
        for path in exported:
            print(f"[LadderGenerator] Exported STL: {path}")
    return created


def import_svg_as_ladders(
    filepath: str,
    cfg: LadderConfig,
    context: bpy.types.Context | None = None,
) -> list[bpy.types.Object]:
    """Import an SVG file and convert every line, arc, and polygon into 3D ladders with rungs."""
    ctx = context or bpy.context
    abs_svg = bpy.path.abspath(filepath)
    paths = extract_paths_from_svg(abs_svg, cfg)
    if not paths:
        return []

    base_name = os.path.splitext(os.path.basename(abs_svg))[0] or "SVG"
    created = _emit_ladder_objects(
        paths,
        base_name,
        Matrix.Identity(4),
        ctx.scene.collection,
        cfg,
    )
    _select_created_objects(created, ctx)
    if created and cfg.auto_export_stl:
        svg_dir = os.path.dirname(abs_svg)
        exported = export_ladders_to_stl(
            created,
            cfg,
            ctx,
            default_dir=svg_dir,
            default_stem=f"{base_name}_ladders",
        )
        for path in exported:
            print(f"[LadderGenerator] Exported STL: {path}")
    return created


# ---------------------------------------------------------------------------
# Sample 2D Geometry Generator (for Quick Testing)
# ---------------------------------------------------------------------------


def create_sample_2d_shapes(context: bpy.types.Context | None = None) -> list[bpy.types.Object]:
    """Create sample 2D lines, arcs, and polygons (both Mesh and Curve) in the scene."""
    ctx = context or bpy.context
    col = ctx.scene.collection
    created: list[bpy.types.Object] = []

    # 1. Mesh: 2D Straight Line
    m_line = bpy.data.meshes.new("Sample_2D_Line")
    bm = bmesh.new()
    v0 = bm.verts.new((0.0, 0.0, 0.0))
    v1 = bm.verts.new((3.0, 0.0, 0.0))
    bm.edges.new((v0, v1))
    bm.to_mesh(m_line)
    bm.free()
    o_line = bpy.data.objects.new("Sample_2D_Line", m_line)
    o_line.location = (-3.0, -3.0, 0.0)
    col.objects.link(o_line)
    created.append(o_line)

    # 2. Mesh: 2D Circular Arc
    m_arc = bpy.data.meshes.new("Sample_2D_Arc_Mesh")
    bm = bmesh.new()
    arc_verts = []
    for i in range(25):
        ang = math.pi * i / 24.0
        arc_verts.append(bm.verts.new((1.5 * math.cos(ang), 1.5 * math.sin(ang), 0.0)))
    for i in range(len(arc_verts) - 1):
        bm.edges.new((arc_verts[i], arc_verts[i + 1]))
    bm.to_mesh(m_arc)
    bm.free()
    o_arc = bpy.data.objects.new("Sample_2D_Arc_Mesh", m_arc)
    o_arc.location = (-1.5, 0.0, 0.0)
    col.objects.link(o_arc)
    created.append(o_arc)

    # 3. Mesh: 2D Hexagon Polygon (face)
    m_poly = bpy.data.meshes.new("Sample_2D_Hexagon")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=1.4, segments=6)
    bm.to_mesh(m_poly)
    bm.free()
    o_poly = bpy.data.objects.new("Sample_2D_Hexagon", m_poly)
    o_poly.location = (2.5, 0.0, 0.0)
    col.objects.link(o_poly)
    created.append(o_poly)

    # 4. Curve: 2D Bezier S-Arc
    c_data = bpy.data.curves.new("Sample_2D_Bezier_Arc", type="CURVE")
    c_data.dimensions = "2D"
    sp = c_data.splines.new("BEZIER")
    sp.bezier_points.add(2)
    pts = [
        ((-1.8, 0.0, 0.0), (-2.3, -0.5, 0.0), (-1.2, 1.0, 0.0)),
        ((0.0, 0.5, 0.0), (-0.6, 0.5, 0.0), (0.6, 0.5, 0.0)),
        ((1.8, 0.0, 0.0), (1.2, -1.0, 0.0), (2.3, 0.5, 0.0)),
    ]
    for idx, (co, hl, hr) in enumerate(pts):
        bp = sp.bezier_points[idx]
        bp.co = co
        bp.handle_left = hl
        bp.handle_right = hr
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
    o_curve = bpy.data.objects.new("Sample_2D_Bezier_Arc", c_data)
    o_curve.location = (0.0, 3.0, 0.0)
    col.objects.link(o_curve)
    created.append(o_curve)

    # 5. Mesh: 2D Square Polygon (wireframe)
    m_sq = bpy.data.meshes.new("Sample_2D_Square")
    bm = bmesh.new()
    sq = [
        bm.verts.new((-1.0, -1.0, 0.0)),
        bm.verts.new((1.0, -1.0, 0.0)),
        bm.verts.new((1.0, 1.0, 0.0)),
        bm.verts.new((-1.0, 1.0, 0.0)),
    ]
    for i in range(4):
        bm.edges.new((sq[i], sq[(i + 1) % 4]))
    bm.to_mesh(m_sq)
    bm.free()
    o_sq = bpy.data.objects.new("Sample_2D_Square", m_sq)
    o_sq.location = (2.5, -3.2, 0.0)
    col.objects.link(o_sq)
    created.append(o_sq)

    for obj in list(ctx.selected_objects):
        obj.select_set(False)
    for obj in created:
        obj.select_set(True)
    ctx.view_layer.objects.active = created[-1]
    return created


# ---------------------------------------------------------------------------
# Blender UI Properties, Operators, and Panel
# ---------------------------------------------------------------------------


class LadderGeneratorSettings(PropertyGroup):
    """Scene-level properties for the 2D to 3D Ladder Converter panel."""

    ladder_width: FloatProperty(
        name="Ladder Width",
        description="Distance between the two rail centerlines",
        default=0.50,
        min=0.02,
        soft_max=5.0,
        unit="LENGTH",
    )
    offset_mode: EnumProperty(
        name="Offset Direction",
        items=[
            ("IN_PLANE", "In-Plane", "Offset rails sideways inside the 2D shape plane"),
            ("NORMAL", "Plane Normal (Wall)", "Offset rails along the 2D plane normal (standing ladder)"),
        ],
        default="IN_PLANE",
    )
    plane_mode: EnumProperty(
        name="2D Plane",
        items=[
            ("AUTO", "Auto Detect", "Automatically detect the 2D plane of each shape"),
            ("XY", "XY (Z Up)", "Use local XY plane"),
            ("XZ", "XZ (Y Up)", "Use local XZ plane"),
            ("YZ", "YZ (X Up)", "Use local YZ plane"),
        ],
        default="AUTO",
    )

    rail_profile: EnumProperty(
        name="Rail Profile",
        items=[
            ("ROUND", "Round Tube", "Circular cross-section rails"),
            ("RECTANGLE", "Rectangular Bar", "Rectangular cross-section rails"),
        ],
        default="ROUND",
    )
    rail_radius: FloatProperty(
        name="Rail Radius / Half-Width",
        default=0.025,
        min=0.001,
        soft_max=0.5,
        unit="LENGTH",
    )
    rail_depth: FloatProperty(
        name="Rail Half-Depth",
        description="Half-thickness along the plane normal (Rectangular profile)",
        default=0.035,
        min=0.001,
        soft_max=0.5,
        unit="LENGTH",
    )
    rail_segments: IntProperty(
        name="Rail Segments",
        default=12,
        min=4,
        max=64,
    )

    rung_spacing: FloatProperty(
        name="Rung Spacing",
        default=0.30,
        min=0.02,
        soft_max=3.0,
        unit="LENGTH",
    )
    rung_profile: EnumProperty(
        name="Rung Profile",
        items=[
            ("ROUND", "Round", "Circular cross-section rungs"),
            ("RECTANGLE", "Rectangular", "Rectangular cross-section rungs"),
        ],
        default="ROUND",
    )
    rung_radius: FloatProperty(
        name="Rung Radius / Half-Width",
        default=0.015,
        min=0.001,
        soft_max=0.5,
        unit="LENGTH",
    )
    rung_depth: FloatProperty(
        name="Rung Half-Depth",
        description="Half-thickness along the plane normal (Rectangular rung)",
        default=0.015,
        min=0.001,
        soft_max=0.5,
        unit="LENGTH",
    )
    rung_segments: IntProperty(
        name="Rung Segments",
        default=10,
        min=4,
        max=64,
    )
    end_margin: FloatProperty(
        name="End Margin",
        description="Distance from open ends before the first and last rungs",
        default=0.15,
        min=0.0,
        soft_max=2.0,
        unit="LENGTH",
    )
    rung_extension: FloatProperty(
        name="Rung Extension",
        description="Extra extension beyond rail centerlines",
        default=0.0,
        min=-0.2,
        soft_max=0.5,
        unit="LENGTH",
    )
    corner_rungs: BoolProperty(
        name="Corner Rungs",
        description="Add diagonal rungs across sharp corners of polylines and polygons",
        default=False,
    )

    curve_resolution: IntProperty(
        name="Arc / Curve Resolution",
        description="Subdivisions per curve segment (0 uses the curve's own Resolution U)",
        default=16,
        min=0,
        max=128,
    )
    miter_limit: FloatProperty(
        name="Miter Limit",
        description="Maximum corner miter multiplier for acute polygon angles",
        default=2.5,
        min=1.0,
        max=10.0,
    )
    separate_outputs: EnumProperty(
        name="Output Grouping",
        items=[
            ("PER_OBJECT", "One Per Object", "Combine all ladders from an object into one mesh"),
            ("PER_SHAPE", "One Per Shape", "Create a separate object for each line, arc, or polygon"),
        ],
        default="PER_OBJECT",
    )
    keep_source: BoolProperty(
        name="Keep Original Objects",
        default=True,
    )
    hide_source: BoolProperty(
        name="Hide Original Objects",
        default=False,
    )

    svg_filepath: StringProperty(
        name="SVG File",
        description="Path to an .svg file containing 2D lines, arcs, or polygons",
        default="",
        subtype="FILE_PATH",
    )
    svg_scale_mode: EnumProperty(
        name="SVG Scaling",
        items=[
            ("FIXED", "Fixed Scale", "Multiply SVG user units by SVG Scale"),
            ("AUTO_FIT", "Auto Fit Size", "Scale SVG uniformly so its largest span equals Target Size"),
        ],
        default="FIXED",
    )
    svg_scale: FloatProperty(
        name="SVG Scale",
        description="Meters per SVG user unit (e.g. 0.01 = 100 SVG px/units per meter)",
        default=0.01,
        min=1e-5,
        soft_max=10.0,
    )
    svg_fit_size: FloatProperty(
        name="Target Size",
        description="Target largest dimension in meters when using Auto Fit Size",
        default=5.0,
        min=0.05,
        soft_max=100.0,
        unit="LENGTH",
    )
    svg_center: BoolProperty(
        name="Center at Origin",
        description="Center the imported SVG layout at the world origin",
        default=True,
    )

    auto_export_stl: BoolProperty(
        name="Auto Export STL",
        description="Automatically export generated 3D ladders to STL after conversion/import",
        default=True,
    )
    stl_output_path: StringProperty(
        name="STL Output Path",
        description="Target .stl file or folder (leave blank to save alongside SVG / .blend or temp folder)",
        default="",
        subtype="FILE_PATH",
    )
    stl_export_mode: EnumProperty(
        name="STL Grouping",
        items=[
            ("COMBINED", "Single STL File", "Combine all generated ladders into one .stl file"),
            ("PER_OBJECT", "One STL Per Ladder", "Write a separate .stl file for each ladder object"),
        ],
        default="COMBINED",
    )
    stl_scale: FloatProperty(
        name="STL Scale",
        description="Scale multiplier on STL export (e.g. 1.0 = meters, 1000.0 = millimeters)",
        default=1.0,
        min=1e-4,
        soft_max=1000.0,
    )
    stl_ascii: BoolProperty(
        name="ASCII STL",
        description="Export text ASCII STL instead of compact binary STL",
        default=False,
    )

    def to_config(self) -> LadderConfig:
        return LadderConfig(
            ladder_width=self.ladder_width,
            offset_mode=self.offset_mode,
            plane_mode=self.plane_mode,
            rail_profile=self.rail_profile,
            rail_radius=self.rail_radius,
            rail_depth=self.rail_depth,
            rail_segments=self.rail_segments,
            rung_spacing=self.rung_spacing,
            rung_profile=self.rung_profile,
            rung_radius=self.rung_radius,
            rung_depth=self.rung_depth,
            rung_segments=self.rung_segments,
            end_margin=self.end_margin,
            rung_extension=self.rung_extension,
            corner_rungs=self.corner_rungs,
            curve_resolution=self.curve_resolution,
            miter_limit=self.miter_limit,
            separate_outputs=self.separate_outputs,
            keep_source=self.keep_source,
            hide_source=self.hide_source,
            svg_scale_mode=self.svg_scale_mode,
            svg_scale=self.svg_scale,
            svg_fit_size=self.svg_fit_size,
            svg_center=self.svg_center,
            auto_export_stl=self.auto_export_stl,
            stl_output_path=self.stl_output_path,
            stl_export_mode=self.stl_export_mode,
            stl_scale=self.stl_scale,
            stl_ascii=self.stl_ascii,
        )


class MESH_OT_convert_2d_to_ladders(Operator):
    """Convert selected 2D lines, arcs, and polygons into 3D ladders with rungs"""

    bl_idname = "mesh.convert_2d_to_ladders"
    bl_label = "Convert 2D to 3D Ladders"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(o.type in {"MESH", "CURVE"} for o in context.selected_objects)

    def execute(self, context: bpy.types.Context):
        props = getattr(context.scene, "ladder_generator", None)
        cfg = props.to_config() if props is not None else LadderConfig()
        created = convert_objects_to_ladders(context.selected_objects, cfg, context)
        if not created:
            self.report({"WARNING"}, "No valid 2D lines, arcs, or polygons found in selection.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Created {len(created)} 3D ladder object(s).")
        return {"FINISHED"}


class MESH_OT_create_2d_ladder_samples(Operator):
    """Create sample 2D lines, arcs, and polygons for testing"""

    bl_idname = "mesh.create_2d_ladder_samples"
    bl_label = "Create Sample 2D Shapes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        created = create_sample_2d_shapes(context)
        self.report({"INFO"}, f"Created {len(created)} sample 2D shape(s).")
        return {"FINISHED"}


class MESH_OT_import_svg_to_ladders(Operator):
    """Import an SVG file and convert its 2D lines, arcs, and polygons into 3D ladders"""

    bl_idname = "mesh.import_svg_to_ladders"
    bl_label = "Import SVG & Build Ladders"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", default="")
    filter_glob: StringProperty(default="*.svg;*.SVG", options={"HIDDEN"})

    def invoke(self, context: bpy.types.Context, event):
        props = getattr(context.scene, "ladder_generator", None)
        path = props.svg_filepath.strip() if props is not None else ""
        if path:
            self.filepath = path
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context):
        props = getattr(context.scene, "ladder_generator", None)
        cfg = props.to_config() if props is not None else LadderConfig()
        target_path = self.filepath.strip() or (props.svg_filepath.strip() if props is not None else "")
        if not target_path:
            self.report({"WARNING"}, "Please choose an .svg file.")
            return {"CANCELLED"}
        abs_path = bpy.path.abspath(target_path)
        if not os.path.isfile(abs_path):
            self.report({"ERROR"}, f"SVG file not found: {abs_path}")
            return {"CANCELLED"}
        if props is not None and not props.svg_filepath.strip():
            props.svg_filepath = target_path

        try:
            created = import_svg_as_ladders(abs_path, cfg, context)
        except ET.ParseError as exc:
            self.report({"ERROR"}, f"Failed to parse SVG: {exc}")
            return {"CANCELLED"}

        if not created:
            self.report({"WARNING"}, "No valid 2D lines, arcs, or polygons found in SVG.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported SVG and created {len(created)} 3D ladder object(s).")
        return {"FINISHED"}


class MESH_OT_export_ladders_stl(Operator):
    """Export selected Mesh ladder objects to STL"""

    bl_idname = "mesh.export_ladders_stl"
    bl_label = "Export Selected to STL"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return any(o.type == "MESH" for o in context.selected_objects)

    def execute(self, context: bpy.types.Context):
        props = getattr(context.scene, "ladder_generator", None)
        cfg = props.to_config() if props is not None else LadderConfig()
        mesh_objs = [o for o in context.selected_objects if o.type == "MESH"]
        exported = export_ladders_to_stl(mesh_objs, cfg, context)
        if not exported:
            self.report({"WARNING"}, "No mesh objects selected for STL export.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Exported {len(exported)} STL file(s): {exported[0]}")
        return {"FINISHED"}


class VIEW3D_PT_ladder_generator(Panel):
    """3D Viewport Sidebar panel for converting 2D shapes to 3D ladders."""

    bl_label = "2D to 3D Ladders"
    bl_idname = "VIEW3D_PT_ladder_generator"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Ladder"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.ladder_generator

        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("mesh.convert_2d_to_ladders", icon="MESH_GRID")
        layout.operator("mesh.create_2d_ladder_samples", icon="OUTLINER_OB_CURVE")

        box = layout.box()
        box.label(text="SVG Input", icon="IMPORT")
        box.prop(props, "svg_filepath", text="")
        box.prop(props, "svg_scale_mode")
        if props.svg_scale_mode == "AUTO_FIT":
            box.prop(props, "svg_fit_size")
        else:
            box.prop(props, "svg_scale")
        box.prop(props, "svg_center")
        box.operator("mesh.import_svg_to_ladders", icon="FILE_IMAGE")

        box = layout.box()
        box.label(text="Layout", icon="ORIENTATION_LOCAL")
        box.prop(props, "ladder_width")
        box.prop(props, "offset_mode")
        box.prop(props, "plane_mode")

        box = layout.box()
        box.label(text="Rails (Stringers)", icon="CURVE_PATH")
        box.prop(props, "rail_profile")
        box.prop(props, "rail_radius")
        if props.rail_profile == "RECTANGLE":
            box.prop(props, "rail_depth")
        else:
            box.prop(props, "rail_segments")

        box = layout.box()
        box.label(text="Rungs", icon="MOD_ARRAY")
        box.prop(props, "rung_spacing")
        box.prop(props, "rung_profile")
        box.prop(props, "rung_radius")
        if props.rung_profile == "RECTANGLE":
            box.prop(props, "rung_depth")
        else:
            box.prop(props, "rung_segments")
        box.prop(props, "end_margin")
        box.prop(props, "rung_extension")
        box.prop(props, "corner_rungs")

        box = layout.box()
        box.label(text="Curves & Output", icon="PREFERENCES")
        box.prop(props, "curve_resolution")
        box.prop(props, "miter_limit")
        box.prop(props, "separate_outputs")
        box.prop(props, "keep_source")
        if props.keep_source:
            box.prop(props, "hide_source")

        box = layout.box()
        box.label(text="STL Export", icon="EXPORT")
        box.prop(props, "auto_export_stl")
        box.prop(props, "stl_output_path", text="")
        box.prop(props, "stl_export_mode")
        box.prop(props, "stl_scale")
        box.prop(props, "stl_ascii")
        box.operator("mesh.export_ladders_stl", icon="EXPORT")


_CLASSES = (
    LadderGeneratorSettings,
    MESH_OT_convert_2d_to_ladders,
    MESH_OT_create_2d_ladder_samples,
    MESH_OT_import_svg_to_ladders,
    MESH_OT_export_ladders_stl,
    VIEW3D_PT_ladder_generator,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.ladder_generator = bpy.props.PointerProperty(type=LadderGeneratorSettings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "ladder_generator"):
        del bpy.types.Scene.ladder_generator
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


# ---------------------------------------------------------------------------
# CLI & Direct Script Execution Entrypoint
# ---------------------------------------------------------------------------


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        cli_args = argv[argv.index("--") + 1 :]
    else:
        cli_args = []

    parser = argparse.ArgumentParser(description="Convert SVGs and 2D lines, arcs, and polygons to 3D ladders.")
    parser.add_argument("--svg", action="append", default=[], help="Path to an input .svg file (repeatable).")
    parser.add_argument("--svg-scale", type=float, default=0.01, help="Meters per SVG unit (default: 0.01).")
    parser.add_argument("--svg-fit-size", type=float, default=0.0, help="If > 0, auto-fit SVG max span to this size in meters.")
    parser.add_argument("--no-svg-center", action="store_true", help="Do not center imported SVG at world origin.")
    parser.add_argument("--convert", action="store_true", help="Convert all Mesh/Curve objects in the scene.")
    parser.add_argument("--demo", action="store_true", help="Generate sample 2D shapes and convert them.")
    parser.add_argument("--width", type=float, default=0.50, help="Ladder width between rail centers.")
    parser.add_argument("--spacing", type=float, default=0.30, help="Rung spacing along paths.")
    parser.add_argument("--rail-radius", type=float, default=0.025, help="Rail radius.")
    parser.add_argument("--rung-radius", type=float, default=0.015, help="Rung radius.")
    parser.add_argument("--offset-mode", choices=["IN_PLANE", "NORMAL"], default="IN_PLANE")
    parser.add_argument("--separate", choices=["PER_OBJECT", "PER_SHAPE"], default="PER_OBJECT")
    parser.add_argument("--stl", type=str, default="", help="Output .stl file or folder (auto-exported by default).")
    parser.add_argument("--no-stl", action="store_true", help="Disable automatic STL export.")
    parser.add_argument("--stl-per-object", action="store_true", help="Export one .stl file per ladder object.")
    parser.add_argument("--stl-scale", type=float, default=1.0, help="STL export scale (e.g. 1000 for mm).")
    parser.add_argument("--stl-ascii", action="store_true", help="Write ASCII STL instead of binary.")
    parser.add_argument("--config-json", type=str, default="", help="Optional JSON file overriding LadderConfig fields.")
    parser.add_argument("--stats-json", type=str, default="", help="Optional JSON path to write generated object stats.")
    parser.add_argument("--output", type=str, default="", help="Optional .blend file path to save result.")
    return parser.parse_args(cli_args)


def main() -> None:
    # Re-register cleanly when run repeatedly in Blender's Text Editor
    if hasattr(bpy.types.Scene, "ladder_generator"):
        try:
            unregister()
        except Exception:
            pass
    register()

    args = _parse_cli_args(sys.argv)
    stl_out = args.stl
    if not stl_out and args.output and not args.svg:
        stl_out = os.path.splitext(args.output)[0] + ".stl"

    cfg = LadderConfig(
        ladder_width=args.width,
        rung_spacing=args.spacing,
        rail_radius=args.rail_radius,
        rung_radius=args.rung_radius,
        offset_mode=args.offset_mode,
        separate_outputs=args.separate,
        svg_scale_mode="AUTO_FIT" if args.svg_fit_size > 0.0 else "FIXED",
        svg_scale=args.svg_scale,
        svg_fit_size=args.svg_fit_size if args.svg_fit_size > 0.0 else 5.0,
        svg_center=not args.no_svg_center,
        auto_export_stl=not args.no_stl,
        stl_output_path=stl_out,
        stl_export_mode="PER_OBJECT" if args.stl_per_object else "COMBINED",
        stl_scale=args.stl_scale,
        stl_ascii=args.stl_ascii,
    )

    if args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        valid_fields = {field.name for field in dataclasses.fields(LadderConfig)}
        filtered = {k: v for k, v in overrides.items() if k in valid_fields}
        cfg = dataclasses.replace(cfg, **filtered)

    generated: list[bpy.types.Object] = []
    if args.svg:
        for svg_path in args.svg:
            created = import_svg_as_ladders(svg_path, cfg, bpy.context)
            generated.extend(created)
            print(f"[LadderGenerator] Imported '{svg_path}' -> {len(created)} 3D ladder object(s).")
    elif args.demo:
        samples = create_sample_2d_shapes(bpy.context)
        generated = convert_objects_to_ladders(samples, cfg, bpy.context)
        print(f"[LadderGenerator] Demo created {len(generated)} 3D ladder object(s).")
    elif args.convert:
        targets = [o for o in bpy.context.scene.objects if o.type in {"MESH", "CURVE"}]
        generated = convert_objects_to_ladders(targets, cfg, bpy.context)
        print(f"[LadderGenerator] Converted {len(generated)} 3D ladder object(s).")
    elif not bpy.app.background:
        # Interactive "Run Script" in Blender: if compatible objects are selected, convert immediately
        sel = [o for o in bpy.context.selected_objects if o.type in {"MESH", "CURVE"}]
        if sel:
            generated = convert_objects_to_ladders(sel, cfg, bpy.context)
            print(f"[LadderGenerator] Converted {len(generated)} selected object(s) into 3D ladders.")
        else:
            print("[LadderGenerator] Registered UI Panel: 3D View > Sidebar (N) > Ladder.")

    if args.stats_json:
        verts = sum(len(o.data.vertices) for o in generated if o.type == "MESH")
        polys = sum(len(o.data.polygons) for o in generated if o.type == "MESH")
        tris = sum(len(p.vertices) - 2 for o in generated if o.type == "MESH" for p in o.data.polygons)
        stats = {
            "objects": [o.name for o in generated],
            "object_count": len(generated),
            "vertices": verts,
            "polygons": polys,
            "triangles": tris,
        }
        with open(args.stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f)

    if args.output:
        bpy.ops.wm.save_as_mainfile(filepath=args.output)
        print(f"[LadderGenerator] Saved blend file to {args.output}")


if __name__ == "__main__":
    main()
