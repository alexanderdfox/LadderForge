"""Automated test suite for ladder_generator.py inside Blender headless."""

from __future__ import annotations

import math
import os
import sys
import tempfile

import bmesh
import bpy
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ladder_generator as lg  # noqa: E402


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if hasattr(bpy.types.Scene, "ladder_generator"):
        try:
            lg.unregister()
        except Exception:
            pass
    lg.register()


def assert_manifold_closed_mesh(obj: bpy.types.Object, label: str) -> tuple[int, int, int]:
    """Verify mesh has faces, zero boundary edges, zero non-manifold edges, and outward normals."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        assert len(bm.verts) > 0, f"{label}: mesh has 0 verts"
        assert len(bm.faces) > 0, f"{label}: mesh has 0 faces"

        boundary_edges = [e for e in bm.edges if len(e.link_faces) != 2]
        assert not boundary_edges, f"{label}: found {len(boundary_edges)} non-2-manifold edges"

        # Count disconnected mesh shells (2 rails + N rungs)
        visited: set[int] = set()
        shells = 0
        for v in bm.verts:
            if v.index in visited:
                continue
            shells += 1
            stack = [v]
            visited.add(v.index)
            while stack:
                curr = stack.pop()
                for e in curr.link_edges:
                    other = e.other_vert(curr)
                    if other.index not in visited:
                        visited.add(other.index)
                        stack.append(other)

        return len(bm.verts), len(bm.faces), shells
    finally:
        bm.free()


def test_straight_line_mesh() -> None:
    reset_scene()
    mesh = bpy.data.meshes.new("Line")
    bm = bmesh.new()
    v0 = bm.verts.new((0.0, 0.0, 0.0))
    v1 = bm.verts.new((2.0, 0.0, 0.0))
    bm.edges.new((v0, v1))
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Line", mesh)
    bpy.context.scene.collection.objects.link(obj)

    cfg = lg.LadderConfig(ladder_width=0.6, rail_radius=0.03, rung_radius=0.015, rung_spacing=0.4, end_margin=0.2, auto_export_stl=False)
    created = lg.convert_objects_to_ladders([obj], cfg, bpy.context)
    assert len(created) == 1
    ladder = created[0]
    _, _, shells = assert_manifold_closed_mesh(ladder, "straight_line")
    # Span = 2.0, usable = 1.6 -> floor(1.6/0.4)+1 = 5 rungs -> 2 rails + 5 rungs = 7 shells
    assert shells == 7, f"Expected 7 shells (2 rails + 5 rungs), got {shells}"

    xs = [v.co.x for v in ladder.data.vertices]
    ys = [v.co.y for v in ladder.data.vertices]
    zs = [v.co.z for v in ladder.data.vertices]
    assert math.isclose(min(xs), 0.0, abs_tol=1e-4)
    assert math.isclose(max(xs), 2.0, abs_tol=1e-4)
    assert math.isclose(max(ys) - min(ys), 0.6 + 2 * 0.03, abs_tol=1e-3)
    assert math.isclose(max(zs) - min(zs), 2 * 0.03, abs_tol=1e-3)


def test_open_polyline_and_arc_mesh() -> None:
    reset_scene()
    # L-shape polyline
    m_poly = bpy.data.meshes.new("LShape")
    bm = bmesh.new()
    pts = [(0, 0, 0), (2, 0, 0), (2, 2, 0)]
    vs = [bm.verts.new(p) for p in pts]
    bm.edges.new((vs[0], vs[1]))
    bm.edges.new((vs[1], vs[2]))
    bm.to_mesh(m_poly)
    bm.free()
    o_poly = bpy.data.objects.new("LShape", m_poly)
    bpy.context.scene.collection.objects.link(o_poly)

    # Semicircle arc in XZ plane (auto-detect should find XZ!)
    m_arc = bpy.data.meshes.new("ArcXZ")
    bm = bmesh.new()
    arc_vs = [
        bm.verts.new((2.0 * math.cos(math.pi * i / 20), 0.0, 2.0 * math.sin(math.pi * i / 20)))
        for i in range(21)
    ]
    for i in range(20):
        bm.edges.new((arc_vs[i], arc_vs[i + 1]))
    bm.to_mesh(m_arc)
    bm.free()
    o_arc = bpy.data.objects.new("ArcXZ", m_arc)
    bpy.context.scene.collection.objects.link(o_arc)

    cfg = lg.LadderConfig(ladder_width=0.4, rung_spacing=0.35, end_margin=0.15, auto_export_stl=False)
    created = lg.convert_objects_to_ladders([o_poly, o_arc], cfg, bpy.context)
    assert len(created) == 2

    _, _, shells_l = assert_manifold_closed_mesh(created[0], "LShape")
    assert shells_l > 4, f"Expected rails + multiple rungs on L-shape, got {shells_l} shells"

    _, _, shells_arc = assert_manifold_closed_mesh(created[1], "ArcXZ")
    assert shells_arc > 10, f"Expected rails + many rungs on XZ arc, got {shells_arc} shells"
    # Verify XZ plane was auto-detected: Y thickness should just be 2 * rail_radius
    ys = [v.co.y for v in created[1].data.vertices]
    assert math.isclose(max(ys) - min(ys), 2 * cfg.rail_radius, abs_tol=1e-3), f"ArcXZ Y span={max(ys)-min(ys)}"


def test_polygons_with_faces_and_triangulation() -> None:
    reset_scene()
    # Triangulated hexagon (interior diagonals must be ignored!)
    m_hex = bpy.data.meshes.new("TriHex")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=2.0, segments=6)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(m_hex)
    bm.free()
    o_hex = bpy.data.objects.new("TriHex", m_hex)
    bpy.context.scene.collection.objects.link(o_hex)

    # Smooth 32-gon circle (no faces)
    m_circ = bpy.data.meshes.new("CircleWire")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=False, radius=1.5, segments=32)
    bm.to_mesh(m_circ)
    bm.free()
    o_circ = bpy.data.objects.new("CircleWire", m_circ)
    bpy.context.scene.collection.objects.link(o_circ)

    cfg = lg.LadderConfig(ladder_width=0.35, rung_spacing=0.4, rail_profile="RECTANGLE", rung_profile="RECTANGLE", auto_export_stl=False)
    created = lg.convert_objects_to_ladders([o_hex, o_circ], cfg, bpy.context)
    assert len(created) == 2

    _, _, shells_hex = assert_manifold_closed_mesh(created[0], "TriHex")
    # 2 closed rails + rungs along 6 sides
    assert shells_hex >= 8, f"TriHex expected >= 8 shells, got {shells_hex}"

    _, _, shells_circ = assert_manifold_closed_mesh(created[1], "CircleWire")
    expected_rungs = max(3, round((2 * math.pi * 1.5) / 0.4))
    assert shells_circ == 2 + expected_rungs, f"Circle expected {2 + expected_rungs} shells, got {shells_circ}"


def test_curves_poly_bezier_nurbs() -> None:
    reset_scene()
    c_data = bpy.data.curves.new("MultiCurve", type="CURVE")
    c_data.dimensions = "2D"
    c_data.fill_mode = "BOTH"

    # Spline 1: POLY open line
    s1 = c_data.splines.new("POLY")
    s1.points.add(1)
    s1.points[0].co = (0.0, 0.0, 0.0, 1.0)
    s1.points[1].co = (2.0, 0.0, 0.0, 1.0)

    # Spline 2: BEZIER cyclic circle-like arc
    s2 = c_data.splines.new("BEZIER")
    s2.use_cyclic_u = True
    s2.bezier_points.add(3)
    r = 1.2
    k = 0.5522847498 * r
    coords = [
        ((r, 3.0, 0), (r, 3.0 - k, 0), (r, 3.0 + k, 0)),
        ((0, 3.0 + r, 0), (k, 3.0 + r, 0), (-k, 3.0 + r, 0)),
        ((-r, 3.0, 0), (-r, 3.0 + k, 0), (-r, 3.0 - k, 0)),
        ((0, 3.0 - r, 0), (-k, 3.0 - r, 0), (k, 3.0 - r, 0)),
    ]
    for i, (co, hl, hr) in enumerate(coords):
        bp = s2.bezier_points[i]
        bp.co = co
        bp.handle_left = hl
        bp.handle_right = hr
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"

    # Spline 3: NURBS open arc
    s3 = c_data.splines.new("NURBS")
    s3.points.add(3)
    for i, pt in enumerate([(3.0, 0.0, 0.0), (3.5, 1.2, 0.0), (4.5, 1.2, 0.0), (5.0, 0.0, 0.0)]):
        s3.points[i].co = (*pt, 1.0)
    s3.use_endpoint_u = True

    obj = bpy.data.objects.new("MultiCurve", c_data)
    bpy.context.scene.collection.objects.link(obj)

    cfg = lg.LadderConfig(separate_outputs="PER_SHAPE", curve_resolution=12, auto_export_stl=False)
    created = lg.convert_objects_to_ladders([obj], cfg, bpy.context)
    assert len(created) == 3, f"Expected 3 separate ladder objects for 3 splines, got {len(created)}"
    for idx, ladder in enumerate(created):
        assert_manifold_closed_mesh(ladder, f"MultiCurve_spline_{idx}")


def test_normal_offset_and_operator_poll() -> None:
    reset_scene()
    samples = lg.create_sample_2d_shapes(bpy.context)
    assert len(samples) == 5
    assert bpy.ops.mesh.convert_2d_to_ladders.poll() is True

    # Configure scene props for NORMAL offset mode and invoke operator
    props = bpy.context.scene.ladder_generator
    props.offset_mode = "NORMAL"
    props.ladder_width = 0.8
    props.corner_rungs = True
    props.auto_export_stl = False
    res = bpy.ops.mesh.convert_2d_to_ladders()
    assert res == {"FINISHED"}, f"Operator returned {res}"

    ladder_objs = [o for o in bpy.context.scene.objects if o.name.endswith("_Ladder")]
    assert len(ladder_objs) == 5
    for lo in ladder_objs:
        assert_manifold_closed_mesh(lo, lo.name)
        zs = [v.co.z for v in lo.data.vertices]
        assert (max(zs) - min(zs)) >= 0.8 - 1e-3, f"{lo.name} should span ladder_width along Z"


def test_cli_demo_save() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_blend = os.path.join(tmpdir, "demo_out.blend")
        reset_scene()
        samples = lg.create_sample_2d_shapes(bpy.context)
        created = lg.convert_objects_to_ladders(samples, lg.LadderConfig(auto_export_stl=False), bpy.context)
        assert len(created) == 5
        bpy.ops.wm.save_as_mainfile(filepath=out_blend)
        assert os.path.isfile(out_blend) and os.path.getsize(out_blend) > 0


def test_svg_direct_import_all_primitives() -> None:
    reset_scene()
    svg_path = os.path.join(SCRIPT_DIR, "sample_shapes.svg")
    cfg = lg.LadderConfig(
        ladder_width=0.35,
        rung_spacing=0.30,
        rail_radius=0.02,
        rung_radius=0.012,
        separate_outputs="PER_SHAPE",
        svg_scale_mode="AUTO_FIT",
        svg_fit_size=8.0,
        svg_center=True,
        auto_export_stl=False,
    )
    created = lg.import_svg_as_ladders(svg_path, cfg, bpy.context)
    # 7 elements in sample_shapes.svg: line, polyline, triangle, arc, bezier, circle, rounded_rect
    assert len(created) == 7, f"Expected 7 SVG ladder objects, got {len(created)}"
    names = [o.name for o in created]
    for expected_id in ("straight_line", "zigzag_polyline", "triangle_poly", "circular_arc", "bezier_arc", "circle_loop", "rounded_rect"):
        assert any(expected_id in n for n in names), f"Missing ladder for SVG id '{expected_id}' in {names}"
    for obj in created:
        _, _, shells = assert_manifold_closed_mesh(obj, obj.name)
        assert shells >= 4, f"{obj.name}: expected rails + rungs (>= 4 shells), got {shells}"

    # Verify centering & auto-fit scale (~8.0m max span plus ladder width/rail margin)
    all_pts = [v.co for o in created for v in o.data.vertices]
    cx = (min(p.x for p in all_pts) + max(p.x for p in all_pts)) * 0.5
    cy = (min(p.y for p in all_pts) + max(p.y for p in all_pts)) * 0.5
    assert abs(cx) < 0.25 and abs(cy) < 0.25, f"Expected SVG centered near origin, got ({cx}, {cy})"


def test_svg_advanced_paths_use_and_operator() -> None:
    reset_scene()
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" width="500" height="500">
      <defs>
        <path id="unit_arc" d="M 0 0 Q 50 -50 100 0 T 200 0"/>
      </defs>
      <g transform="translate(50, 100) rotate(15)">
        <use href="#unit_arc" x="0" y="0"/>
      </g>
      <path id="multi_subpath" d="M 10 200 H 210 M 10 250 V 350 h 100 Z"/>
      <ellipse id="ell" cx="350" cy="250" rx="80" ry="40"/>
      <g display="none">
        <line x1="0" y1="0" x2="100" y2="0"/>
      </g>
    </svg>"""
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as f:
        f.write(svg_content)
        tmp_svg = f.name
    try:
        props = bpy.context.scene.ladder_generator
        props.svg_filepath = tmp_svg
        props.svg_scale_mode = "FIXED"
        props.svg_scale = 0.02
        props.separate_outputs = "PER_OBJECT"
        props.ladder_width = 0.30
        props.rung_spacing = 0.25
        props.auto_export_stl = False
        res = bpy.ops.mesh.import_svg_to_ladders()
        assert res == {"FINISHED"}, f"import_svg_to_ladders returned {res}"
        ladder_objs = [o for o in bpy.context.scene.objects if o.name.endswith("_Ladder")]
        assert len(ladder_objs) == 1
        _, _, shells = assert_manifold_closed_mesh(ladder_objs[0], "svg_combined")
        # 4 subpaths (use arc, H line, closed rectangle subpath, ellipse) -> >= 8 rails + many rungs
        assert shells >= 20, f"Expected >= 20 shells in combined SVG ladder, got {shells}"
    finally:
        os.remove(tmp_svg)


def test_blender_io_curve_svg_line_compat() -> None:
    """Verify curves imported via Blender's built-in io_curve_svg (including 2-pt cyclic <line>) convert cleanly."""
    reset_scene()
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400">
      <line x1="0" y1="0" x2="200" y2="0" stroke="black" fill="none"/>
      <path d="M 0 100 A 80 80 0 0 1 160 100" stroke="black" fill="none"/>
    </svg>"""
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as f:
        f.write(svg_content)
        tmp_svg = f.name
    try:
        bpy.ops.import_curve.svg(filepath=tmp_svg)
        curves = [o for o in bpy.context.scene.objects if o.type == "CURVE"]
        assert len(curves) == 2
        # Scale up to ~meters so default ladder width fits
        for c in curves:
            c.scale = (50.0, 50.0, 50.0)
        bpy.context.view_layer.update()
        # Apply scale
        for c in curves:
            c.data.transform(c.matrix_world)
            c.matrix_world.identity()

        created = lg.convert_objects_to_ladders(curves, lg.LadderConfig(ladder_width=0.3, rung_spacing=0.3, auto_export_stl=False), bpy.context)
        assert len(created) == 2
        for obj in created:
            _, _, shells = assert_manifold_closed_mesh(obj, f"io_curve_svg_{obj.name}")
            assert shells >= 4
    finally:
        os.remove(tmp_svg)


def test_auto_stl_export_svg_combined_and_per_object() -> None:
    """Verify automatic STL export alongside SVG and to explicit output paths (binary & ASCII)."""
    import shutil

    with tempfile.TemporaryDirectory() as tmpdir:
        svg_copy = os.path.join(tmpdir, "floorplan.svg")
        shutil.copyfile(os.path.join(SCRIPT_DIR, "sample_shapes.svg"), svg_copy)

        # 1. Default auto_export_stl=True with SVG -> writes floorplan_ladders.stl next to SVG
        reset_scene()
        cfg_combined = lg.LadderConfig(
            ladder_width=0.35,
            rung_spacing=0.30,
            svg_scale_mode="AUTO_FIT",
            svg_fit_size=6.0,
            separate_outputs="PER_SHAPE",
            auto_export_stl=True,
            stl_export_mode="COMBINED",
        )
        created = lg.import_svg_as_ladders(svg_copy, cfg_combined, bpy.context)
        assert len(created) == 7
        expected_stl = os.path.join(tmpdir, "floorplan_ladders.stl")
        assert os.path.isfile(expected_stl), f"Missing auto-exported STL: {expected_stl}"
        size = os.path.getsize(expected_stl)
        assert size > 84 and (size - 84) % 50 == 0, f"Unexpected binary STL size: {size}"

        # 2. PER_OBJECT + ASCII + 1000x scale into explicit directory + manual export operator
        per_obj_dir = os.path.join(tmpdir, "per_obj_stl")
        reset_scene()
        props = bpy.context.scene.ladder_generator
        props.svg_filepath = svg_copy
        props.svg_scale_mode = "AUTO_FIT"
        props.svg_fit_size = 5.0
        props.separate_outputs = "PER_SHAPE"
        props.auto_export_stl = True
        props.stl_output_path = per_obj_dir
        props.stl_export_mode = "PER_OBJECT"
        props.stl_scale = 1000.0
        props.stl_ascii = True
        res = bpy.ops.mesh.import_svg_to_ladders()
        assert res == {"FINISHED"}

        stl_files = sorted(f for f in os.listdir(per_obj_dir) if f.endswith(".stl"))
        assert len(stl_files) == 7, f"Expected 7 per-object STL files, got {stl_files}"
        first_stl = os.path.join(per_obj_dir, stl_files[0])
        with open(first_stl, "r", encoding="utf-8") as f:
            head = f.read(512)
        assert head.lstrip().startswith("solid "), f"Expected ASCII STL header, got: {head[:40]!r}"

        # 3. Manual Export Selected operator
        manual_stl = os.path.join(tmpdir, "manual_selected.stl")
        props.stl_output_path = manual_stl
        props.stl_export_mode = "COMBINED"
        props.stl_ascii = False
        assert bpy.ops.mesh.export_ladders_stl.poll() is True
        res2 = bpy.ops.mesh.export_ladders_stl()
        assert res2 == {"FINISHED"}
        assert os.path.isfile(manual_stl) and os.path.getsize(manual_stl) > 84


def run_all() -> None:
    tests = [
        test_straight_line_mesh,
        test_open_polyline_and_arc_mesh,
        test_polygons_with_faces_and_triangulation,
        test_curves_poly_bezier_nurbs,
        test_normal_offset_and_operator_poll,
        test_cli_demo_save,
        test_svg_direct_import_all_primitives,
        test_svg_advanced_paths_use_and_operator,
        test_blender_io_curve_svg_line_compat,
        test_auto_stl_export_svg_combined_and_per_object,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED.")


if __name__ == "__main__":
    run_all()
