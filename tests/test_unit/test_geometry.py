# Project EmbodiedGen
#
# Copyright (c) 2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.


import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import trimesh
from embodied_gen.utils.enum import LayoutInfo
from embodied_gen.utils.geometry import (
    EnclosedFaceLabelFillConfig,
    SmoothFaceLabelMergeConfig,
    all_corners_inside,
    bfs_placement,
    check_reachable,
    compose_mesh_scene,
    compute_axis_rotation_quat,
    compute_convex_hull_path,
    compute_pinhole_intrinsics,
    compute_xy_bbox,
    fill_small_enclosed_face_labels,
    find_parent_node,
    has_iou_conflict,
    matrix_to_pose,
    merge_smooth_face_labels,
    nearest_faces,
    normalize_mesh,
    pose_to_matrix,
    quaternion_multiply,
    sample_surface_points,
    with_seed,
)


def _plane_mesh(n_cols: int = 4, n_rows: int = 2) -> trimesh.Trimesh:
    """Builds a flat triangulated grid in the XY plane."""
    vertices = []
    for row in range(n_rows + 1):
        for col in range(n_cols + 1):
            vertices.append([float(col), float(row), 0.0])

    faces = []
    stride = n_cols + 1
    for row in range(n_rows):
        for col in range(n_cols):
            bottom_left = row * stride + col
            bottom_right = bottom_left + 1
            top_left = bottom_left + stride
            top_right = top_left + 1
            faces.append([bottom_left, bottom_right, top_right])
            faces.append([bottom_left, top_right, top_left])

    return trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )


def test_normalize_mesh_scales_largest_extent_to_unit():
    mesh = trimesh.creation.box(extents=(4.0, 2.0, 1.0))

    normalized = normalize_mesh(mesh)

    assert np.allclose(np.ptp(normalized.vertices, axis=0), [1.0, 0.5, 0.25])
    assert np.allclose(np.ptp(mesh.vertices, axis=0), [4.0, 2.0, 1.0])


def test_normalize_mesh_rejects_zero_extent_mesh():
    degenerate = trimesh.Trimesh(
        vertices=np.zeros((3, 3), dtype=np.float64),
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
        process=False,
    )

    with pytest.raises(ValueError, match="zero extent"):
        normalize_mesh(degenerate)


def test_sample_surface_points_returns_requested_count_on_surface():
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    points = sample_surface_points(mesh, 128)

    assert points.shape == (128, 3)
    assert points.dtype == np.float32
    assert np.all(np.abs(points) <= 0.5 + 1e-5)


def test_nearest_faces_matches_closest_triangle():
    mesh = _plane_mesh()
    query_points = mesh.triangles_center + np.array([0.0, 0.0, 0.3])

    face_ids = nearest_faces(mesh, query_points)

    assert np.array_equal(face_ids, np.arange(len(mesh.faces)))


def test_nearest_faces_returns_sentinel_for_empty_mesh():
    empty = trimesh.Trimesh(
        vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64)
    )

    face_ids = nearest_faces(empty, np.zeros((5, 3)))

    assert np.array_equal(face_ids, np.full(5, -1, dtype=np.int64))


def test_fill_small_enclosed_face_labels_absorbs_isolated_island():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    face_labels = np.zeros(len(mesh.faces), dtype=np.int64)
    face_labels[0] = 1

    filled, stats = fill_small_enclosed_face_labels(
        mesh,
        face_labels,
        EnclosedFaceLabelFillConfig(
            max_component_area_ratio=0.5,
            max_component_faces=4,
        ),
    )

    assert filled[0] == 0
    assert stats["components_filled"] == 1
    assert stats["faces_changed"] == 1


def test_fill_small_enclosed_face_labels_keeps_large_components():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    face_labels = np.zeros(len(mesh.faces), dtype=np.int64)
    face_labels[0] = 1

    filled, stats = fill_small_enclosed_face_labels(
        mesh,
        face_labels,
        EnclosedFaceLabelFillConfig(max_component_area_ratio=0.0),
    )

    assert np.array_equal(filled, face_labels)
    assert stats["faces_changed"] == 0
    assert stats["components_filled"] == 0


def test_fill_small_enclosed_face_labels_validates_label_length():
    mesh = trimesh.creation.box()

    with pytest.raises(ValueError, match="face_labels length"):
        fill_small_enclosed_face_labels(mesh, np.zeros(3, dtype=np.int64))


def test_merge_smooth_face_labels_unifies_coplanar_faces():
    mesh = _plane_mesh()
    face_labels = np.zeros(len(mesh.faces), dtype=np.int64)
    face_labels[:2] = 5

    merged, stats = merge_smooth_face_labels(mesh, face_labels)

    assert len(np.unique(merged)) == 1
    assert merged[0] == 0
    assert stats["components_changed"] == 1
    assert stats["faces_changed"] == 2


def test_merge_smooth_face_labels_preserves_negative_labels():
    mesh = _plane_mesh()
    face_labels = np.zeros(len(mesh.faces), dtype=np.int64)
    face_labels[0] = 3
    face_labels[1] = -1

    merged, _ = merge_smooth_face_labels(
        mesh,
        face_labels,
        SmoothFaceLabelMergeConfig(preserve_negative=True),
    )

    assert merged[1] == -1
    assert merged[0] == 0


def test_merge_smooth_face_labels_validates_label_length():
    mesh = trimesh.creation.box()

    with pytest.raises(ValueError, match="face_labels length"):
        merge_smooth_face_labels(mesh, np.zeros(1, dtype=np.int64))


def test_pose_matrix_roundtrip():
    pose = [0.1, -0.2, 0.3, *compute_axis_rotation_quat("z", math.pi / 3)]

    roundtrip = matrix_to_pose(pose_to_matrix(pose))

    assert np.allclose(roundtrip, pose, atol=1e-8)


def test_matrix_to_pose_reads_translation_and_identity_rotation():
    matrix = np.eye(4)
    matrix[:3, 3] = [1.0, 2.0, 3.0]

    pose = matrix_to_pose(matrix)

    assert np.allclose(pose[:3], [1.0, 2.0, 3.0])
    assert np.allclose(pose[3:], [0.0, 0.0, 0.0, 1.0])


def test_compute_xy_bbox_uses_selected_columns():
    vertices = np.array([[0.0, 1.0, 5.0], [2.0, -1.0, 7.0]])

    assert compute_xy_bbox(vertices) == (0.0, 2.0, -1.0, 1.0)
    assert compute_xy_bbox(vertices, col_x=0, col_y=2) == (0.0, 2.0, 5.0, 7.0)


@pytest.mark.parametrize(
    "new_box, expected",
    [
        ([0.5, 1.5, 0.5, 1.5], True),  # overlaps the placed box
        ([2.0, 3.0, 2.0, 3.0], False),  # disjoint
        ([1.0, 2.0, 0.0, 1.0], False),  # touching edge, zero area
    ],
)
def test_has_iou_conflict(new_box, expected):
    placed_boxes = [[0.0, 1.0, 0.0, 1.0]]

    assert has_iou_conflict(new_box, placed_boxes) is expected


def test_with_seed_is_reproducible_and_restores_global_state():
    @with_seed("seed")
    def draw(seed: int = None) -> tuple[float, float]:
        return random.random(), float(np.random.rand())

    random.seed(1234)
    np.random.seed(1234)
    expected_next = (random.random(), float(np.random.rand()))

    random.seed(1234)
    np.random.seed(1234)
    first = draw(seed=7)
    restored_next = (random.random(), float(np.random.rand()))
    second = draw(seed=7)

    assert first == second
    assert restored_next == expected_next


def test_with_seed_without_seed_argument_is_transparent():
    @with_seed("seed")
    def draw(seed: int = None) -> float:
        return random.random()

    random.seed(99)
    expected = random.random()
    random.seed(99)

    assert draw() == expected


def test_compute_convex_hull_path_shrinks_by_margin():
    box = trimesh.creation.box(extents=(1.0, 1.0, 0.2))

    hull_path = compute_convex_hull_path(np.asarray(box.vertices))

    assert hull_path.contains_point([0.0, 0.0])
    assert hull_path.contains_point([0.47, 0.47])
    assert not hull_path.contains_point([0.495, 0.495])


def test_compute_convex_hull_path_requires_three_points():
    vertices = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="convex hull"):
        compute_convex_hull_path(vertices)


def test_find_parent_node():
    tree = {"room": [["table", "IN"]], "table": [["apple", "ON"]]}

    assert find_parent_node("apple", tree) == "table"
    assert find_parent_node("table", tree) == "room"
    assert find_parent_node("room", tree) is None


def test_all_corners_inside_respects_threshold():
    box = trimesh.creation.box(extents=(1.0, 1.0, 0.2))
    hull_path = compute_convex_hull_path(np.asarray(box.vertices))

    assert all_corners_inside(hull_path, [-0.2, 0.2, -0.2, 0.2])
    assert not all_corners_inside(hull_path, [0.4, 0.9, 0.4, 0.9])
    assert all_corners_inside(hull_path, [0.4, 0.9, 0.4, 0.9], threshold=1)


@pytest.mark.parametrize("axis", ["x", "y", "z", "Z"])
def test_compute_axis_rotation_quat_matches_axis(axis):
    quat = compute_axis_rotation_quat(axis, math.pi / 2)

    expected_index = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    assert quat[expected_index] == pytest.approx(math.sin(math.pi / 4))
    assert quat[3] == pytest.approx(math.cos(math.pi / 4))


def test_compute_axis_rotation_quat_rejects_unknown_axis():
    with pytest.raises(ValueError, match="Unsupported axis"):
        compute_axis_rotation_quat("w", 1.0)


def test_quaternion_multiply_composes_rotations():
    quat_a = compute_axis_rotation_quat("z", math.pi / 2)
    quat_b = compute_axis_rotation_quat("z", math.pi / 2)

    composed = quaternion_multiply(quat_a, quat_b)

    assert np.allclose(composed, compute_axis_rotation_quat("z", math.pi))


@pytest.mark.parametrize(
    "distance, expected",
    [(0.1, False), (0.5, True), (1.2, False)],
)
def test_check_reachable(distance, expected):
    base = np.zeros(3)
    target = np.array([distance, 0.0, 0.0])

    assert bool(check_reachable(base, target)) is expected


def test_compute_pinhole_intrinsics():
    intrinsics = compute_pinhole_intrinsics(640, 480, 90.0)

    assert intrinsics.shape == (3, 3)
    assert intrinsics[0, 0] == pytest.approx(320.0)
    assert intrinsics[1, 1] == pytest.approx(320.0)
    assert intrinsics[0, 2] == pytest.approx(320.0)
    assert intrinsics[1, 2] == pytest.approx(240.0)
    assert intrinsics[2, 2] == pytest.approx(1.0)


@pytest.fixture()
def layout_scene(tmp_path: Path) -> Path:
    """Writes a minimal room/table/apple layout with meshes on disk."""
    # Meshes are authored in the y-up convention expected by `bfs_placement`.
    meshes = {
        "room": trimesh.creation.box(extents=(4.0, 3.0, 4.0)),
        "table": trimesh.creation.box(extents=(1.0, 0.4, 1.0)),
        "apple": trimesh.creation.box(extents=(0.08, 0.08, 0.08)),
    }
    for name, mesh in meshes.items():
        mesh_dir = tmp_path / name / "mesh"
        mesh_dir.mkdir(parents=True)
        mesh.export(mesh_dir / f"{name}.obj")
        mesh.export(tmp_path / name / "mesh_model.ply")

    layout_info = LayoutInfo(
        tree={"room": [["table", "IN"]], "table": [["apple", "ON"]]},
        relation={
            "background": "room",
            "context": "table",
            "robot": "franka",
            "manipulated_objs": ["apple"],
            "distractor_objs": [],
        },
        objs_mapping={
            "room": "background",
            "table": "context",
            "apple": "manipulated_objs",
        },
        assets={name: name for name in meshes},
    )
    layout_file = tmp_path / "scene_layout.json"
    layout_file.write_text(json.dumps(layout_info.to_dict()))

    return layout_file


def test_bfs_placement_positions_all_scene_nodes(layout_scene: Path):
    layout = bfs_placement(str(layout_scene), seed=42)

    assert set(layout.position) == {"room", "table", "apple", "franka"}
    assert layout.position["room"][:3] == [0, 0, 0]
    # Table sits on the floor, apple rests on top of the table.
    assert layout.position["table"][2] == pytest.approx(0.2, abs=1e-3)
    assert layout.position["apple"][2] > layout.position["table"][2]
    assert all(len(pose) == 7 for pose in layout.position.values())


def test_bfs_placement_is_deterministic_for_a_seed(layout_scene: Path):
    first = bfs_placement(str(layout_scene), seed=42)
    second = bfs_placement(str(layout_scene), seed=42)
    other = bfs_placement(str(layout_scene), seed=7)

    assert first.position == second.position
    assert first.position != other.position


def test_bfs_placement_without_rotation_keeps_identity_quaternions(
    layout_scene: Path,
):
    layout = bfs_placement(
        str(layout_scene),
        rotate_objs=False,
        rotate_bg=False,
        rotate_context=False,
        limit_reach_range=None,
        max_orient_diff=None,
        seed=3,
    )

    assert layout.position["room"][3:] == [0, 0, 0, 1]
    assert layout.position["table"][3:] == [0, 0, 0, 1]
    assert layout.position["apple"][3:] == [0, 0, 0, 1]


def test_bfs_placement_keeps_manipulated_object_within_reach(
    layout_scene: Path,
):
    layout = bfs_placement(str(layout_scene), seed=11)

    robot_xyz = np.array(layout.position["franka"][:3])
    apple_xyz = np.array(layout.position["apple"][:3])

    assert check_reachable(robot_xyz, apple_xyz, 0.20, 0.85)


def test_compose_mesh_scene_exports_placed_objects(
    layout_scene: Path, tmp_path: Path
):
    layout = bfs_placement(str(layout_scene), seed=5)
    layout.assets = {
        node: str(layout_scene.parent / node) for node in layout.assets
    }
    out_scene_path = tmp_path / "scene" / "composed.glb"

    compose_mesh_scene(layout, str(out_scene_path))

    scene = trimesh.load(out_scene_path)
    geometry_names = set(scene.geometry)
    assert out_scene_path.exists()
    assert {"table.obj", "apple.obj"}.issubset(geometry_names)
    assert "mesh_model.ply" not in geometry_names


def test_compose_mesh_scene_can_include_background(
    layout_scene: Path, tmp_path: Path
):
    layout = bfs_placement(str(layout_scene), seed=5)
    layout.assets = {
        node: str(layout_scene.parent / node) for node in layout.assets
    }
    out_scene_path = tmp_path / "scene" / "composed_bg.glb"

    compose_mesh_scene(layout, str(out_scene_path), with_bg=True)

    scene = trimesh.load(out_scene_path)
    assert "mesh_model.ply" in set(scene.geometry)
