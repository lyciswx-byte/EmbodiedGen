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


import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh
from embodied_gen.utils.io_utils import (
    URDFFile,
    _normalize_scale,
    _parse_xyz_rpy,
    load_json,
    load_mesh,
    save_mesh,
    write_json,
)

URDF_TEMPLATE = """<?xml version="1.0"?>
<robot name="sample_object">
   <link name="base_link">
      <visual>
         <origin xyz="0.1 0.2 0.3" rpy="1.5708 0 0"/>
         <geometry>
            <mesh filename="mesh/visual.obj" scale="2 2 2"/>
         </geometry>
      </visual>
      <collision>
         <origin xyz="0 0 0" rpy="0 0 0"/>
         <geometry>
            <mesh filename="mesh/collision.obj" scale="1 1 1"/>
         </geometry>
         <gazebo>
            <mu1>0.9</mu1>
            <mu2>0.8</mu2>
         </gazebo>
      </collision>
      <inertial>
         <mass value="1.25"/>
      </inertial>
      <extra_info>
         <category>mug</category>
      </extra_info>
      <custom_data>
         <affordance>
            <affordance_annot>annot/affordance.json</affordance_annot>
            <visual_seg>
               <geometry>
                  <mesh filename="mesh/part_seg.ply"/>
               </geometry>
            </visual_seg>
         </affordance>
      </custom_data>
   </link>
   <link name="left_finger"/>
   <link name="right_finger"/>
   <joint name="left_finger_joint" type="prismatic">
      <parent link="base_link"/>
      <child link="left_finger"/>
      <origin xyz="0 0 0.5" rpy="0 0 0"/>
      <axis xyz="0 1 0"/>
      <limit lower="0.0" upper="0.04" effort="30"/>
      <dynamics damping="5"/>
   </joint>
   <joint name="right_finger_joint" type="prismatic">
      <parent link="base_link"/>
      <child link="right_finger"/>
      <origin xyz="0 0 0.5" rpy="0 0 0"/>
      <axis xyz="0 -1 0"/>
      <limit lower="-0.01" upper="0.05" effort="20"/>
      <dynamics damping="3"/>
   </joint>
</robot>
"""


@pytest.fixture()
def urdf_file(tmp_path: Path) -> URDFFile:
    urdf_path = tmp_path / "object.urdf"
    urdf_path.write_text(URDF_TEMPLATE)
    mesh_dir = tmp_path / "mesh"
    mesh_dir.mkdir()
    trimesh.creation.box(extents=(0.2, 0.2, 0.2)).export(
        mesh_dir / "visual.obj"
    )
    trimesh.creation.box(extents=(0.2, 0.2, 0.2)).export(
        mesh_dir / "collision.obj"
    )

    return URDFFile(urdf_path)


def test_json_roundtrip_creates_parent_dirs(tmp_path: Path):
    payload = {"name": "mug", "scale": [1.0, 2.0, 3.0]}
    json_path = tmp_path / "nested" / "meta.json"

    write_json(payload, json_path)

    assert load_json(json_path) == payload


@pytest.mark.parametrize(
    "scale, expected",
    [
        ("2 3 4", (2.0, 3.0, 4.0)),
        ("0.5", (0.5, 0.5, 0.5)),
        (2, (2.0, 2.0, 2.0)),
        (np.float64(1.5), (1.5, 1.5, 1.5)),
        ([1.0, 2.0, 3.0], (1.0, 2.0, 3.0)),
    ],
)
def test_normalize_scale(scale, expected):
    assert _normalize_scale(scale) == expected


def test_normalize_scale_rejects_wrong_length():
    with pytest.raises(ValueError, match="1 or 3 values"):
        _normalize_scale("1 2")


def test_parse_xyz_rpy_defaults_and_parsing():
    assert _parse_xyz_rpy(None, (1.0, 2.0, 3.0), "origin") == [1.0, 2.0, 3.0]
    assert _parse_xyz_rpy("0 1 2", (0.0, 0.0, 0.0), "origin") == [
        0.0,
        1.0,
        2.0,
    ]

    with pytest.raises(ValueError, match="origin must have 3 values"):
        _parse_xyz_rpy("0 1", (0.0, 0.0, 0.0), "origin")


def test_urdf_read_fields(urdf_file: URDFFile):
    assert urdf_file.get_robot_name() == "sample_object"
    assert urdf_file.get_category() == "mug"
    assert urdf_file.get_mass() == pytest.approx(1.25)
    assert urdf_file.get_collision_friction() == (0.9, 0.8)
    assert urdf_file.get_link_names() == [
        "base_link",
        "left_finger",
        "right_finger",
    ]


def test_urdf_read_missing_path_returns_default_or_raises(
    urdf_file: URDFFile,
):
    assert urdf_file.read(".//missing", default="fallback") == "fallback"

    with pytest.raises(ValueError, match="URDF path not found"):
        urdf_file.read(".//missing", required=True)


def test_urdf_read_all_matches(urdf_file: URDFFile):
    joint_types = urdf_file.read(
        ".//joint", attr="type", all_matches=True, required=True
    )

    assert joint_types == ["prismatic", "prismatic"]


def test_urdf_resolves_mesh_paths_relative_to_urdf(urdf_file: URDFFile):
    visual_path = urdf_file.get_mesh_path("visual")
    seg_path = urdf_file.get_mesh_part_seg_path()
    annot_path = urdf_file.get_affordance_annot_path()

    assert visual_path == str(Path(urdf_file.urdf_dir) / "mesh" / "visual.obj")
    assert seg_path.endswith("mesh/part_seg.ply")
    assert annot_path.endswith("annot/affordance.json")


def test_urdf_get_mesh_transform_falls_back_to_defaults(urdf_file: URDFFile):
    visual_transform = urdf_file.get_mesh_transform("visual")
    collision_transform = urdf_file.get_mesh_transform("collision")

    assert visual_transform == {
        "origin_xyz": "0.1 0.2 0.3",
        "origin_rpy": "1.5708 0 0",
        "scale": "2 2 2",
    }
    assert collision_transform["scale"] == "1 1 1"


def test_urdf_prismatic_joint_control_info(urdf_file: URDFFile):
    control_info = urdf_file.get_prismatic_joint_control_info()

    assert control_info == {
        "open_qpos": 0.04,
        "close_qpos": 0.0,
        "drive_damping": 5.0,
        "force_limit": 20.0,
    }


def test_urdf_prismatic_joint_control_info_requires_joints(tmp_path: Path):
    urdf_path = tmp_path / "no_joint.urdf"
    urdf_path.write_text('<robot name="r"><link name="base_link"/></robot>')

    with pytest.raises(ValueError, match="No prismatic joint limits"):
        URDFFile(urdf_path).get_prismatic_joint_control_info()


def test_urdf_child_link_names_filter(urdf_file: URDFFile):
    assert urdf_file.get_child_link_names() == ["left_finger", "right_finger"]
    assert urdf_file.get_child_link_names(name_contains="LEFT") == [
        "left_finger"
    ]
    assert urdf_file.get_child_link_names(name_contains="wheel") == []


def test_urdf_link_transforms_apply_joint_origin_and_limit(
    urdf_file: URDFFile,
):
    transforms = urdf_file.get_link_transforms()

    assert np.allclose(transforms["base_link"], np.eye(4))
    # Joint origin z=0.5 plus prismatic upper limit along its own axis.
    assert np.allclose(transforms["left_finger"][:3, 3], [0.0, 0.04, 0.5])
    assert np.allclose(transforms["right_finger"][:3, 3], [0.0, -0.05, 0.5])


def test_urdf_load_link_geometry_mesh_falls_back_to_visual(
    urdf_file: URDFFile,
):
    mesh = urdf_file.load_link_geometry_mesh("base_link", "collision")

    assert isinstance(mesh, trimesh.Trimesh)
    assert np.allclose(mesh.bounds[1] - mesh.bounds[0], [0.2, 0.2, 0.2])


def test_urdf_load_link_geometry_mesh_errors(urdf_file: URDFFile):
    with pytest.raises(ValueError, match="URDF link not found"):
        urdf_file.load_link_geometry_mesh("missing_link")

    with pytest.raises(ValueError, match="does not contain visual geometry"):
        urdf_file.load_link_geometry_mesh("left_finger", "visual")


def test_urdf_write_updates_and_creates_nodes(urdf_file: URDFFile):
    urdf_file.write(
        {
            ".//extra_info/category": "bottle",
            ".//extra_info/source": {"attrs": {"name": "generated"}},
        }
    )
    urdf_file.reload()

    assert urdf_file.get_category() == "bottle"
    assert urdf_file.read(".//extra_info/source", attr="name") == "generated"


def test_urdf_load_link_geometry_mesh_requires_mesh_node(tmp_path: Path):
    urdf_path = tmp_path / "primitive.urdf"
    urdf_path.write_text(
        '<robot name="r"><link name="base_link"><visual><geometry>'
        '<box size="1 1 1"/></geometry></visual></link></robot>'
    )

    with pytest.raises(ValueError, match="does not contain a mesh geometry"):
        URDFFile(urdf_path).load_link_geometry_mesh("base_link")


def test_urdf_write_accepts_update_sequence(urdf_file: URDFFile, tmp_path):
    output_path = tmp_path / "object_updated.urdf"

    urdf_file.write(
        [{"path": ".//inertial/mass", "attrs": {"value": 3.5}}],
        urdf_path=output_path,
    )

    assert URDFFile(output_path).get_mass() == pytest.approx(3.5)


def test_urdf_write_rejects_updates_without_path(urdf_file: URDFFile):
    with pytest.raises(ValueError, match="missing path"):
        urdf_file.write([{"text": "value"}])


def test_urdf_write_rejects_complex_creation_paths(urdf_file: URDFFile):
    with pytest.raises(ValueError, match="simple element paths"):
        urdf_file.write({".//link[@name='x']/tag": "value"})


def test_urdf_joint_axis_must_be_non_zero():
    joint_node = ET.fromstring(
        '<joint type="prismatic"><axis xyz="0 0 0"/></joint>'
    )

    with pytest.raises(ValueError, match="joint axis must be non-zero"):
        URDFFile._joint_axis(joint_node)


def test_load_mesh_applies_scale_and_origin(tmp_path: Path):
    mesh_path = tmp_path / "box.obj"
    trimesh.creation.box(extents=(1.0, 1.0, 1.0)).export(mesh_path)

    mesh = load_mesh(
        mesh_path,
        origin_xyz="1 2 3",
        origin_rpy="0 0 0",
        scale="2 4 6",
    )

    assert np.allclose(mesh.bounds[1] - mesh.bounds[0], [2.0, 4.0, 6.0])
    assert np.allclose(mesh.centroid, [1.0, 2.0, 3.0])


def test_load_mesh_can_skip_transforms(tmp_path: Path):
    mesh_path = tmp_path / "box.obj"
    trimesh.creation.box(extents=(1.0, 1.0, 1.0)).export(mesh_path)

    mesh = load_mesh(
        mesh_path,
        origin_xyz="1 2 3",
        scale=3.0,
        apply_origin=False,
        apply_scale=False,
    )

    assert np.allclose(mesh.bounds[1] - mesh.bounds[0], [1.0, 1.0, 1.0])
    assert np.allclose(mesh.centroid, [0.0, 0.0, 0.0])


def test_save_mesh_undoes_urdf_transform(tmp_path: Path):
    source_path = tmp_path / "box.obj"
    trimesh.creation.box(extents=(1.0, 1.0, 1.0)).export(source_path)
    transform = dict(origin_xyz="0.5 0 0", origin_rpy="0 0 0", scale="2 2 2")
    mesh = load_mesh(source_path, **transform)

    output_path = tmp_path / "exported" / "box.obj"
    save_mesh(mesh, output_path, **transform)

    restored = load_mesh(output_path, apply_origin=False, apply_scale=False)
    assert np.allclose(restored.bounds[1] - restored.bounds[0], 1.0)
    assert np.allclose(restored.centroid, [0.0, 0.0, 0.0], atol=1e-6)


def test_save_mesh_does_not_mutate_input_mesh(tmp_path: Path):
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    original_vertices = mesh.vertices.copy()

    save_mesh(mesh, tmp_path / "box.obj")

    assert np.allclose(mesh.vertices, original_vertices)


def test_save_mesh_rejects_non_trimesh(tmp_path: Path):
    with pytest.raises(ValueError, match="must be a trimesh.Trimesh"):
        save_mesh(trimesh.Scene(), tmp_path / "scene.obj")


def test_save_mesh_rejects_zero_scale(tmp_path: Path):
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    with pytest.raises(ValueError, match="non-zero to invert"):
        save_mesh(mesh, tmp_path / "box.obj", scale="0 1 1")
