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


import pytest
from embodied_gen.utils.enum import (
    AssetType,
    LayoutInfo,
    RenderItems,
    Scene3DItemEnum,
    SimAssetMapper,
)

LAYOUT_RELATION = {
    "background": "room",
    "context": "table",
    "robot": "franka",
    "manipulated_objs": ["apple", "cup"],
    "distractor_objs": ["book"],
}


def test_render_items_values_are_strings():
    assert RenderItems.IMAGE == "image_color"
    assert RenderItems.DEPTH.value == "image_depth"


def test_scene3d_object_list_orders_background_and_context_first():
    objects = Scene3DItemEnum.object_list(LAYOUT_RELATION)

    assert objects == ["room", "table", "apple", "cup", "book"]


def test_scene3d_object_mapping_excludes_robot():
    mapping = Scene3DItemEnum.object_mapping(LAYOUT_RELATION)

    assert mapping == {
        "room": "background",
        "table": "context",
        "apple": "manipulated_objs",
        "cup": "manipulated_objs",
        "book": "distractor_objs",
    }
    assert "franka" not in mapping


def test_layout_info_json_roundtrip_keeps_defaults():
    layout = LayoutInfo(
        tree={"room": [["table", "IN"]]},
        relation=LAYOUT_RELATION,
    )

    restored = LayoutInfo.from_dict(layout.to_dict())

    assert restored == layout
    assert restored.position == {}
    assert restored.assets == {}


def test_layout_info_from_dict_reads_optional_fields():
    payload = {
        "tree": {"room": [["table", "IN"]]},
        "relation": LAYOUT_RELATION,
        "objs_desc": {"table": "a wooden table"},
        "assets": {"table": "outputs/table"},
        "position": {"table": [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0]},
    }

    layout = LayoutInfo.from_dict(payload)

    assert layout.objs_desc["table"] == "a wooden table"
    assert layout.assets["table"] == "outputs/table"
    assert layout.position["table"][-1] == 1.0
    assert layout.quality == {}


@pytest.mark.parametrize(
    "simulator, expected",
    [
        ("isaacsim", AssetType.USD),
        ("ISAACGYM", AssetType.URDF),
        ("mujoco", AssetType.MJCF),
        ("genesis", AssetType.MJCF),
        ("sapien", AssetType.URDF),
        ("sapien_articulated", AssetType.URDF),
        ("pybullet", AssetType.URDF),
    ],
)
def test_sim_asset_mapper_resolves_simulators(simulator, expected):
    assert SimAssetMapper[simulator] == expected


def test_sim_asset_mapper_rejects_unknown_simulator():
    with pytest.raises(KeyError):
        SimAssetMapper["unreal"]
