from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# -----------------------------------------------------------------------------
# LIBERO-like embodiment and observation geometry
# -----------------------------------------------------------------------------

IMAGE_SIZE = 128

# The LIBERO kitchen-table reference uses full dimensions (1.0, 1.2, 0.05)
# and center (0, 0, 0.90), so its upper surface is at z=0.925 m.
TABLE_FULL_SIZE = np.array([1.0, 1.2, 0.05], dtype=np.float64)
TABLE_CENTER = np.array([0.0, 0.0, 0.90], dtype=np.float64)
TABLE_TOP_Z = float(TABLE_CENTER[2] + TABLE_FULL_SIZE[2] / 2.0)

# LIBERO's OnTheGroundPanda root is x=-0.16-table_length/2=-0.66. The local
# Menagerie XML starts directly at the physical link0 mounting flange and has
# no floor stand. We preserve LIBERO x/y and table world coordinates, place
# link0 at tabletop mounting height, and draw a simple stand beneath it. This
# frame adjustment keeps the canonical hand pose above the work surface.
PANDA_BASE_POS = np.array([-0.66, 0.0, TABLE_TOP_Z], dtype=np.float64)
PANDA_BASE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

PANDA_ARM_QPOS = np.array(
    [0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.22675220, np.pi / 4.0],
    dtype=np.float64,
)
OPEN_FINGER_QPOS = 0.04

# Because the table world frame is retained exactly, the supplied LIBERO
# agentview pose can be reused directly. MuJoCo MJCF quaternions are wxyz.
AGENTVIEW_POS = np.array(
    [0.6586131746834771, 0.0, 1.6103500240372423], dtype=np.float64
)
AGENTVIEW_QUAT = np.array(
    [
        0.6380177736282349,
        0.3048497438430786,
        0.30484986305236816,
        0.6380177736282349,
    ],
    dtype=np.float64,
)
AGENTVIEW_FOVY_DEG = 45.0

# Menagerie hand-frame derivation:
#   * finger bodies extend along hand +Z, so outward/approach is hand +Z;
#   * the finger slide axis is hand Y, so Y is the gripper-opening direction;
#   * choose image-up as hand +X.
# A MuJoCo camera looks along camera -Z. Therefore its hand-frame axes are
# camera X=hand +Y, camera Y=hand +X, camera Z=hand -Z. That rotation is the
# normalized quaternion below. It matches the physical robosuite reference
# after deriving the axes; it was not copied under an assumed frame identity.
# The +X offset is 5 cm and lies outside the inspected hand visual mesh bound
# (+X max 0.031525 m).
WRIST_CAMERA_PARENT = "hand"
WRIST_CAMERA_POS = np.array([0.05, 0.0, 0.0], dtype=np.float64)
WRIST_CAMERA_QUAT = np.array(
    [0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0], dtype=np.float64
)
WRIST_CAMERA_FOVY_DEG = 75.0

YCB_SCALE = 1.0
YCB_ANCHORS = {
    "cracker_box": (-0.03, 0.20),
    "mustard_bottle": (0.05, -0.20),
    "apple": (-0.18, -0.05),
    "bowl": (0.22, 0.12),
}


def find_project_root() -> Path:
    start = Path(__file__).resolve().parent
    for candidate in (start, *start.parents):
        anchor = (
            candidate
            / "assets"
            / "benchmark"
            / "franka_emika_panda"
            / "panda.xml"
        )
        if anchor.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate assets/benchmark/franka_emika_panda/panda.xml"
    )


ROOT = find_project_root()
ASSET_ROOT = ROOT / "assets" / "benchmark"
PANDA_ROOT = ASSET_ROOT / "franka_emika_panda"
PANDA_XML = PANDA_ROOT / "panda.xml"
PANDA_MESH_ROOT = PANDA_ROOT / "assets"
OUTPUT_DIR = ROOT / "benchmark" / "alignment_output"


def mjcf_path(path: Path) -> str:
    return path.resolve().as_posix()


def vector_text(values: np.ndarray | tuple[float, ...]) -> str:
    return " ".join(f"{float(value):.16g}" for value in values)


def read_obj_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    vertices = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("v "):
                continue
            parts = line.split()
            point = np.array(
                [float(parts[1]), float(parts[2]), float(parts[3])]
            )
            minimum = np.minimum(minimum, point)
            maximum = np.maximum(maximum, point)
            vertices += 1
    if vertices == 0:
        raise RuntimeError(f"No OBJ vertices found in {path}")
    return minimum, maximum


def build_scene_xml() -> tuple[str, dict[str, np.ndarray]]:
    tree = ET.parse(PANDA_XML)
    root = tree.getroot()
    compiler = root.find("compiler")
    asset = root.find("asset")
    worldbody = root.find("worldbody")
    link0 = root.find("./worldbody/body[@name='link0']")
    hand = root.find(".//body[@name='hand']")
    if any(
        element is None for element in (compiler, asset, worldbody, link0, hand)
    ):
        raise RuntimeError("Unexpected Menagerie panda.xml structure")

    # Compiling from memory requires an explicit mesh directory; panda.xml
    # itself remains untouched.
    compiler.set("meshdir", mjcf_path(PANDA_MESH_ROOT))
    link0.set("pos", vector_text(PANDA_BASE_POS))
    link0.set("quat", vector_text(PANDA_BASE_QUAT))

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual,
        "headlight",
        {
            "ambient": "0.35 0.35 0.35",
            "diffuse": "0.65 0.65 0.65",
            "specular": "0.1 0.1 0.1",
        },
    )

    ET.SubElement(
        asset,
        "texture",
        {
            "name": "alignment_sky",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.72 0.80 0.90",
            "rgb2": "0.18 0.24 0.32",
            "width": "512",
            "height": "3072",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "alignment_floor_texture",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.55 0.56 0.58",
            "rgb2": "0.43 0.44 0.46",
            "width": "256",
            "height": "256",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "alignment_floor_material",
            "texture": "alignment_floor_texture",
            "texrepeat": "5 5",
            "texuniform": "true",
            "reflectance": "0.03",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "alignment_table_material",
            "rgba": "0.58 0.40 0.24 1",
            "specular": "0.12",
            "shininess": "0.15",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "alignment_stand_material",
            "rgba": "0.20 0.22 0.24 1",
            "specular": "0.18",
            "shininess": "0.25",
        },
    )

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "alignment_floor",
            "type": "plane",
            "pos": "0 0 -0.005",
            "size": "3 3 0.05",
            "material": "alignment_floor_material",
            "group": "0",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "alignment_tabletop",
            "type": "box",
            "pos": vector_text(TABLE_CENTER),
            "size": vector_text(TABLE_FULL_SIZE / 2.0),
            "material": "alignment_table_material",
            "group": "0",
        },
    )

    underside = float(TABLE_CENTER[2] - TABLE_FULL_SIZE[2] / 2.0)
    leg_half_height = underside / 2.0
    for index, (x, y) in enumerate(
        ((-0.44, -0.54), (-0.44, 0.54), (0.44, -0.54), (0.44, 0.54))
    ):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"alignment_table_leg_{index}",
                "type": "box",
                "pos": vector_text(np.array([x, y, leg_half_height])),
                "size": vector_text(
                    np.array([0.025, 0.025, leg_half_height])
                ),
                "material": "alignment_table_material",
                "contype": "0",
                "conaffinity": "0",
                "group": "0",
            },
        )

    # Visual stand for the floor-mounted reference; no task/controller role.
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "alignment_panda_stand",
            "type": "cylinder",
            "pos": vector_text(
                np.array(
                    [PANDA_BASE_POS[0], PANDA_BASE_POS[1], TABLE_TOP_Z / 2.0]
                )
            ),
            "size": vector_text(np.array([0.11, TABLE_TOP_Z / 2.0])),
            "material": "alignment_stand_material",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )

    object_centers: dict[str, np.ndarray] = {}
    for name, (x, y) in YCB_ANCHORS.items():
        folder = ASSET_ROOT / name / "google_16k"
        obj_path = folder / "textured.obj"
        texture_path = folder / "texture_map.png"
        for required in (obj_path, folder / "textured.mtl", texture_path):
            if not required.is_file():
                raise FileNotFoundError(required)
        minimum, maximum = read_obj_bounds(obj_path)
        texture_name = f"alignment_{name}_texture"
        material_name = f"alignment_{name}_material"
        mesh_name = f"alignment_{name}_mesh"
        ET.SubElement(
            asset,
            "texture",
            {
                "name": texture_name,
                "type": "2d",
                "file": mjcf_path(texture_path),
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": material_name,
                "texture": texture_name,
                "specular": "0.12",
                "shininess": "0.10",
            },
        )
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": mesh_name,
                "file": mjcf_path(obj_path),
                "scale": vector_text(np.array([YCB_SCALE] * 3)),
            },
        )
        body_position = np.array(
            [x, y, TABLE_TOP_Z - minimum[2] * YCB_SCALE]
        )
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": f"alignment_{name}",
                "pos": vector_text(body_position),
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"alignment_{name}_visual",
                "type": "mesh",
                "mesh": mesh_name,
                "material": material_name,
                "contype": "0",
                "conaffinity": "0",
                "group": "2",
            },
        )
        object_centers[name] = (
            body_position + 0.5 * (minimum + maximum) * YCB_SCALE
        )

    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "agentview",
            "mode": "fixed",
            "pos": vector_text(AGENTVIEW_POS),
            "quat": vector_text(AGENTVIEW_QUAT),
            "fovy": f"{AGENTVIEW_FOVY_DEG:g}",
        },
    )
    ET.SubElement(
        hand,
        "camera",
        {
            "name": "eye_in_hand",
            "mode": "fixed",
            "pos": vector_text(WRIST_CAMERA_POS),
            "quat": vector_text(WRIST_CAMERA_QUAT),
            "fovy": f"{WRIST_CAMERA_FOVY_DEG:g}",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "alignment_key",
            "pos": "0.2 -0.8 2.1",
            "dir": "-0.1 0.25 -1",
            "diffuse": "0.72 0.72 0.72",
            "specular": "0.12 0.12 0.12",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "alignment_fill",
            "pos": "0.8 0.8 1.8",
            "dir": "-0.4 -0.25 -1",
            "diffuse": "0.38 0.38 0.38",
            "specular": "0.05 0.05 0.05",
        },
    )
    return ET.tostring(root, encoding="unicode"), object_centers


def set_named_joint_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    name: str,
    value: float,
) -> None:
    joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    if joint_id < 0:
        raise KeyError(f"Missing joint: {name}")
    if model.jnt_type[joint_id] not in (
        mujoco.mjtJoint.mjJNT_HINGE,
        mujoco.mjtJoint.mjJNT_SLIDE,
    ):
        raise ValueError(f"Expected one-DoF joint: {name}")
    data.qpos[int(model.jnt_qposadr[joint_id])] = value


def get_named_joint_qpos(
    model: mujoco.MjModel, data: mujoco.MjData, name: str
) -> float:
    joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    return float(data.qpos[int(model.jnt_qposadr[joint_id])])


def camera_world_pose(
    model: mujoco.MjModel, data: mujoco.MjData, name: str
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )
    if camera_id < 0:
        raise KeyError(f"Missing camera: {name}")
    position = data.cam_xpos[camera_id].copy()
    rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
    return camera_id, position, quaternion, rotation


def point_visible(
    point: np.ndarray,
    camera_position: np.ndarray,
    camera_rotation: np.ndarray,
    fovy: float,
) -> bool:
    local = camera_rotation.T @ (point - camera_position)
    depth = -float(local[2])
    if depth <= 0.0:
        return False
    half_extent = depth * np.tan(np.deg2rad(fovy) / 2.0)
    return (
        abs(float(local[0])) <= half_extent
        and abs(float(local[1])) <= half_extent
    )


def render_camera(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera_name: str,
    scene_option: mujoco.MjvOption,
) -> np.ndarray:
    renderer.update_scene(
        data, camera=camera_name, scene_option=scene_option
    )
    image = np.asarray(renderer.render()).copy()
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise RuntimeError(
            f"{camera_name} produced unexpected shape {image.shape}"
        )
    if not np.isfinite(image).all() or int(image.max()) == int(image.min()):
        raise RuntimeError(f"{camera_name} produced an invalid or blank image")
    return image


def save_comparison(
    images: list[tuple[str, np.ndarray]], destination: Path
) -> None:
    scale = 2
    panel_size = IMAGE_SIZE * scale
    caption_height = 34
    canvas = Image.new(
        "RGB", (panel_size * 2, (panel_size + caption_height) * 2), "white"
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    resampling = getattr(Image, "Resampling", Image).NEAREST
    for index, (label, array) in enumerate(images):
        row, column = divmod(index, 2)
        x = column * panel_size
        y = row * (panel_size + caption_height)
        panel = Image.fromarray(array, mode="RGB").resize(
            (panel_size, panel_size), resample=resampling
        )
        canvas.paste(panel, (x, y))
        draw.text(
            (x + 7, y + panel_size + 7),
            label,
            fill="black",
            font=font,
        )
    canvas.save(destination)


def launch_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[:] = 0
            viewer.opt.geomgroup[0] = 1
            viewer.opt.geomgroup[1] = 1
            viewer.opt.geomgroup[2] = 1
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.fixedcamid = -1
            viewer.cam.lookat[:] = [0.0, 0.0, 1.05]
            viewer.cam.distance = 2.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -25.0
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / 60.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Render diagnostics without opening the interactive viewer.",
    )
    args = parser.parse_args()

    xml, object_centers = build_scene_xml()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    arm_names = [f"joint{index}" for index in range(1, 8)]
    for name, value in zip(arm_names, PANDA_ARM_QPOS, strict=True):
        set_named_joint_qpos(model, data, name, float(value))
    for name in ("finger_joint1", "finger_joint2"):
        set_named_joint_qpos(model, data, name, OPEN_FINGER_QPOS)
    mujoco.mj_forward(model, data)

    actual_arm = np.array(
        [get_named_joint_qpos(model, data, name) for name in arm_names]
    )
    actual_fingers = np.array(
        [
            get_named_joint_qpos(model, data, name)
            for name in ("finger_joint1", "finger_joint2")
        ]
    )
    if not np.array_equal(actual_arm, PANDA_ARM_QPOS):
        raise RuntimeError(f"Arm qpos mismatch: {actual_arm}")
    if not np.array_equal(
        actual_fingers, np.full(2, OPEN_FINGER_QPOS)
    ):
        raise RuntimeError(f"Finger qpos mismatch: {actual_fingers}")

    agent_id, agent_position, agent_quaternion, agent_rotation = (
        camera_world_pose(model, data, "agentview")
    )
    wrist_id, wrist_position, wrist_quaternion, wrist_rotation = (
        camera_world_pose(model, data, "eye_in_hand")
    )
    wrist_parent_id = int(model.cam_bodyid[wrist_id])
    wrist_parent = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, wrist_parent_id
    )
    hand_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, WRIST_CAMERA_PARENT
    )
    hand_position = data.xpos[hand_id].copy()

    if wrist_parent != WRIST_CAMERA_PARENT:
        raise RuntimeError(
            f"Wrist camera attached to {wrist_parent}, not {WRIST_CAMERA_PARENT}"
        )
    tabletop_center = np.array([0.0, 0.0, TABLE_TOP_Z])
    if not point_visible(
        tabletop_center,
        agent_position,
        agent_rotation,
        AGENTVIEW_FOVY_DEG,
    ):
        raise RuntimeError("Agentview does not include the tabletop center")
    if not point_visible(
        hand_position,
        agent_position,
        agent_rotation,
        AGENTVIEW_FOVY_DEG,
    ):
        raise RuntimeError("Agentview does not include the gripper hand")

    wrist_look = -wrist_rotation[:, 2]
    if wrist_look[2] >= -1e-6:
        raise RuntimeError(
            "Eye-in-hand camera does not face down/out toward the workspace"
        )
    distance_to_table = (
        TABLE_TOP_Z - wrist_position[2]
    ) / wrist_look[2]
    wrist_table_intersection = (
        wrist_position + distance_to_table * wrist_look
    )
    inside_table = (
        abs(wrist_table_intersection[0] - TABLE_CENTER[0])
        <= TABLE_FULL_SIZE[0] / 2.0
        and abs(wrist_table_intersection[1] - TABLE_CENTER[1])
        <= TABLE_FULL_SIZE[1] / 2.0
        and distance_to_table > 0.0
    )
    if not inside_table:
        raise RuntimeError(
            "Eye-in-hand optical axis does not intersect the tabletop"
        )

    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:] = 0
    scene_option.geomgroup[0] = 1
    scene_option.geomgroup[1] = 1
    scene_option.geomgroup[2] = 1
    if scene_option.geomgroup[3] != 0:
        raise RuntimeError("Panda collision geometry group 3 must remain hidden")

    renderer = mujoco.Renderer(
        model, height=IMAGE_SIZE, width=IMAGE_SIZE
    )
    try:
        agent_raw = render_camera(
            renderer, data, "agentview", scene_option
        )
        wrist_raw = render_camera(
            renderer, data, "eye_in_hand", scene_option
        )
    finally:
        renderer.close()

    agent_rotated = np.ascontiguousarray(agent_raw[::-1, ::-1, :])
    wrist_rotated = np.ascontiguousarray(wrist_raw[::-1, ::-1, :])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "agentview_raw.png": agent_raw,
        "eye_in_hand_raw.png": wrist_raw,
        "agentview_rot180_diagnostic.png": agent_rotated,
        "eye_in_hand_rot180_diagnostic.png": wrist_rotated,
    }
    for filename, image in outputs.items():
        Image.fromarray(image, mode="RGB").save(OUTPUT_DIR / filename)
    save_comparison(
        [
            ("agentview raw", agent_raw),
            ("agentview 180 diagnostic", agent_rotated),
            ("eye-in-hand raw", wrist_raw),
            ("eye-in-hand 180 diagnostic", wrist_rotated),
        ],
        OUTPUT_DIR / "alignment_comparison.png",
    )

    print(f"Project root: {ROOT}")
    print(f"Panda XML: {PANDA_XML.resolve()}")
    print(f"Table center: {TABLE_CENTER.tolist()}")
    print(f"Table full dimensions: {TABLE_FULL_SIZE.tolist()}")
    print(f"Tabletop height: {TABLE_TOP_Z:.9f}")
    print(f"Panda base position: {PANDA_BASE_POS.tolist()}")
    print(f"Panda base quaternion (wxyz): {PANDA_BASE_QUAT.tolist()}")
    print(f"Actual arm qpos: {actual_arm.tolist()}")
    print(f"Finger qpos: {actual_fingers.tolist()}")
    print(f"Agentview camera id: {agent_id}")
    print(f"Agentview world position: {agent_position.tolist()}")
    print(
        "Agentview world quaternion (wxyz): "
        f"{agent_quaternion.tolist()}"
    )
    print(
        f"Agentview world rotation matrix: {agent_rotation.tolist()}"
    )
    print(f"Eye-in-hand parent body: {wrist_parent}")
    print(
        f"Eye-in-hand local position: {model.cam_pos[wrist_id].tolist()}"
    )
    print(
        "Eye-in-hand local quaternion (wxyz): "
        f"{model.cam_quat[wrist_id].tolist()}"
    )
    print(f"Eye-in-hand world position: {wrist_position.tolist()}")
    print(
        "Eye-in-hand world quaternion (wxyz): "
        f"{wrist_quaternion.tolist()}"
    )
    print(
        "Eye-in-hand optical-axis/table intersection: "
        f"{wrist_table_intersection.tolist()}"
    )
    for name, center in object_centers.items():
        print(
            f"YCB anchor {name}: center={center.tolist()}, "
            f"scale={YCB_SCALE:.1f}"
        )
    for name, image in (
        ("agentview", agent_raw),
        ("eye_in_hand", wrist_raw),
    ):
        print(
            f"{name} render: shape={image.shape}, min={int(image.min())}, "
            f"max={int(image.max())}, mean={float(image.mean()):.6f}, "
            f"finite={bool(np.isfinite(image).all())}, "
            f"nonblank={bool(image.max() > image.min())}"
        )
    print(
        "Panda render geom groups: 0,1,2 visible; collision group 3 hidden"
    )
    print(f"Output directory: {OUTPUT_DIR}")

    if not args.no_viewer:
        launch_viewer(model, data)


if __name__ == "__main__":
    main()
