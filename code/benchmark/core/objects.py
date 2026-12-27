from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np

from .scene import alignment, build_control_scene_xml


YCB_SCALE = 1.0
CollisionKind = Literal["box", "cylinder", "sphere", "visual_only"]
MarkerKind = Literal["circle", "rectangle", "rectangle_frame"]


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    visual_mesh_path: Path
    texture_path: Path
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    nominal_dimensions: np.ndarray
    collision_kind: CollisionKind
    scale: float
    original_mass: float | None
    mass_multiplier: float | None
    mass: float | None
    default_upright_quaternion_wxyz: tuple[float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
    )

    @property
    def dynamic_supported(self) -> bool:
        return self.collision_kind != "visual_only" and self.mass is not None


@dataclass(frozen=True)
class ObjectSpawn:
    name: str
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    dynamic: bool = True
    instance_name: str | None = None

    @property
    def resolved_instance_name(self) -> str:
        return self.name if self.instance_name is None else self.instance_name


def spawn_object(
    name: str,
    position: tuple[float, float, float],
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    *,
    dynamic: bool = True,
    instance_name: str | None = None,
) -> ObjectSpawn:
    """Create a task-neutral object-spawn description for BenchmarkEnv."""
    return ObjectSpawn(name, position, orientation_wxyz, dynamic, instance_name)


@dataclass(frozen=True)
class TargetMarker:
    name: str
    kind: MarkerKind
    position_xy: tuple[float, float]
    size: tuple[float, float]
    color_rgba: tuple[float, float, float, float] = (0.15, 0.65, 0.25, 0.8)
    frame_width: float = 0.0


@dataclass(frozen=True)
class WorkspaceRegion:
    name: str
    x_range: tuple[float, float]
    y_range: tuple[float, float]

    @property
    def center_xy(self) -> tuple[float, float]:
        return (
            0.5 * (self.x_range[0] + self.x_range[1]),
            0.5 * (self.y_range[0] + self.y_range[1]),
        )

    def contains_xy(self, position: Sequence[float]) -> bool:
        return bool(
            self.x_range[0] <= position[0] <= self.x_range[1]
            and self.y_range[0] <= position[1] <= self.y_range[1]
        )

    def sample_xy(self, rng: np.random.Generator) -> tuple[float, float]:
        return (
            float(rng.uniform(*self.x_range)),
            float(rng.uniform(*self.y_range)),
        )


# From the Panda side of the table, image-left is world -Y and image-right is
# world +Y for the accepted agentview. All bounds stay inside the conservative
# reachable portion of the 1.0 x 1.2 m tabletop.
CENTRAL_MANIPULATION_REGION = WorkspaceRegion(
    "central_manipulation", (-0.30, 0.12), (-0.26, 0.26)
)
LEFT_SOURCE_REGION = WorkspaceRegion(
    "left_source", (-0.25, 0.05), (-0.36, -0.18)
)
RIGHT_TARGET_REGION = WorkspaceRegion(
    "right_target", (-0.25, 0.05), (0.18, 0.36)
)
WORKSPACE_REGIONS = {
    region.name: region
    for region in (
        CENTRAL_MANIPULATION_REGION,
        LEFT_SOURCE_REGION,
        RIGHT_TARGET_REGION,
    )
}


# Plausible rigid-body masses in kilograms. Bowl contact is intentionally
# deferred because a solid primitive would destroy its container semantics.
_OBJECT_PHYSICS: dict[str, tuple[CollisionKind, float | None]] = {
    "cracker_box": ("box", 0.411),
    "tomato_soup_can": ("cylinder", 0.349),
    "mustard_bottle": ("box", 0.603),
    "apple": ("sphere", 0.150),
    "orange": ("sphere", 0.150),
    "bowl": ("visual_only", None),
}

# Calibrated defaults. Explicit overrides keep the calibration sweep
# reproducible and let downstream scenes opt into alternate object sets.
DEFAULT_OBJECT_SCALES: dict[str, float] = {
    **{name: 1.0 for name in _OBJECT_PHYSICS},
    "mustard_bottle": 0.90,
    "apple": 0.90,
    "orange": 0.90,
}
DEFAULT_MASS_MULTIPLIERS: dict[str, float] = {
    **{
        name: 1.0
        for name, (_, mass) in _OBJECT_PHYSICS.items()
        if mass is not None
    },
    "cracker_box": 0.35,
    "tomato_soup_can": 0.35,
    "mustard_bottle": 0.425,
    "apple": 0.40,
    "orange": 0.45,
}
DEFAULT_GRASP_FRICTION: dict[str, float] = {
    **{
        name: 0.8
        for name, (_, mass) in _OBJECT_PHYSICS.items()
        if mass is not None
    },
    "cracker_box": 1.2,
    "tomato_soup_can": 0.8,
    "mustard_bottle": 1.0,
    "apple": 1.5,
    "orange": 1.5,
}
OBJECT_TABLE_FRICTION = (0.8, 0.02, 0.002)


def _obj_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    vertices = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("v "):
                continue
            values = line.split()
            point = np.array(
                [float(values[1]), float(values[2]), float(values[3])],
                dtype=np.float64,
            )
            minimum = np.minimum(minimum, point)
            maximum = np.maximum(maximum, point)
            vertices += 1
    if vertices == 0:
        raise RuntimeError(f"No vertices in {path}")
    return minimum, maximum


def load_object_registry(
    asset_root: Path | None = None,
    scale_overrides: Mapping[str, float] | None = None,
    mass_multiplier_overrides: Mapping[str, float] | None = None,
) -> dict[str, ObjectSpec]:
    root = alignment.ASSET_ROOT if asset_root is None else Path(asset_root)
    scales = dict(DEFAULT_OBJECT_SCALES)
    if scale_overrides is not None:
        unknown = set(scale_overrides) - set(_OBJECT_PHYSICS)
        if unknown:
            raise KeyError(f"Unknown scale overrides: {sorted(unknown)}")
        scales.update(scale_overrides)
    mass_multipliers = dict(DEFAULT_MASS_MULTIPLIERS)
    if mass_multiplier_overrides is not None:
        unknown = set(mass_multiplier_overrides) - set(DEFAULT_MASS_MULTIPLIERS)
        if unknown:
            raise KeyError(f"Unknown mass overrides: {sorted(unknown)}")
        mass_multipliers.update(mass_multiplier_overrides)
    registry: dict[str, ObjectSpec] = {}
    for name, (collision_kind, original_mass) in _OBJECT_PHYSICS.items():
        scale = float(scales[name])
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Object scale must be finite and positive: {name}")
        folder = root / name / "google_16k"
        mesh_path = folder / "textured.obj"
        texture_path = folder / "texture_map.png"
        material_path = folder / "textured.mtl"
        for required in (mesh_path, texture_path, material_path):
            if not required.is_file():
                raise FileNotFoundError(required)
        bounds_min, bounds_max = _obj_bounds(mesh_path)
        mass = (
            None
            if original_mass is None
            else float(original_mass * scale**3 * mass_multipliers[name])
        )
        registry[name] = ObjectSpec(
            name=name,
            visual_mesh_path=mesh_path.resolve(),
            texture_path=texture_path.resolve(),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            nominal_dimensions=(bounds_max - bounds_min) * YCB_SCALE * scale,
            collision_kind=collision_kind,
            scale=scale,
            original_mass=original_mass,
            mass_multiplier=(
                None if original_mass is None else mass_multipliers[name]
            ),
            mass=mass,
        )
    return registry


def circular_target(
    name: str,
    position_xy: tuple[float, float],
    radius: float,
    color_rgba: tuple[float, float, float, float] = (0.15, 0.65, 0.25, 0.8),
) -> TargetMarker:
    if radius <= 0.0:
        raise ValueError("Target radius must be positive")
    return TargetMarker(name, "circle", position_xy, (radius, radius), color_rgba)


def rectangular_target(
    name: str,
    position_xy: tuple[float, float],
    full_size_xy: tuple[float, float],
    color_rgba: tuple[float, float, float, float] = (0.20, 0.45, 0.90, 0.8),
) -> TargetMarker:
    if full_size_xy[0] <= 0.0 or full_size_xy[1] <= 0.0:
        raise ValueError("Target rectangle dimensions must be positive")
    return TargetMarker(name, "rectangle", position_xy, full_size_xy, color_rgba)


def rectangular_frame_target(
    name: str,
    position_xy: tuple[float, float],
    full_size_xy: tuple[float, float],
    *,
    frame_width: float = 0.008,
    color_rgba: tuple[float, float, float, float] = (0.20, 0.55, 0.70, 0.9),
) -> TargetMarker:
    if full_size_xy[0] <= 0.0 or full_size_xy[1] <= 0.0:
        raise ValueError("Target frame dimensions must be positive")
    if frame_width <= 0.0 or 2.0 * frame_width >= min(full_size_xy):
        raise ValueError("Target frame width must fit inside its outer dimensions")
    return TargetMarker(
        name,
        "rectangle_frame",
        position_xy,
        full_size_xy,
        color_rgba,
        frame_width,
    )


def _remove_alignment_preview_objects(
    root: ET.Element, registry: dict[str, ObjectSpec]
) -> None:
    worldbody = root.find("worldbody")
    asset = root.find("asset")
    if worldbody is None or asset is None:
        raise RuntimeError("Frozen scene lacks worldbody or asset")
    body_names = {f"alignment_{name}" for name in registry}
    for child in list(worldbody):
        if child.tag == "body" and child.get("name") in body_names:
            worldbody.remove(child)
    asset_prefixes = tuple(f"alignment_{name}_" for name in registry)
    for child in list(asset):
        if (child.get("name") or "").startswith(asset_prefixes):
            asset.remove(child)


def _add_object_assets(
    asset: ET.Element, specs: Sequence[ObjectSpec]
) -> None:
    for spec in specs:
        prefix = f"benchmark_ycb_{spec.name}"
        ET.SubElement(
            asset,
            "texture",
            {
                "name": f"{prefix}_texture",
                "type": "2d",
                "file": alignment.mjcf_path(spec.texture_path),
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": f"{prefix}_material",
                "texture": f"{prefix}_texture",
                "specular": "0.12",
                "shininess": "0.10",
            },
        )
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": f"{prefix}_mesh",
                "file": alignment.mjcf_path(spec.visual_mesh_path),
                "scale": alignment.vector_text(np.full(3, spec.scale)),
            },
        )


def _add_collision_geom(
    body: ET.Element, spec: ObjectSpec, instance: str
) -> tuple[str, ...]:
    dimensions = spec.nominal_dimensions
    attributes = {
        "name": f"{instance}_collision",
        "class": "collision",
        "pos": alignment.vector_text(np.array([0.0, 0.0, dimensions[2] / 2.0])),
        "mass": f"{spec.mass:.9g}",
        "friction": alignment.vector_text(OBJECT_TABLE_FRICTION),
        "rgba": "0 0 0 0",
        "group": "3",
    }
    if spec.collision_kind == "box":
        attributes.update(
            {"type": "box", "size": alignment.vector_text(dimensions / 2.0)}
        )
    elif spec.collision_kind == "cylinder":
        radius = float(max(dimensions[0], dimensions[1]) / 2.0)
        attributes.update(
            {
                "type": "cylinder",
                "size": alignment.vector_text(
                    np.array([radius, dimensions[2] / 2.0])
                ),
            }
        )
    elif spec.collision_kind == "sphere":
        radius = float(max(dimensions) / 2.0)
        attributes.update(
            {
                "type": "sphere",
                "pos": alignment.vector_text(np.array([0.0, 0.0, radius])),
                "size": f"{radius:.16g}",
            }
        )
    else:
        raise ValueError(f"No dynamic collision for {spec.name}")
    ET.SubElement(body, "geom", attributes)
    return (attributes["name"],)


def _name_fingertip_pad_geoms(root: ET.Element) -> tuple[str, ...]:
    names: list[str] = []
    for side in ("left", "right"):
        body = root.find(f".//body[@name='{side}_finger']")
        if body is None:
            raise RuntimeError(f"Panda scene is missing {side}_finger")
        pads = [
            geom
            for geom in body.findall("geom")
            if (geom.get("class") or "").startswith("fingertip_pad_collision_")
        ]
        if len(pads) != 5:
            raise RuntimeError(
                f"Expected five unnamed {side} fingertip pads, found {len(pads)}"
            )
        for index, geom in enumerate(pads, start=1):
            if geom.get("name") is not None:
                raise RuntimeError("Downloaded fingertip pad unexpectedly has a name")
            name = f"benchmark_{side}_fingertip_pad_{index}"
            geom.set("name", name)
            names.append(name)
    return tuple(names)


def _add_grasp_contact_pairs(
    root: ET.Element,
    object_collision_geoms: Mapping[str, Sequence[str]],
    grasp_friction: Mapping[str, float],
) -> None:
    if not object_collision_geoms:
        return
    pad_names = _name_fingertip_pad_geoms(root)
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for object_name, collision_names in object_collision_geoms.items():
        sliding = float(grasp_friction[object_name])
        if not np.isfinite(sliding) or sliding <= 0.0:
            raise ValueError(
                f"Grasp friction must be finite and positive: {object_name}"
            )
        pair_friction = alignment.vector_text(
            np.array([sliding, sliding, 0.02, 0.002, 0.002])
        )
        for collision_name in collision_names:
            for pad_name in pad_names:
                ET.SubElement(
                    contact,
                    "pair",
                    {
                        "name": f"{pad_name}_{collision_name}_contact",
                        "geom1": pad_name,
                        "geom2": collision_name,
                        "condim": "3",
                        "friction": pair_friction,
                    },
                )


def _add_target_marker(worldbody: ET.Element, marker: TargetMarker) -> None:
    if not marker.name or any(character.isspace() for character in marker.name):
        raise ValueError("Marker name must be nonempty and contain no whitespace")
    thickness = 0.001
    attributes = {
        "name": f"target_{marker.name}",
        "pos": alignment.vector_text(
            np.array(
                [
                    marker.position_xy[0],
                    marker.position_xy[1],
                    alignment.TABLE_TOP_Z + thickness / 2.0 + 1e-5,
                ]
            )
        ),
        "rgba": alignment.vector_text(np.asarray(marker.color_rgba)),
        "contype": "0",
        "conaffinity": "0",
        "group": "2",
    }
    if marker.kind == "rectangle_frame":
        half_x = marker.size[0] / 2.0
        half_y = marker.size[1] / 2.0
        half_width = marker.frame_width / 2.0
        common = {
            "rgba": attributes["rgba"],
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        }
        segments = (
            ("near", (marker.position_xy[0] - half_x + half_width, marker.position_xy[1]), (half_width, half_y)),
            ("far", (marker.position_xy[0] + half_x - half_width, marker.position_xy[1]), (half_width, half_y)),
            ("left", (marker.position_xy[0], marker.position_xy[1] - half_y + half_width), (half_x - marker.frame_width, half_width)),
            ("right", (marker.position_xy[0], marker.position_xy[1] + half_y - half_width), (half_x - marker.frame_width, half_width)),
        )
        for segment, position_xy, half_size_xy in segments:
            ET.SubElement(
                worldbody,
                "geom",
                {
                    **common,
                    "name": f"target_{marker.name}_{segment}",
                    "type": "box",
                    "pos": alignment.vector_text(
                        np.array(
                            [
                                position_xy[0],
                                position_xy[1],
                                alignment.TABLE_TOP_Z + thickness / 2.0 + 1e-5,
                            ]
                        )
                    ),
                    "size": alignment.vector_text(
                        np.array([half_size_xy[0], half_size_xy[1], thickness / 2.0])
                    ),
                },
            )
        return
    if marker.kind == "circle":
        attributes.update(
            {"type": "cylinder", "size": f"{marker.size[0]:.16g} {thickness / 2.0:.16g}"}
        )
    else:
        attributes.update(
            {
                "type": "box",
                "size": alignment.vector_text(
                    np.array(
                        [marker.size[0] / 2.0, marker.size[1] / 2.0, thickness / 2.0]
                    )
                ),
            }
        )
    ET.SubElement(worldbody, "geom", attributes)


def build_benchmark_scene_xml(
    spawns: Sequence[ObjectSpawn] = (),
    markers: Sequence[TargetMarker] = (),
    *,
    scale_overrides: Mapping[str, float] | None = None,
    mass_multiplier_overrides: Mapping[str, float] | None = None,
    grasp_friction_overrides: Mapping[str, float] | None = None,
) -> tuple[str, dict[str, ObjectSpec]]:
    registry = load_object_registry(
        scale_overrides=scale_overrides,
        mass_multiplier_overrides=mass_multiplier_overrides,
    )
    grasp_friction = dict(DEFAULT_GRASP_FRICTION)
    if grasp_friction_overrides is not None:
        unknown = set(grasp_friction_overrides) - set(DEFAULT_GRASP_FRICTION)
        if unknown:
            raise KeyError(f"Unknown friction overrides: {sorted(unknown)}")
        grasp_friction.update(grasp_friction_overrides)
    root = ET.fromstring(build_control_scene_xml())
    _remove_alignment_preview_objects(root, registry)
    asset = root.find("asset")
    worldbody = root.find("worldbody")
    if asset is None or worldbody is None:
        raise RuntimeError("Benchmark scene lacks asset or worldbody")

    names = [spawn.resolved_instance_name for spawn in spawns]
    if len(set(names)) != len(names):
        raise ValueError("Object instance names must be unique")
    if any(not name or any(character.isspace() for character in name) for name in names):
        raise ValueError("Object instance names must be nonempty and contain no whitespace")
    used_specs = {spawn.name: registry[spawn.name] for spawn in spawns}
    _add_object_assets(asset, list(used_specs.values()))

    collision_geoms: dict[str, tuple[str, ...]] = {}
    for spawn in spawns:
        spec = registry.get(spawn.name)
        if spec is None:
            raise KeyError(f"Unknown YCB object: {spawn.name}")
        if spawn.dynamic and not spec.dynamic_supported:
            raise ValueError(
                f"{spawn.name} physics is deferred; spawn it as static visual-only"
            )
        position = np.asarray(spawn.position, dtype=np.float64)
        quaternion = np.asarray(spawn.orientation_wxyz, dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError("Object pose must be position (3,) and quaternion (4,)")
        if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            raise ValueError("Object pose must be finite")
        norm = float(np.linalg.norm(quaternion))
        if norm <= 0.0:
            raise ValueError("Object quaternion must be nonzero")
        quaternion = quaternion / norm
        instance = spawn.resolved_instance_name
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": instance,
                "pos": alignment.vector_text(position),
                "quat": alignment.vector_text(quaternion),
            },
        )
        if spawn.dynamic:
            ET.SubElement(body, "freejoint", {"name": f"{instance}_freejoint"})
        center_xy = 0.5 * (spec.bounds_min[:2] + spec.bounds_max[:2])
        visual_offset = (
            np.array([-center_xy[0], -center_xy[1], -spec.bounds_min[2]])
            * spec.scale
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{instance}_visual",
                "type": "mesh",
                "mesh": f"benchmark_ycb_{spec.name}_mesh",
                "material": f"benchmark_ycb_{spec.name}_material",
                "pos": alignment.vector_text(visual_offset),
                "mass": "0",
                "contype": "0",
                "conaffinity": "0",
                "group": "2",
            },
        )
        if spawn.dynamic:
            collision_geoms[instance] = _add_collision_geom(body, spec, instance)

    for marker in markers:
        _add_target_marker(worldbody, marker)
    _add_grasp_contact_pairs(
        root,
        collision_geoms,
        {
            spawn.resolved_instance_name: grasp_friction[spawn.name]
            for spawn in spawns
            if spawn.dynamic
        },
    )
    return ET.tostring(root, encoding="unicode"), registry
