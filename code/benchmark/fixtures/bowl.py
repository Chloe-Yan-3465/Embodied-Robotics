from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

import numpy as np

try:
    from ..core.scene import alignment
except ImportError:
    from core.scene import alignment


@dataclass(frozen=True)
class BowlCollisionSpec:
    bottom_radius_m: float = 0.056
    bottom_half_height_m: float = 0.003
    inner_radius_m: float = 0.056
    wall_radial_thickness_m: float = 0.010
    wall_height_m: float = 0.050
    wall_segments: int = 12
    sliding_friction: float = 0.8

    @property
    def wall_center_radius_m(self) -> float:
        return self.inner_radius_m + self.wall_radial_thickness_m / 2.0

    @property
    def wall_tangential_half_length_m(self) -> float:
        return self.wall_center_radius_m * float(
            np.tan(np.pi / self.wall_segments)
        )

    @property
    def rim_height_m(self) -> float:
        return self.wall_height_m

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result.update(
            {
                "wall_center_radius_m": self.wall_center_radius_m,
                "wall_tangential_half_length_m": self.wall_tangential_half_length_m,
                "rim_height_m": self.rim_height_m,
                "construction": "bottom cylinder plus twelve tangential box walls",
                "open_top": True,
            }
        )
        return result


BOWL_COLLISION = BowlCollisionSpec()


def add_bowl_collision(
    scene_xml: str,
    *,
    bowl_body_name: str = "bowl",
    spec: BowlCollisionSpec = BOWL_COLLISION,
) -> str:
    root = ET.fromstring(scene_xml)
    body = root.find(f".//body[@name='{bowl_body_name}']")
    if body is None:
        raise RuntimeError(f"Bowl body is missing: {bowl_body_name}")
    friction = f"{spec.sliding_friction:g} 0.02 0.002"
    ET.SubElement(
        body,
        "geom",
        {
            "name": f"{bowl_body_name}_collision_bottom",
            "type": "cylinder",
            "pos": f"0 0 {spec.bottom_half_height_m:.16g}",
            "size": (
                f"{spec.bottom_radius_m:.16g} "
                f"{spec.bottom_half_height_m:.16g}"
            ),
            "friction": friction,
            "rgba": "0 0 0 0",
            "group": "3",
        },
    )
    wall_half_height = spec.wall_height_m / 2.0
    wall_radial_half = spec.wall_radial_thickness_m / 2.0
    for index in range(spec.wall_segments):
        angle = 2.0 * np.pi * index / spec.wall_segments
        center = np.array(
            [
                spec.wall_center_radius_m * np.cos(angle),
                spec.wall_center_radius_m * np.sin(angle),
                wall_half_height,
            ]
        )
        quaternion = np.array(
            [np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)]
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{bowl_body_name}_collision_wall_{index + 1}",
                "type": "box",
                "pos": alignment.vector_text(center),
                "quat": alignment.vector_text(quaternion),
                "size": alignment.vector_text(
                    np.array(
                        [
                            wall_radial_half,
                            spec.wall_tangential_half_length_m,
                            wall_half_height,
                        ]
                    )
                ),
                "friction": friction,
                "rgba": "0 0 0 0",
                "group": "3",
            },
        )
    return ET.tostring(root, encoding="unicode")
