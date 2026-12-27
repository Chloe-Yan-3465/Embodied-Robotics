from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

try:
    from ..core.scene import alignment
except ImportError:
    from core.scene import alignment


BUTTON_COLORS = ("red", "yellow", "blue", "green")
BUTTON_RGBA = {
    "red": np.array([0.90, 0.08, 0.06, 1.0]),
    "yellow": np.array([0.95, 0.74, 0.04, 1.0]),
    "blue": np.array([0.05, 0.25, 0.90, 1.0]),
    "green": np.array([0.06, 0.68, 0.18, 1.0]),
}


@dataclass(frozen=True)
class ButtonPanelSpec:
    center_xy: tuple[float, float] = (0.02, 0.0)
    row_spacing_m: float = 0.10
    column_spacing_m: float = 0.11
    panel_full_size_xy_m: tuple[float, float] = (0.20, 0.24)
    panel_height_m: float = 0.012
    bezel_radius_m: float = 0.034
    bezel_height_m: float = 0.016
    cap_radius_m: float = 0.026
    cap_height_m: float = 0.024
    cap_mass_kg: float = 0.035
    travel_m: float = 0.010
    spring_stiffness: float = 400.0
    joint_damping: float = 4.0
    activation_threshold_m: float = 0.006
    release_threshold_m: float = 0.0025
    persistent_darkening_factor: float = 0.42

    @property
    def positions_xy(self) -> dict[str, tuple[float, float]]:
        center_x, center_y = self.center_xy
        top_x = center_x - self.row_spacing_m / 2.0
        bottom_x = center_x + self.row_spacing_m / 2.0
        left_y = center_y - self.column_spacing_m / 2.0
        right_y = center_y + self.column_spacing_m / 2.0
        return {
            "red": (top_x, left_y),
            "yellow": (top_x, right_y),
            "blue": (bottom_x, left_y),
            "green": (bottom_x, right_y),
        }

    @property
    def cap_center_height_m(self) -> float:
        return self.panel_height_m + self.cap_height_m / 2.0

    @property
    def cap_top_height_m(self) -> float:
        return self.panel_height_m + self.cap_height_m

    def to_dict(self) -> dict[str, object]:
        return {
            "center_xy": list(self.center_xy),
            "positions_xy": {
                color: list(position)
                for color, position in self.positions_xy.items()
            },
            "layout": [["red", "yellow"], ["blue", "green"]],
            "row_spacing_m": self.row_spacing_m,
            "column_spacing_m": self.column_spacing_m,
            "panel_full_size_xy_m": list(self.panel_full_size_xy_m),
            "panel_height_m": self.panel_height_m,
            "bezel_diameter_m": 2.0 * self.bezel_radius_m,
            "bezel_height_m": self.bezel_height_m,
            "cap_diameter_m": 2.0 * self.cap_radius_m,
            "cap_height_m": self.cap_height_m,
            "cap_mass_kg": self.cap_mass_kg,
            "travel_m": self.travel_m,
            "spring_stiffness": self.spring_stiffness,
            "joint_damping": self.joint_damping,
            "activation_threshold_m": self.activation_threshold_m,
            "release_threshold_m": self.release_threshold_m,
            "persistent_darkening_factor": self.persistent_darkening_factor,
        }


BUTTON_PANEL = ButtonPanelSpec()


def button_joint_name(color: str) -> str:
    return f"button_{color}_slide"


def button_cap_geom_name(color: str) -> str:
    return f"button_{color}_cap"


def add_button_panel(
    scene_xml: str,
    *,
    spec: ButtonPanelSpec = BUTTON_PANEL,
) -> str:
    root = ET.fromstring(scene_xml)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("Benchmark scene has no worldbody")
    panel = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "button_panel",
            "pos": alignment.vector_text(
                np.array([spec.center_xy[0], spec.center_xy[1], alignment.TABLE_TOP_Z])
            ),
        },
    )
    ET.SubElement(
        panel,
        "geom",
        {
            "name": "button_panel_base",
            "type": "box",
            "pos": f"0 0 {spec.panel_height_m / 2.0:.16g}",
            "size": alignment.vector_text(
                np.array(
                    [
                        spec.panel_full_size_xy_m[0] / 2.0,
                        spec.panel_full_size_xy_m[1] / 2.0,
                        spec.panel_height_m / 2.0,
                    ]
                )
            ),
            "rgba": "0.12 0.14 0.17 1",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    for color, world_xy in spec.positions_xy.items():
        local_xy = np.asarray(world_xy) - np.asarray(spec.center_xy)
        ET.SubElement(
            panel,
            "geom",
            {
                "name": f"button_{color}_bezel",
                "type": "cylinder",
                "pos": alignment.vector_text(
                    np.array(
                        [
                            local_xy[0],
                            local_xy[1],
                            spec.panel_height_m + spec.bezel_height_m / 2.0,
                        ]
                    )
                ),
                "size": (
                    f"{spec.bezel_radius_m:.16g} "
                    f"{spec.bezel_height_m / 2.0:.16g}"
                ),
                "rgba": "0.055 0.06 0.07 1",
                "contype": "0",
                "conaffinity": "0",
                "group": "0",
            },
        )
        cap_body = ET.SubElement(
            panel,
            "body",
            {
                "name": f"button_{color}_body",
                "pos": alignment.vector_text(
                    np.array(
                        [
                            local_xy[0],
                            local_xy[1],
                            spec.cap_center_height_m,
                        ]
                    )
                ),
            },
        )
        ET.SubElement(
            cap_body,
            "joint",
            {
                "name": button_joint_name(color),
                "type": "slide",
                "axis": "0 0 1",
                "limited": "true",
                "range": f"{-spec.travel_m:.16g} 0",
                "springref": "0",
                "stiffness": f"{spec.spring_stiffness:.16g}",
                "damping": f"{spec.joint_damping:.16g}",
            },
        )
        ET.SubElement(
            cap_body,
            "geom",
            {
                "name": button_cap_geom_name(color),
                "type": "cylinder",
                "size": (
                    f"{spec.cap_radius_m:.16g} "
                    f"{spec.cap_height_m / 2.0:.16g}"
                ),
                "mass": f"{spec.cap_mass_kg:.16g}",
                "friction": "1.0 0.02 0.002",
                "rgba": alignment.vector_text(BUTTON_RGBA[color]),
                "group": "0",
            },
        )
    return ET.tostring(root, encoding="unicode")
