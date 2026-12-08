"""Axisymmetric thermal mesh construction and thermal interface layers."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from typing import Any

import numpy as np

from model.schema import ThermalSettings

from .preprocess import AxisymmetricMesh


@dataclass(frozen=True)
class SideTIMSpec:
    """Thermal interface layer on one core side.

    ``thickness_m`` is measured outward from the existing electromagnetic
    geometry. ``n_layers`` is the minimum number of elements through the layer.
    """

    thickness_m: float
    material: str
    n_layers: int = 1

    def __post_init__(self) -> None:
        _validate_thickness(self.thickness_m, "thickness_m")
        _validate_material(self.material)
        _validate_layer_count(self.n_layers, "n_layers")


@dataclass(frozen=True)
class CornerTIMSpec:
    """Thermal interface layer at the top-right or bottom-right corner.

    A ``None`` thickness inherits from the corresponding side layer. A corner
    is omitted if either resolved thickness is zero.
    """

    material: str
    thickness_r_m: float | None = None
    thickness_z_m: float | None = None
    n_layers_r: int = 1
    n_layers_z: int = 1

    def __post_init__(self) -> None:
        _validate_material(self.material)
        for value, name in (
            (self.thickness_r_m, "thickness_r_m"),
            (self.thickness_z_m, "thickness_z_m"),
        ):
            if value is not None:
                _validate_thickness(value, name)
        _validate_layer_count(self.n_layers_r, "n_layers_r")
        _validate_layer_count(self.n_layers_z, "n_layers_z")


@dataclass
class ThermalMesh:
    """Triangular r-z mesh and domain/boundary labels for heat conduction."""

    points: np.ndarray
    triangles: np.ndarray
    element_domains: np.ndarray
    domains: dict[str, np.ndarray]
    boundary_edges: dict[str, np.ndarray]
    interface_edges: dict[str, np.ndarray]
    domain_materials: dict[str, str]
    em_element_count: int
    em_fingerprint: str
    geometry: dict[str, Any]
    _fingerprint: str = field(default="", repr=False)

    @property
    def nodes(self) -> np.ndarray:
        return self.points

    @property
    def elements(self) -> np.ndarray:
        return self.triangles

    @property
    def fingerprint(self) -> str:
        if not self._fingerprint:
            digest = sha256()
            digest.update(np.ascontiguousarray(self.points).view(np.uint8))
            digest.update(np.ascontiguousarray(self.triangles).view(np.uint8))
            digest.update("\0".join(self.element_domains.tolist()).encode())
            self._fingerprint = digest.hexdigest()
        return self._fingerprint


def _validate_material(material: str) -> None:
    if not isinstance(material, str) or not material.strip():
        raise ValueError("thermal interface material must be a non-empty name")


def _validate_thickness(value: float, name: str) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_layer_count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _domain_labels(mesh: AxisymmetricMesh) -> np.ndarray:
    labels = np.full(len(mesh.triangles), "", dtype=object)
    regions = np.asarray(mesh.regions)
    core_elements = mesh.core_domains()
    for domain, elements in core_elements.items():
        labels[np.asarray(elements, dtype=int)] = domain

    for domain, elements in (mesh.conductor_regions or {}).items():
        selected = np.asarray(elements, dtype=int)
        if np.any(labels[selected] != ""):
            raise ValueError(f"thermal domain selection overlaps at {domain!r}")
        labels[selected] = domain

    geometry = mesh.geometry
    centers = np.asarray(geometry.get("p_air_gap_center", []), dtype=float).reshape(-1, 2)
    widths = geometry.get("widths_air_gap", [0.0] * len(centers))
    lengths = geometry.get("lengths_air_gap", [0.0] * len(centers))
    centroids = mesh.points[mesh.triangles].mean(axis=1)
    outer = np.asarray(geometry.get("p_outer", []), dtype=float)
    window = np.asarray(geometry.get("p_ww", []), dtype=float)
    if len(outer) and len(window):
        radial_min = float(outer[:, 0].min())
        window_r_min = float(window[:, 0].min())
        for index, (center, width, length) in enumerate(zip(centers, widths, lengths)):
            radial_low = (
                radial_min if float(width) <= 0.0
                else float(center[0]) - float(width) / 2.0
            )
            radial_high = (
                window_r_min if float(width) <= 0.0
                else float(center[0]) + float(width) / 2.0
            )
            selected = (
                (regions == "air")
                & (np.abs(centroids[:, 1] - float(center[1])) <= float(length) / 2.0)
                & (centroids[:, 0] >= radial_low)
                & (centroids[:, 0] <= radial_high)
            )
            labels[selected] = f"air_gap:{index}"

    remaining = labels == ""
    bobbin = geometry.get("p_bobbin_corners", [])
    if bobbin:
        corners = np.asarray(bobbin, dtype=float)
        r0, z0 = corners.min(axis=0)
        r1, z1 = corners.max(axis=0)
        selected = (
            remaining & (regions == "air")
            & (centroids[:, 0] >= r0) & (centroids[:, 0] <= r1)
            & (centroids[:, 1] >= z0) & (centroids[:, 1] <= z1)
        )
        if not np.any(selected):
            raise ValueError("bobbin geometry contains no electromagnetic mesh elements")
        labels[selected] = "bobbin"
        remaining = labels == ""
    labels[remaining & (regions == "air")] = "window"
    labels[remaining & (regions == "winding")] = "winding"
    if np.any(labels == ""):
        raise ValueError("could not assign every electromagnetic element to a thermal domain")
    return labels


def _boundary_edges(triangles: np.ndarray) -> np.ndarray:
    local_edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]),
        axis=0,
    )
    sorted_edges = np.sort(local_edges, axis=1)
    unique, counts = np.unique(sorted_edges, axis=0, return_counts=True)
    return unique[counts == 1]


def _levels(start: float, thickness: float, count: int) -> np.ndarray:
    if thickness == 0:
        return np.asarray([start], dtype=float)
    return np.linspace(start, start + thickness, count + 1)


def _merge_levels(*levels: np.ndarray, lower: float, upper: float) -> np.ndarray:
    selected = np.concatenate(levels)
    selected = selected[(selected >= lower - 1e-12) & (selected <= upper + 1e-12)]
    selected = np.clip(selected, lower, upper)
    return np.unique(np.round(selected, 14))


def _make_em_domains(mesh: AxisymmetricMesh) -> tuple[np.ndarray, dict[str, str]]:
    labels = _domain_labels(mesh)
    materials = {str(domain): str(domain) for domain in np.unique(labels)}
    return labels, materials


def build_thermal_mesh(
    mesh: AxisymmetricMesh,
    *,
    settings: ThermalSettings | None = None,
    top: SideTIMSpec | None = None,
    right: SideTIMSpec | None = None,
    bottom: SideTIMSpec | None = None,
    top_right: CornerTIMSpec | None = None,
    bottom_right: CornerTIMSpec | None = None,
) -> ThermalMesh:
    """Extend an EM mesh with conforming, thermal-only TIM domains.

    Existing electromagnetic nodes and triangles retain their exact order at
    the start of the resulting mesh. The thermal layers are structured and
    conforming at their shared interfaces. The entire meridian plane is
    revolved as an axisymmetric geometry.
    """
    if settings is not None:
        if not isinstance(settings, ThermalSettings):
            raise TypeError("settings must be a model.ThermalSettings instance")
        configured: dict[str, SideTIMSpec | CornerTIMSpec] = {}
        for name, spec in settings.interfaces.items():
            configured[name] = (
                SideTIMSpec(**spec)
                if name in {"top", "right", "bottom"}
                else CornerTIMSpec(**spec)
            )
        explicit = {
            "top": top, "right": right, "bottom": bottom,
            "top_right": top_right, "bottom_right": bottom_right,
        }
        duplicates = set(configured).intersection(
            name for name, spec in explicit.items() if spec is not None
        )
        if duplicates:
            raise ValueError(f"thermal interfaces specified twice: {sorted(duplicates)}")
        top = configured.get("top", top)
        right = configured.get("right", right)
        bottom = configured.get("bottom", bottom)
        top_right = configured.get("top_right", top_right)
        bottom_right = configured.get("bottom_right", bottom_right)
    side_specs = {"top": top, "right": right, "bottom": bottom}
    for name, spec in side_specs.items():
        if spec is not None and not isinstance(spec, SideTIMSpec):
            raise TypeError(f"{name} must be a SideTIMSpec")
    corner_specs = {"top_right": top_right, "bottom_right": bottom_right}
    for name, spec in corner_specs.items():
        if spec is not None and not isinstance(spec, CornerTIMSpec):
            raise TypeError(f"{name} must be a CornerTIMSpec")

    outer_points = np.asarray(mesh.geometry["p_outer"], dtype=float)
    r_min = float(outer_points[:, 0].min())
    r_max = float(outer_points[:, 0].max())
    z_min, z_max = float(outer_points[:, 1].min()), float(outer_points[:, 1].max())
    tolerance = max(1e-12, (r_max - r_min) * 1e-10, (z_max - z_min) * 1e-10)

    em_boundary = _boundary_edges(mesh.triangles)

    def line_values(axis: int, coordinate: float) -> np.ndarray:
        edge_nodes = np.unique(em_boundary)
        selected = edge_nodes[np.isclose(mesh.points[edge_nodes, axis], coordinate, atol=tolerance)]
        return np.unique(mesh.points[selected, 1 - axis])

    r_top = line_values(1, z_max)
    r_bottom = line_values(1, z_min)
    z_right = line_values(0, r_max)
    if min(len(r_top), len(r_bottom), len(z_right)) < 2:
        raise ValueError("electromagnetic mesh must have top, right, and bottom boundary nodes")

    thicknesses = {
        side: (0.0 if spec is None else float(spec.thickness_m))
        for side, spec in side_specs.items()
    }

    def resolve_corner(
        spec: CornerTIMSpec | None, side_r: str, side_z: str,
    ) -> tuple[float, float, int, int] | None:
        if spec is None:
            return None
        thickness_r = (
            thicknesses[side_r] if spec.thickness_r_m is None
            else float(spec.thickness_r_m)
        )
        thickness_z = (
            thicknesses[side_z] if spec.thickness_z_m is None
            else float(spec.thickness_z_m)
        )
        if thickness_r == 0.0 or thickness_z == 0.0:
            return None
        shared_with_z_side = thicknesses[side_z] > 0 and min(
            thickness_z, thicknesses[side_z],
        ) > 0
        shared_with_r_side = thicknesses[side_r] > 0 and min(
            thickness_r, thicknesses[side_r],
        ) > 0
        if not (shared_with_z_side or shared_with_r_side):
            raise ValueError(
                "an active TIM corner must share a positive-length edge with an active side layer"
            )
        return thickness_r, thickness_z, spec.n_layers_r, spec.n_layers_z

    corners = {
        "top_right": resolve_corner(top_right, "right", "top"),
        "bottom_right": resolve_corner(bottom_right, "right", "bottom"),
    }

    top_z = np.asarray([z_max])
    bottom_z = np.asarray([z_min])
    right_r = np.asarray([r_max])
    if top is not None and top.thickness_m > 0:
        top_parts = [_levels(z_max, top.thickness_m, top.n_layers)]
        corner = corners["top_right"]
        if corner is not None:
            top_parts.append(_levels(z_max, corner[1], corner[3]))
        top_z = _merge_levels(
            *top_parts, lower=z_max, upper=z_max + top.thickness_m,
        )
    if bottom is not None and bottom.thickness_m > 0:
        bottom_parts = [_levels(z_min - bottom.thickness_m, bottom.thickness_m, bottom.n_layers)]
        corner = corners["bottom_right"]
        if corner is not None:
            bottom_parts.append(
                _levels(z_min - corner[1], corner[1], corner[3]),
            )
        bottom_z = _merge_levels(
            *bottom_parts, lower=z_min - bottom.thickness_m, upper=z_min,
        )
    if right is not None and right.thickness_m > 0:
        right_parts = [_levels(r_max, right.thickness_m, right.n_layers)]
        for name in ("top_right", "bottom_right"):
            corner = corners[name]
            if corner is not None:
                right_parts.append(_levels(r_max, corner[0], corner[2]))
        right_r = _merge_levels(
            *right_parts, lower=r_max, upper=r_max + right.thickness_m,
        )

    def corner_levels(name: str) -> tuple[np.ndarray, np.ndarray] | None:
        resolved = corners[name]
        if resolved is None:
            return None
        thickness_r, thickness_z, count_r, count_z = resolved
        x_parts = [_levels(r_max, thickness_r, count_r)]
        y_parts = [_levels(z_max, thickness_z, count_z)] if name == "top_right" else [
            _levels(z_min - thickness_z, thickness_z, count_z)
        ]
        if right_r.size > 1:
            x_parts.append(right_r)
        if name == "top_right" and top_z.size > 1:
            y_parts.append(top_z)
        if name == "bottom_right" and bottom_z.size > 1:
            y_parts.append(bottom_z)
        x_upper = r_max + thickness_r
        y_lower, y_upper = (
            (z_max, z_max + thickness_z)
            if name == "top_right"
            else (z_min - thickness_z, z_min)
        )
        return (
            _merge_levels(*x_parts, lower=r_max, upper=x_upper),
            _merge_levels(*y_parts, lower=y_lower, upper=y_upper),
        )

    points = [np.asarray(point, dtype=float) for point in mesh.points]
    triangles = [np.asarray(triangle, dtype=int) for triangle in mesh.triangles]
    em_domains, domain_materials = _make_em_domains(mesh)
    element_domains = list(em_domains)
    point_lookup = {
        (round(float(point[0]), 14), round(float(point[1]), 14)): index
        for index, point in enumerate(points)
    }

    def node_index(r: float, z: float) -> int:
        key = (round(float(r), 14), round(float(z), 14))
        existing = point_lookup.get(key)
        if existing is not None:
            return existing
        index = len(points)
        points.append(np.asarray([r, z], dtype=float))
        point_lookup[key] = index
        return index

    def add_grid(domain: str, radial: np.ndarray, axial: np.ndarray) -> None:
        if len(radial) < 2 or len(axial) < 2:
            raise ValueError(f"thermal layer {domain!r} has a degenerate grid")
        grid = np.asarray([
            [node_index(float(r), float(z)) for r in radial]
            for z in axial
        ])
        for iz in range(len(axial) - 1):
            for ir in range(len(radial) - 1):
                ll, lr = grid[iz, ir], grid[iz, ir + 1]
                ul, ur = grid[iz + 1, ir], grid[iz + 1, ir + 1]
                triangles.extend(([ll, lr, ur], [ll, ur, ul]))
                element_domains.extend((domain, domain))

    if top is not None and top.thickness_m > 0:
        add_grid("tim:top", r_top, top_z)
        domain_materials["tim:top"] = top.material
    if right is not None and right.thickness_m > 0:
        add_grid("tim:right", right_r, z_right)
        domain_materials["tim:right"] = right.material
    if bottom is not None and bottom.thickness_m > 0:
        add_grid("tim:bottom", r_bottom, bottom_z)
        domain_materials["tim:bottom"] = bottom.material
    for name, spec in corner_specs.items():
        levels = corner_levels(name)
        if spec is not None and levels is not None:
            add_grid(f"tim:{name}", *levels)
            domain_materials[f"tim:{name}"] = spec.material

    point_array = np.asarray(points, dtype=float)
    triangle_array = np.asarray(triangles, dtype=int)
    element_domain_array = np.asarray(element_domains, dtype=object)
    domain_map = {
        str(domain): np.flatnonzero(element_domain_array == domain)
        for domain in np.unique(element_domain_array)
    }

    edge_boundary, edge_owners = _boundary_edges_with_owners(
        triangle_array, element_domain_array,
    )
    boundary_edges: dict[str, list[np.ndarray]] = {}
    for edge, owner in zip(edge_boundary, edge_owners):
        coordinates = point_array[edge]
        if np.all(np.isclose(coordinates[:, 0], 0.0, atol=tolerance)):
            label = "axis"
        elif str(owner).startswith("tim:"):
            label = str(owner)
        elif np.all(np.isclose(coordinates[:, 1], z_max, atol=tolerance)):
            label = "top"
        elif np.all(np.isclose(coordinates[:, 0], r_max, atol=tolerance)):
            label = "right"
        elif np.all(np.isclose(coordinates[:, 1], z_min, atol=tolerance)):
            label = "bottom"
        else:
            raise ValueError(
                f"could not classify external thermal boundary edge for {owner!r}"
            )
        boundary_edges.setdefault(label, []).append(edge)

    interface_groups: dict[str, list[np.ndarray]] = {}
    all_edges = np.concatenate(
        (triangle_array[:, [0, 1]], triangle_array[:, [1, 2]], triangle_array[:, [2, 0]]),
        axis=0,
    )
    edge_element = np.tile(np.arange(len(triangle_array)), 3)
    sorted_edges = np.sort(all_edges, axis=1)
    unique_edges, inverse, counts = np.unique(
        sorted_edges, axis=0, return_inverse=True, return_counts=True,
    )
    edge_groups: list[list[int]] = [[] for _ in range(len(unique_edges))]
    for edge_id, element_id in zip(inverse, edge_element):
        edge_groups[int(edge_id)].append(int(element_id))
    for edge_id in np.flatnonzero(counts == 2):
        first_element, second_element = edge_groups[int(edge_id)]
        first_domain = str(element_domain_array[first_element])
        second_domain = str(element_domain_array[second_element])
        if first_domain != second_domain:
            label = "|".join(sorted((first_domain, second_domain)))
            interface_groups.setdefault(label, []).append(unique_edges[edge_id])

    return ThermalMesh(
        points=point_array,
        triangles=triangle_array,
        element_domains=element_domain_array,
        domains=domain_map,
        boundary_edges={
            name: np.asarray(edges, dtype=int).reshape(-1, 2)
            for name, edges in boundary_edges.items()
        },
        interface_edges={
            name: np.asarray(edges, dtype=int).reshape(-1, 2)
            for name, edges in interface_groups.items()
        },
        domain_materials=domain_materials,
        em_element_count=len(mesh.triangles),
        em_fingerprint=mesh.fingerprint,
        geometry=mesh.geometry,
    )


def _boundary_edges_with_owners(
    triangles: np.ndarray,
    domains: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]),
        axis=0,
    )
    owners = np.tile(np.arange(len(triangles)), 3)
    edges = np.sort(edges, axis=1)
    unique, first, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    selected = counts == 1
    return unique[selected], domains[owners[first[selected]]]
