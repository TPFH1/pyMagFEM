"""Steady axisymmetric heat-conduction solver."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from model import FEMModel
from model.schema import ThermalSettings

from .losses import element_volumes
from .thermal_mesh import ThermalMesh
from .thermal_sources import HeatSource


@dataclass(frozen=True)
class ThermalMaterial:
    """Thermal conductivity tensor in W/(m K), aligned to (r, z)."""

    k_r_w_per_m_k: float
    k_z_w_per_m_k: float | None = None

    def __post_init__(self) -> None:
        kz = self.k_r_w_per_m_k if self.k_z_w_per_m_k is None else self.k_z_w_per_m_k
        if not isfinite(self.k_r_w_per_m_k) or self.k_r_w_per_m_k <= 0:
            raise ValueError("radial thermal conductivity must be finite and positive")
        if not isfinite(kz) or kz <= 0:
            raise ValueError("axial thermal conductivity must be finite and positive")

    @property
    def k_z(self) -> float:
        return self.k_r_w_per_m_k if self.k_z_w_per_m_k is None else self.k_z_w_per_m_k


@dataclass(frozen=True)
class FixedTemperature:
    """Fixed temperature on a named external boundary, in degrees Celsius."""

    temperature_c: float

    def __post_init__(self) -> None:
        if not isfinite(self.temperature_c):
            raise ValueError("fixed temperature must be finite")


@dataclass(frozen=True)
class Insulated:
    """Zero normal heat flux on a named external boundary."""


BoundaryCondition: TypeAlias = FixedTemperature | Insulated


@dataclass(frozen=True)
class DomainTemperature:
    """Temperature statistics for one material domain."""

    minimum_c: float
    volume_mean_c: float
    maximum_c: float
    hotspot_r_m: float
    hotspot_z_m: float


@dataclass
class ThermalResult:
    """Temperature solution and heat-flow accounting for a thermal mesh."""

    mesh: ThermalMesh
    temperature_c: np.ndarray
    element_temperature_c: np.ndarray
    heat_flux_density_w_per_m2: np.ndarray
    domain_temperatures: dict[str, DomainTemperature]
    boundary_heat_flow_w: dict[str, float]
    heat_input_by_domain_w: dict[str, float]
    total_heat_input_w: float
    energy_balance_residual_w: float
    relative_energy_balance_residual: float

    def report(self) -> dict[str, object]:
        """Return a JSON-serializable summary of temperatures and heat balance."""
        return {
            "mesh": {
                "nodes": len(self.mesh.points),
                "triangles": len(self.mesh.triangles),
                "electromagnetic_triangles": self.mesh.em_element_count,
                "axisymmetric": True,
            },
            "temperature_c": {
                domain: {
                    "minimum": values.minimum_c,
                    "volume_mean": values.volume_mean_c,
                    "maximum": values.maximum_c,
                    "hotspot_r_m": values.hotspot_r_m,
                    "hotspot_z_m": values.hotspot_z_m,
                }
                for domain, values in self.domain_temperatures.items()
            },
            "heat_input_w": {
                "total": self.total_heat_input_w,
                "by_domain": self.heat_input_by_domain_w,
            },
            "boundary_heat_flow_w": self.boundary_heat_flow_w,
            "energy_balance_residual_w": self.energy_balance_residual_w,
            "relative_energy_balance_residual": self.relative_energy_balance_residual,
        }

    def plot_temperature(self, *, ax=None, show_tim: bool = True, length_unit: str = "m"):
        """Plot element temperatures on the meridian plane and return the axes.

        ``length_unit`` selects metres (the default) or millimetres.
        """
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri

        from .plot import _length_scale

        if ax is None:
            _, ax = plt.subplots()
        scale, unit = _length_scale(length_unit)
        triangulation = mtri.Triangulation(
            scale * self.mesh.points[:, 0], scale * self.mesh.points[:, 1], self.mesh.triangles,
        )
        if not show_tim:
            triangulation.set_mask(
                np.asarray([str(domain).startswith("tim:") for domain in self.mesh.element_domains])
            )
        plot = ax.tripcolor(
            triangulation,
            facecolors=self.element_temperature_c,
            shading="flat",
        )
        ax.figure.colorbar(plot, ax=ax, label="Temperature [°C]")
        ax.set_xlabel(f"Radius r [{unit}]")
        ax.set_ylabel(f"Axial position z [{unit}]")
        ax.set_aspect("equal")
        return ax

    def plot_heat_flux_density(self, *, ax=None, show_tim: bool = True, length_unit: str = "m"):
        """Plot element heat-flux magnitude in W/m² with direction arrows."""
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri

        from .plot import _length_scale

        if ax is None:
            _, ax = plt.subplots()
        scale, unit = _length_scale(length_unit)
        triangulation = mtri.Triangulation(
            scale * self.mesh.points[:, 0], scale * self.mesh.points[:, 1], self.mesh.triangles,
        )
        visible = np.ones(len(self.mesh.triangles), dtype=bool)
        if not show_tim:
            visible = np.asarray([
                not str(domain).startswith("tim:") for domain in self.mesh.element_domains
            ])
            triangulation.set_mask(~visible)
        magnitude = np.linalg.norm(self.heat_flux_density_w_per_m2, axis=1)
        plot = ax.tripcolor(triangulation, facecolors=magnitude, shading="flat")
        ax.figure.colorbar(plot, ax=ax, label="Heat-flux density [W/m²]")
        indices = np.flatnonzero(visible & (magnitude > 0))
        if len(indices):
            indices = indices[np.linspace(0, len(indices) - 1, min(len(indices), 200), dtype=int)]
            centroids = self.mesh.points[self.mesh.triangles[indices]].mean(axis=1) * scale
            directions = self.heat_flux_density_w_per_m2[indices] / magnitude[indices, None]
            ax.quiver(
                centroids[:, 0], centroids[:, 1], directions[:, 0], directions[:, 1],
                angles="xy", pivot="mid",
            )
        ax.set_xlabel(f"Radius r [{unit}]")
        ax.set_ylabel(f"Axial position z [{unit}]")
        ax.set_aspect("equal")
        return ax


def _triangle_gradients(mesh: ThermalMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = mesh.points[mesh.triangles]
    r = xy[:, :, 0]
    z = xy[:, :, 1]
    twice_area = (
        (r[:, 1] - r[:, 0]) * (z[:, 2] - z[:, 0])
        - (r[:, 2] - r[:, 0]) * (z[:, 1] - z[:, 0])
    )
    area = np.abs(twice_area) * 0.5
    if np.any(area <= 0):
        raise ValueError("thermal mesh contains a degenerate triangle")
    b = np.column_stack((z[:, 1] - z[:, 2], z[:, 2] - z[:, 0], z[:, 0] - z[:, 1]))
    c = np.column_stack((r[:, 2] - r[:, 1], r[:, 0] - r[:, 2], r[:, 1] - r[:, 0]))
    b /= twice_area[:, None]
    c /= twice_area[:, None]
    return area, b, c


def _assemble_stiffness(
    mesh: ThermalMesh,
    conductivity: Mapping[str, ThermalMaterial],
    domain_materials: Mapping[str, str],
) -> coo_matrix:
    area, b, c = _triangle_gradients(mesh)
    r = mesh.points[mesh.triangles, 0]
    kr = np.empty(len(mesh.triangles), dtype=float)
    kz = np.empty(len(mesh.triangles), dtype=float)
    for domain, elements in mesh.domains.items():
        material_name = domain_materials[domain]
        material = conductivity[material_name]
        kr[elements] = material.k_r_w_per_m_k
        kz[elements] = material.k_z
    radial_jacobian = r.mean(axis=1) * area
    local = radial_jacobian[:, None, None] * (
        kr[:, None, None] * b[:, :, None] * b[:, None, :]
        + kz[:, None, None] * c[:, :, None] * c[:, None, :]
    )
    nodes = mesh.triangles
    rows = np.broadcast_to(nodes[:, :, None], local.shape).ravel()
    cols = np.broadcast_to(nodes[:, None, :], local.shape).ravel()
    return coo_matrix(
        (local.ravel(), (rows, cols)),
        shape=(len(mesh.points), len(mesh.points)),
    ).tocsr()


def _source_vector(mesh: ThermalMesh, density: np.ndarray) -> np.ndarray:
    xy = mesh.points[mesh.triangles]
    radii = xy[:, :, 0]
    areas = np.abs(
        (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1])
        - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
    ) * 0.5
    local = (
        density[:, None] * areas[:, None] / 12.0
        * (radii.sum(axis=1, keepdims=True) + radii)
    )
    result = np.zeros(len(mesh.points), dtype=float)
    np.add.at(result, mesh.triangles.ravel(), local.ravel())
    return result


def _boundary_constraints(
    mesh: ThermalMesh,
    boundary_conditions: Mapping[str, BoundaryCondition],
    precedence: Sequence[str] | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, set[int]]]:
    valid_boundaries = set(mesh.boundary_edges) - {"axis"}
    unknown = set(boundary_conditions) - valid_boundaries
    if unknown:
        raise ValueError(f"unknown thermal boundaries: {sorted(unknown)}")
    missing = valid_boundaries - set(boundary_conditions)
    if missing:
        raise ValueError(f"thermal boundary conditions are required for: {sorted(missing)}")
    if "axis" in boundary_conditions:
        raise ValueError("the r=0 axis is always insulated and cannot be assigned a condition")
    if any(not isinstance(value, (FixedTemperature, Insulated))
           for value in boundary_conditions.values()):
        raise TypeError("boundary conditions must be FixedTemperature or Insulated")

    claims: dict[int, list[tuple[str, float]]] = {}
    boundary_nodes: dict[str, set[int]] = {}
    for boundary, condition in boundary_conditions.items():
        nodes = set(np.asarray(mesh.boundary_edges[boundary], dtype=int).ravel().tolist())
        boundary_nodes[boundary] = nodes
        if isinstance(condition, FixedTemperature):
            for node in nodes:
                claims.setdefault(node, []).append((boundary, condition.temperature_c))

    precedence_order = list(precedence or boundary_conditions)
    if len(set(precedence_order)) != len(precedence_order):
        raise ValueError("boundary_precedence must not contain duplicate names")
    precedence_rank = {name: index for index, name in enumerate(precedence_order)}
    fixed: dict[int, tuple[float, str]] = {}
    for node, entries in claims.items():
        values = [temperature for _, temperature in entries]
        if max(values) - min(values) > 1e-9:
            labels = {boundary for boundary, _ in entries}
            if precedence is None or not labels.issubset(precedence_rank):
                raise ValueError(
                    f"conflicting fixed temperatures at node {node}; "
                    "provide boundary_precedence to resolve them"
                )
        chosen = min(
            entries,
            key=lambda entry: precedence_rank.get(entry[0], len(precedence_rank)),
        )
        fixed[node] = (chosen[1], chosen[0])

    if not fixed:
        raise ValueError("a steady thermal solve requires at least one fixed-temperature boundary")
    fixed_nodes = np.asarray(sorted(fixed), dtype=int)
    fixed_values = np.asarray([fixed[int(node)][0] for node in fixed_nodes], dtype=float)
    # Attribute a shared corner node to one boundary only.
    flow_nodes: dict[str, set[int]] = {name: set() for name in boundary_nodes}
    for node, (_, owner) in fixed.items():
        flow_nodes[owner].add(node)
    return fixed_nodes, fixed_values, flow_nodes


def _domain_statistics(
    mesh: ThermalMesh,
    temperature_c: np.ndarray,
    element_temperature_c: np.ndarray,
) -> dict[str, DomainTemperature]:
    volumes = element_volumes(mesh)
    statistics = {}
    for domain, elements in mesh.domains.items():
        local_temperatures = element_temperature_c[elements]
        local_volumes = volumes[elements]
        if not len(elements) or np.sum(local_volumes) <= 0:
            raise ValueError(f"thermal domain {domain!r} has no positive volume")
        nodes = np.unique(mesh.triangles[elements])
        hottest = int(nodes[np.argmax(temperature_c[nodes])])
        statistics[domain] = DomainTemperature(
            minimum_c=float(np.min(temperature_c[nodes])),
            volume_mean_c=float(np.dot(local_volumes, local_temperatures)
                                / np.sum(local_volumes)),
            maximum_c=float(np.max(temperature_c[nodes])),
            hotspot_r_m=float(mesh.points[hottest, 0]),
            hotspot_z_m=float(mesh.points[hottest, 1]),
        )
    return statistics


def solve_thermal(
    mesh: ThermalMesh,
    *,
    materials: Mapping[str, ThermalMaterial],
    heat_source: HeatSource,
    boundary_conditions: Mapping[str, BoundaryCondition] | None = None,
    domain_materials: Mapping[str, str] | None = None,
    boundary_precedence: Sequence[str] | None = None,
    settings: ThermalSettings | None = None,
) -> ThermalResult:
    """Solve steady axisymmetric conduction with fixed or insulated boundaries.

    Conductivity is specified for every referenced material in W/(m K). A
    scalar isotropic value is represented by setting only the radial value;
    otherwise provide both radial and axial values. No convection or radiation
    is included. The axis at ``r=0`` is always a symmetry boundary.
    """
    if not isinstance(mesh, ThermalMesh):
        raise TypeError("mesh must be a ThermalMesh; call build_thermal_mesh first")
    if not isinstance(heat_source, HeatSource):
        raise TypeError("heat_source must be a HeatSource")
    if heat_source.mesh.fingerprint != mesh.fingerprint:
        raise ValueError("heat source and thermal solver must use the same mesh")
    if settings is not None:
        if not isinstance(settings, ThermalSettings):
            raise TypeError("settings must be a model.ThermalSettings instance")
        if boundary_conditions is None:
            boundary_conditions = {
                name: (
                    FixedTemperature(float(condition["temperature_c"]))
                    if condition["type"] == "fixed_temperature"
                    else Insulated()
                )
                for name, condition in settings.boundary_conditions.items()
            }
        configured_domains = dict(settings.domain_materials)
        configured_domains.update(domain_materials or {})
        domain_materials = configured_domains
        if boundary_precedence is None and settings.boundary_precedence:
            boundary_precedence = settings.boundary_precedence
    if boundary_conditions is None:
        raise ValueError("boundary_conditions or thermal settings must be provided")
    if not materials:
        raise ValueError("at least one thermal material must be specified")
    if any(not isinstance(value, ThermalMaterial) for value in materials.values()):
        raise TypeError("materials values must be ThermalMaterial instances")

    selected_materials = dict(mesh.domain_materials)
    if domain_materials is not None:
        unknown_domains = set(domain_materials) - set(mesh.domains)
        if unknown_domains:
            raise ValueError(f"material mapping contains unknown domains: {sorted(unknown_domains)}")
        selected_materials.update(domain_materials)
    missing_domains = set(mesh.domains) - set(selected_materials)
    if missing_domains:
        raise ValueError(f"thermal materials are required for domains: {sorted(missing_domains)}")
    required_materials = {selected_materials[name] for name in mesh.domains}
    missing_materials = required_materials - set(materials)
    if missing_materials:
        raise ValueError(f"thermal conductivity is required for materials: {sorted(missing_materials)}")

    fixed_nodes, fixed_values, flow_nodes = _boundary_constraints(
        mesh, boundary_conditions, boundary_precedence,
    )
    stiffness = _assemble_stiffness(mesh, materials, selected_materials)
    source = heat_source.density_w_per_m3
    force = _source_vector(mesh, source)
    free_mask = np.ones(len(mesh.points), dtype=bool)
    free_mask[fixed_nodes] = False
    free_nodes = np.flatnonzero(free_mask)
    temperature_c = np.zeros(len(mesh.points), dtype=float)
    temperature_c[fixed_nodes] = fixed_values
    if len(free_nodes):
        reduced_rhs = force[free_nodes] - stiffness[free_nodes][:, fixed_nodes] @ fixed_values
        reduced = stiffness[free_nodes][:, free_nodes]
        temperature_c[free_nodes] = spsolve(reduced, reduced_rhs)
    if not np.all(np.isfinite(temperature_c)):
        raise RuntimeError("thermal solve produced non-finite temperatures")

    reactions_inward = force - stiffness @ temperature_c
    boundary_heat_flow: dict[str, float] = {
        name: 0.0 for name in boundary_conditions
    }
    for boundary, nodes in flow_nodes.items():
        if nodes:
            boundary_heat_flow[boundary] = float(
                2.0 * np.pi * np.sum(reactions_inward[np.asarray(sorted(nodes), dtype=int)])
            )
    volumes = element_volumes(mesh)
    heat_by_domain = {
        domain: float(np.dot(volumes[elements], source[elements]))
        for domain, elements in mesh.domains.items()
    }
    total_heat = float(sum(heat_by_domain.values()))
    total_outward = float(sum(boundary_heat_flow.values()))
    balance_residual = total_outward - total_heat
    relative_residual = abs(balance_residual) / max(
        abs(total_heat), np.finfo(float).tiny,
    )
    element_temperature = temperature_c[mesh.triangles].mean(axis=1)
    _, b, c = _triangle_gradients(mesh)
    nodal_temperatures = temperature_c[mesh.triangles]
    heat_flux = np.column_stack((
        -np.sum(b * nodal_temperatures, axis=1),
        -np.sum(c * nodal_temperatures, axis=1),
    ))
    for domain, elements in mesh.domains.items():
        material = materials[selected_materials[domain]]
        heat_flux[elements, 0] *= material.k_r_w_per_m_k
        heat_flux[elements, 1] *= material.k_z
    return ThermalResult(
        mesh=mesh,
        temperature_c=temperature_c,
        element_temperature_c=element_temperature,
        heat_flux_density_w_per_m2=heat_flux,
        domain_temperatures=_domain_statistics(mesh, temperature_c, element_temperature),
        boundary_heat_flow_w=boundary_heat_flow,
        heat_input_by_domain_w=heat_by_domain,
        total_heat_input_w=total_heat,
        energy_balance_residual_w=balance_residual,
        relative_energy_balance_residual=relative_residual,
    )


def thermal_materials_from_model(model: FEMModel) -> dict[str, ThermalMaterial]:
    """Convert model materials with thermal properties to solver materials."""
    return {
        material.name: ThermalMaterial(
            material.thermal.k_r_w_per_m_k,
            material.thermal.k_z_w_per_m_k,
        )
        for material in model.materials
        if material.thermal is not None
    }
