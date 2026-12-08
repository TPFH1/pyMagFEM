"""Composable volumetric heat-source distributions for thermal meshes."""
from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from .losses import LossDensities, element_volumes
from .thermal_mesh import ThermalMesh


@dataclass(frozen=True)
class HeatSourceContribution:
    """A named heat-density contribution retained for power accounting."""

    name: str
    density_w_per_m3: np.ndarray
    total_w: float


class HeatSource:
    """Composable volumetric heat source on one thermal mesh.

    Densities are in W/m^3 and may be supplied on the complete thermal mesh
    or on the electromagnetic prefix retained by :func:`build_thermal_mesh`.
    Contributions add by default; ``replace=True`` replaces selected domains.
    """

    def __init__(self, mesh: ThermalMesh) -> None:
        self.mesh = mesh
        self.density_w_per_m3 = np.zeros(len(mesh.triangles), dtype=float)
        self.contributions: list[HeatSourceContribution] = []

    def copy(self) -> HeatSource:
        """Copy the heat-source densities without copying the mesh."""
        result = HeatSource(self.mesh)
        result.density_w_per_m3 = self.density_w_per_m3.copy()
        result.contributions = list(self.contributions)
        return result

    def add_uniform_exchange(
        self, domain: str, *, outward_w: float, name: str | None = None,
    ) -> HeatSource:
        """Add a signed outward heat exchange, uniformly distributed over a domain."""
        if not np.isfinite(outward_w):
            raise ValueError("outward_w must be finite")
        elements = self._domain_elements((domain,))
        volume = float(np.sum(element_volumes(self.mesh)[elements]))
        if volume <= 0.0:
            raise ValueError(f"thermal domain {domain!r} has no positive volume")
        values = np.zeros(len(self.mesh.triangles), dtype=float)
        values[elements] = -float(outward_w) / volume
        return self._add(
            values, (domain,), name=name or f"exchange:{domain}",
            warn_negative=False,
        )

    def add_uniform(
        self,
        domain: str,
        *,
        total_w: float | None = None,
        density_w_per_m3: float | None = None,
        replace: bool = False,
        name: str | None = None,
    ) -> HeatSource:
        """Add a spatially uniform density or a total power to a domain."""
        if (total_w is None) == (density_w_per_m3 is None):
            raise ValueError("specify exactly one of total_w or density_w_per_m3")
        elements = self._domain_elements((domain,))
        if total_w is not None:
            if not np.isfinite(total_w):
                raise ValueError("total_w must be finite")
            volumes = element_volumes(self.mesh)
            volume = float(np.sum(volumes[elements]))
            if volume <= 0.0:
                raise ValueError(f"thermal domain {domain!r} has no positive volume")
            density = float(total_w) / volume
        else:
            if density_w_per_m3 is None or not np.isfinite(density_w_per_m3):
                raise ValueError("density_w_per_m3 must be finite")
            density = float(density_w_per_m3)
        values = np.zeros(len(self.mesh.triangles), dtype=float)
        values[elements] = density
        return self._add(values, (domain,), replace=replace, name=name or f"uniform:{domain}")

    def add_element_density(
        self,
        density_w_per_m3: np.ndarray,
        *,
        domains: Iterable[str] | None = None,
        weight: float = 1.0,
        replace: bool = False,
        name: str = "element_density",
    ) -> HeatSource:
        """Add a density array, optionally restricted to named domains."""
        if not np.isfinite(weight):
            raise ValueError("weight must be finite")
        values = self._expand_density(density_w_per_m3) * float(weight)
        selected_domains = tuple(self.mesh.domains) if domains is None else tuple(domains)
        elements = self._domain_elements(selected_domains)
        mask = np.zeros(len(self.mesh.triangles), dtype=bool)
        mask[elements] = True
        values[~mask] = 0.0
        return self._add(values, selected_domains, replace=replace, name=name)

    def add_loss_densities(
        self,
        densities: LossDensities | np.ndarray,
        *,
        components: Iterable[str] = ("electrical", "magnetic"),
        domains: Iterable[str] | None = None,
        weight: float = 1.0,
        replace: bool = False,
        name: str = "loss_densities",
    ) -> HeatSource:
        """Add selected components from a pyMagFEM loss-density result."""
        if isinstance(densities, LossDensities):
            self._validate_loss_mesh(densities)
            selected = tuple(components)
            unknown = set(selected) - {"electrical", "magnetic"}
            if unknown:
                raise ValueError(f"unknown loss-density components: {sorted(unknown)}")
            source = np.zeros_like(densities.total, dtype=float)
            for component in selected:
                source += np.asarray(getattr(densities, component), dtype=float)
        else:
            source = np.asarray(densities, dtype=float)
        return self.add_element_density(
            source, domains=domains, weight=weight, replace=replace, name=name,
        )

    def add_distributed(
        self,
        domain: str,
        total_w: float,
        shape: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | LossDensities,
        *,
        replace: bool = False,
        name: str | None = None,
    ) -> HeatSource:
        """Scale a local shape so its integral over ``domain`` equals ``total_w``."""
        if not np.isfinite(total_w):
            raise ValueError("total_w must be finite")
        elements = self._domain_elements((domain,))
        if isinstance(shape, LossDensities):
            self._validate_loss_mesh(shape)
            shape_values = self._expand_density(np.asarray(shape.total, dtype=float))
        elif callable(shape):
            centroids = self.mesh.points[self.mesh.triangles[elements]].mean(axis=1)
            shape_values = np.asarray(shape(centroids[:, 0], centroids[:, 1]), dtype=float)
            if shape_values.shape != (len(elements),):
                raise ValueError("shape function must return one value per selected element")
            local = np.zeros(len(self.mesh.triangles), dtype=float)
            local[elements] = shape_values
            shape_values = local
        else:
            shape_values = self._expand_density(np.asarray(shape, dtype=float))
        volumes = element_volumes(self.mesh)
        integral = float(np.dot(shape_values[elements], volumes[elements]))
        if not np.isfinite(integral) or abs(integral) <= np.finfo(float).eps:
            raise ValueError(f"shape for thermal domain {domain!r} has zero or invalid integral")
        local = np.zeros(len(self.mesh.triangles), dtype=float)
        local[elements] = shape_values[elements] * (float(total_w) / integral)
        return self._add(
            local, (domain,), replace=replace, name=name or f"distributed:{domain}",
        )

    def add_function(
        self,
        domain: str,
        function: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        total_w: float | None = None,
        replace: bool = False,
        name: str | None = None,
    ) -> HeatSource:
        """Add an analytic density function, optionally scaled to a target power."""
        elements = self._domain_elements((domain,))
        centroids = self.mesh.points[self.mesh.triangles[elements]].mean(axis=1)
        local_density = np.asarray(function(centroids[:, 0], centroids[:, 1]), dtype=float)
        if local_density.shape != (len(elements),) or not np.all(np.isfinite(local_density)):
            raise ValueError("heat-source function must return finite values per selected element")
        values = np.zeros(len(self.mesh.triangles), dtype=float)
        values[elements] = local_density
        if total_w is not None:
            if not np.isfinite(total_w):
                raise ValueError("total_w must be finite")
            volumes = element_volumes(self.mesh)
            integral = float(np.dot(values[elements], volumes[elements]))
            if abs(integral) <= np.finfo(float).eps:
                raise ValueError(f"heat-source function for {domain!r} has zero integral")
            values[elements] *= float(total_w) / integral
        return self._add(
            values, (domain,), replace=replace, name=name or f"function:{domain}",
        )

    def totals_w(self) -> dict[str, float]:
        """Return integrated heat power by thermal domain."""
        volumes = element_volumes(self.mesh)
        return {
            domain: float(np.dot(volumes[elements], self.density_w_per_m3[elements]))
            for domain, elements in self.mesh.domains.items()
        }

    def total_w(self) -> float:
        """Return the integrated total heat input in watts."""
        return float(np.dot(element_volumes(self.mesh), self.density_w_per_m3))

    def _domain_elements(self, domains: Iterable[str]) -> np.ndarray:
        selected = tuple(domains)
        unknown = set(selected) - set(self.mesh.domains)
        if unknown:
            raise ValueError(f"unknown thermal domains: {sorted(unknown)}")
        if not selected:
            raise ValueError("at least one thermal domain must be selected")
        elements = np.concatenate([self.mesh.domains[name] for name in selected])
        if len(elements) == 0:
            raise ValueError(f"selected thermal domains are empty: {selected}")
        return elements

    def _expand_density(self, density: np.ndarray) -> np.ndarray:
        values = np.asarray(density, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("heat density must contain only finite values")
        if values.shape == (len(self.mesh.triangles),):
            return values.copy()
        if values.shape == (self.mesh.em_element_count,):
            expanded = np.zeros(len(self.mesh.triangles), dtype=float)
            expanded[:self.mesh.em_element_count] = values
            return expanded
        raise ValueError(
            "heat density must contain one value per thermal element or EM element"
        )

    def _add(
        self,
        values: np.ndarray,
        domains: Iterable[str],
        *,
        replace: bool = False,
        name: str,
        warn_negative: bool = True,
    ) -> HeatSource:
        if not np.all(np.isfinite(values)):
            raise ValueError("heat density must contain only finite values")
        if warn_negative and np.any(values < 0):
            warnings.warn(
                "heat source contains negative density values",
                RuntimeWarning,
                stacklevel=2,
            )
        selected = tuple(domains)
        elements = self._domain_elements(selected)
        if replace:
            self.density_w_per_m3[elements] = 0.0
        self.density_w_per_m3 += values
        volumes = element_volumes(self.mesh)
        self.contributions.append(
            HeatSourceContribution(
                name=name,
                density_w_per_m3=values.copy(),
                total_w=float(np.dot(volumes, values)),
            )
        )
        return self

    def _validate_loss_mesh(self, densities: LossDensities) -> None:
        if (
            densities.mesh_fingerprint is not None
            and densities.mesh_fingerprint != self.mesh.em_fingerprint
        ):
            raise ValueError("loss densities and thermal mesh use different EM meshes")
