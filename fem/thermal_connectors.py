"""Lumped connector heat exchange coupled to a thermal FEM solution."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, pi
from numbers import Integral

import numpy as np

from model import FEMModel
from model.schema import ThermalSettings

from .thermal import BoundaryCondition, ThermalMaterial, ThermalResult, solve_thermal
from .thermal_mesh import ThermalMesh
from .thermal_sources import HeatSource
from .preprocess import winding_conductor_domains


@dataclass(frozen=True)
class ThermalConnector:
    """A lumped conductive path from a thermal domain to a temperature reservoir."""

    name: str
    domain: str
    conductance_w_per_k: float
    cold_temperature_c: float

    def __post_init__(self) -> None:
        if not self.name or not self.domain:
            raise ValueError("connector name and domain must be nonempty")
        if not isfinite(self.conductance_w_per_k) or self.conductance_w_per_k <= 0:
            raise ValueError("connector conductance must be finite and positive")
        if not isfinite(self.cold_temperature_c):
            raise ValueError("connector cold temperature must be finite")


@dataclass(frozen=True)
class ConnectorHeatFlow:
    """The actual applied outward heat flow and its assumed and solved temperatures."""

    connector: ThermalConnector
    assumed_hot_temperature_c: float
    solved_hot_temperature_c: float
    outward_w: float


@dataclass
class ConnectorThermalResult:
    """Thermal solution with separate generation and connector-flow accounting."""

    thermal_result: ThermalResult
    connector_flows: tuple[ConnectorHeatFlow, ...]
    generated_heat_w: float
    iterations: int
    max_temperature_difference_k: float

    @property
    def connector_heat_flow_w(self) -> float:
        return sum(flow.outward_w for flow in self.connector_flows)

    @property
    def energy_balance_residual_w(self) -> float:
        return (
            self.generated_heat_w
            - sum(self.thermal_result.boundary_heat_flow_w.values())
            - self.connector_heat_flow_w
        )

    def report(self) -> dict[str, object]:
        """Return JSON-serializable connector flows and thermal heat accounting."""
        return {
            "thermal": self.thermal_result.report(),
            "generated_heat_w": self.generated_heat_w,
            "connector_heat_flow_w": self.connector_heat_flow_w,
            "energy_balance_residual_w": self.energy_balance_residual_w,
            "iterations": self.iterations,
            "max_temperature_difference_k": self.max_temperature_difference_k,
            "connector_flows": [
                {
                    "connector": flow.connector.name,
                    "domain": flow.connector.domain,
                    "resistance_k_per_w": 1.0 / flow.connector.conductance_w_per_k,
                    "cold_c": flow.connector.cold_temperature_c,
                    "assumed_hot_c": flow.assumed_hot_temperature_c,
                    "solved_hot_c": flow.solved_hot_temperature_c,
                    "outward_w": flow.outward_w,
                }
                for flow in self.connector_flows
            ],
        }


def winding_end_connectors(
    model: FEMModel,
    *,
    length_m: float,
    copper_conductivity_w_per_m_k: float,
    cold_temperature_c: float,
) -> tuple[ThermalConnector, ...]:
    """Build two Litz connector links per path from ordered physical placements.

    The path IDs and path-local turn indices describe the model's idealized
    allocation, not necessarily the actual electrical wiring. For a legacy
    single-path winding without turn indices, placement order is used.
    """
    if not isfinite(length_m) or length_m <= 0:
        raise ValueError("connector length_m must be finite and positive")
    if not isfinite(copper_conductivity_w_per_m_k) or copper_conductivity_w_per_m_k <= 0:
        raise ValueError("copper thermal conductivity must be finite and positive")
    if not isfinite(cold_temperature_c):
        raise ValueError("connector cold temperature must be finite")
    definitions = {conductor.name: conductor for conductor in model.conductors}
    if len(definitions) != len(model.conductors):
        raise ValueError("conductor names must be unique")
    domains_by_winding = winding_conductor_domains(model)
    circuits = {circuit.name: circuit for circuit in model.circuits}
    if len(circuits) != len(model.circuits):
        raise ValueError("circuit names must be unique")

    connectors: list[ThermalConnector] = []
    for winding in model.windings:
        paths: dict[int, list[tuple[int, str, str]]] = {
            path: [] for path in range(winding.parallel_paths)
        }
        missing_indices = ["turn_index" not in turn.metadata for turn in winding.turns]
        legacy_single = winding.parallel_paths == 1 and all(missing_indices)
        for index, (turn, domain) in enumerate(zip(
            winding.turns, domains_by_winding[winding.name],
        )):
            path = turn.parallel_path
            if path is None and winding.parallel_paths == 1:
                path = 0
            if path not in paths:
                raise ValueError(f"winding {winding.name!r} has a missing or invalid path ID")
            turn_index = index if legacy_single else turn.metadata.get("turn_index")
            if isinstance(turn_index, bool) or not isinstance(turn_index, Integral) or turn_index < 0:
                raise ValueError(f"winding {winding.name!r} has a missing or invalid turn_index")
            paths[path].append((int(turn_index), domain, turn.conductor or winding.conductor))
        counts = {len(turns) for turns in paths.values()}
        if len(counts) != 1 or 0 in counts:
            raise ValueError(f"winding {winding.name!r} has unequal or empty paths")
        circuit = circuits.get(winding.circuit)
        if circuit is not None and circuit.turns > 0 and next(iter(counts)) != circuit.turns:
            raise ValueError(f"winding {winding.name!r} path counts do not match circuit turns")
        for path, turns in paths.items():
            turns.sort()
            if [item[0] for item in turns] != list(range(len(turns))):
                raise ValueError(f"winding {winding.name!r} path {path} has invalid turn ordering")
            for end, (_, domain, conductor_name) in zip(("first", "last"), (turns[0], turns[-1])):
                conductor = definitions.get(conductor_name)
                if conductor is None:
                    raise ValueError(f"unknown conductor {conductor_name!r}")
                strands = conductor.strands
                diameter = conductor.strand_diameter
                if (
                    conductor.construction != "litz"
                    or isinstance(strands, bool)
                    or not isinstance(strands, Integral)
                    or strands <= 0
                    or diameter is None
                    or not isfinite(diameter)
                    or diameter <= 0
                ):
                    raise ValueError(f"conductor {conductor_name!r} needs valid Litz strand geometry")
                conductance = copper_conductivity_w_per_m_k * strands * pi * (diameter / 2) ** 2 / length_m
                connectors.append(ThermalConnector(
                    name=f"{winding.name}:path_{path}:{end}",
                    domain=domain,
                    conductance_w_per_k=conductance,
                    cold_temperature_c=cold_temperature_c,
                ))
    if not connectors:
        raise ValueError("model has no winding connectors")
    return tuple(connectors)


def solve_thermal_with_connectors(
    mesh: ThermalMesh,
    *,
    materials: Mapping[str, ThermalMaterial],
    heat_source: HeatSource,
    connectors: Sequence[ThermalConnector],
    boundary_conditions: Mapping[str, BoundaryCondition] | None = None,
    domain_materials: Mapping[str, str] | None = None,
    boundary_precedence: Sequence[str] | None = None,
    settings: ThermalSettings | None = None,
    temperature_tolerance_k: float = 1.0,
    max_iterations: int = 100,
    relaxation: float = 0.5,
) -> ConnectorThermalResult:
    """Iterate signed connector flows until each assumed hot temperature agrees.

    The first solve applies zero connector flow. Each link extracts
    ``conductance * (assumed_hot - cold)`` watts uniformly from its domain;
    negative flow adds heat. Damping is reduced if the iteration diverges.
    """
    links = tuple(connectors)
    if not links:
        raise ValueError("at least one thermal connector is required")
    if len({link.name for link in links}) != len(links):
        raise ValueError("connector names must be unique")
    unknown = {link.domain for link in links} - set(mesh.domains)
    if unknown:
        raise ValueError(f"unknown connector thermal domains: {sorted(unknown)}")
    if not isfinite(temperature_tolerance_k) or temperature_tolerance_k <= 0:
        raise ValueError("temperature_tolerance_k must be finite and positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not isfinite(relaxation) or not 0 < relaxation <= 1:
        raise ValueError("relaxation must be finite and in (0, 1]")
    if heat_source.mesh.fingerprint != mesh.fingerprint:
        raise ValueError("heat source and thermal solver must use the same mesh")

    cold = np.array([link.cold_temperature_c for link in links])
    conductance = np.array([link.conductance_w_per_k for link in links])
    assumed = cold.copy()
    previous_error = float("inf")
    previous_assumed = assumed.copy()
    previous_difference = np.zeros(len(links))
    for iteration in range(1, max_iterations + 1):
        applied_flows = conductance * (assumed - cold)
        source = heat_source.copy()
        for link, flow in zip(links, applied_flows):
            source.add_uniform_exchange(link.domain, outward_w=float(flow), name=link.name)
        result = solve_thermal(
            mesh, materials=materials, heat_source=source,
            boundary_conditions=boundary_conditions, domain_materials=domain_materials,
            boundary_precedence=boundary_precedence, settings=settings,
        )
        solved = np.array([
            result.domain_temperatures[link.domain].volume_mean_c for link in links
        ])
        difference = solved - assumed
        error = float(np.max(np.abs(difference)))
        if not np.isfinite(error):
            raise RuntimeError("connector thermal iteration produced a non-finite temperature")
        if error < temperature_tolerance_k:
            return ConnectorThermalResult(
                thermal_result=result,
                connector_flows=tuple(
                    ConnectorHeatFlow(link, float(hot), float(actual), float(flow))
                    for link, hot, actual, flow in zip(links, assumed, solved, applied_flows)
                ),
                generated_heat_w=heat_source.total_w(),
                iterations=iteration,
                max_temperature_difference_k=error,
            )
        if error > previous_error:
            relaxation *= 0.5
            assumed = previous_assumed + relaxation * previous_difference
        else:
            previous_assumed = assumed.copy()
            previous_difference = difference.copy()
            previous_error = error
            assumed = assumed + relaxation * difference
    raise RuntimeError(
        f"connector thermal iteration did not converge after {max_iterations} solves "
        f"(maximum temperature difference {error:.6g} K)"
    )
