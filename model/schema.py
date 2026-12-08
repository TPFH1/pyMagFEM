"""Versioned, extensible JSON model schema for FEM simulations.

The public loader accepts both the current schema and the original flat geometry
example.  Normalization keeps the solver-facing geometry representation stable.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from .volumes import ComponentVolumeSummary

SCHEMA_VERSION = 2


def _points(value: Any, name: str) -> list[list[float]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of points")
    result = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise ValueError(f"{name} contains an invalid point")
        result.append([float(point[0]), float(point[1])])
    return result


@dataclass
class Metadata:
    name: str = ""
    description: str = ""
    author: str = ""
    units: str = "m"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Region:
    name: str
    material: str = "air"
    corners: list[list[float]] = field(default_factory=list)
    center: list[float] | None = None
    size: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Geometry:
    coordinate_system: str = "axisymmetric_rz"
    core: Region | None = None
    air_gaps: list[Region] = field(default_factory=list)
    shunts: list[Region] = field(default_factory=list)
    winding_window: Region | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    bobbin: Region | None = None


@dataclass
class Material:
    name: str
    relative_permeability: float = 1.0
    permeability_loss_angle_deg: float = 0.0
    conductivity: float = 0.0
    relative_permittivity: float = 0.0
    permittivity_loss_angle_deg: float = 0.0
    properties: dict[str, Any] = field(default_factory=dict)
    thermal: ThermalProperties | None = None


@dataclass(frozen=True)
class ThermalProperties:
    """Thermal conductivity tensor in W/(m K), aligned to (r, z)."""

    k_r_w_per_m_k: float
    k_z_w_per_m_k: float | None = None

    def __post_init__(self) -> None:
        k_z = self.k_r_w_per_m_k if self.k_z_w_per_m_k is None else self.k_z_w_per_m_k
        if (
            isinstance(self.k_r_w_per_m_k, bool)
            or not isinstance(self.k_r_w_per_m_k, (int, float))
            or not isfinite(self.k_r_w_per_m_k)
            or self.k_r_w_per_m_k <= 0.0
        ):
            raise ValueError("radial thermal conductivity must be finite and positive")
        if (
            isinstance(k_z, bool) or not isinstance(k_z, (int, float))
            or not isfinite(k_z) or k_z <= 0.0
        ):
            raise ValueError("axial thermal conductivity must be finite and positive")


@dataclass
class ThermalSettings:
    """Serializable thermal interface, material assignment, and boundary setup."""

    interfaces: dict[str, dict[str, Any]] = field(default_factory=dict)
    domain_materials: dict[str, str] = field(default_factory=dict)
    boundary_conditions: dict[str, dict[str, Any]] = field(default_factory=dict)
    boundary_precedence: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        allowed_interfaces = {"top", "right", "bottom", "top_right", "bottom_right"}
        unknown_interfaces = set(self.interfaces) - allowed_interfaces
        if unknown_interfaces:
            raise ValueError(f"unknown thermal interfaces: {sorted(unknown_interfaces)}")
        for name, spec in self.interfaces.items():
            if (
                not isinstance(spec, dict)
                or not isinstance(spec.get("material"), str)
                or not spec["material"]
            ):
                raise ValueError(f"thermal interface {name!r} requires a material name")
            required = (
                {"thickness_m"} if name in {"top", "right", "bottom"}
                else set()
            )
            if not required.issubset(spec):
                raise ValueError(
                    f"thermal interface {name!r} requires {sorted(required)}"
                )
            thickness_keys = (
                required if required else {"thickness_r_m", "thickness_z_m"}
            )
            for key in thickness_keys.intersection(spec):
                value = spec[key]
                if key == "thickness_m" and value is None:
                    raise ValueError(f"thermal interface {name!r} requires a thickness_m")
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value < 0.0
                ):
                    raise ValueError(f"thermal interface {name!r} {key} must be non-negative")
            layer_keys = (
                {"n_layers"} if name in {"top", "right", "bottom"}
                else {"n_layers_r", "n_layers_z"}
            )
            for key in layer_keys.intersection(spec):
                if isinstance(spec[key], bool) or not isinstance(spec[key], int) or spec[key] < 1:
                    raise ValueError(f"thermal interface {name!r} {key} must be a positive integer")
        if any(not isinstance(domain, str) or not domain
               or not isinstance(material, str) or not material
               for domain, material in self.domain_materials.items()):
            raise ValueError("thermal domain materials must be non-empty names")
        allowed_boundaries = {
            "top", "right", "bottom", "tim:top", "tim:right", "tim:bottom",
            "tim:top_right", "tim:bottom_right",
        }
        unknown_boundaries = set(self.boundary_conditions) - allowed_boundaries
        if unknown_boundaries:
            raise ValueError(f"unknown thermal boundaries: {sorted(unknown_boundaries)}")
        for boundary, condition in self.boundary_conditions.items():
            if not isinstance(condition, dict):
                raise TypeError(f"boundary condition for {boundary!r} must be a mapping")
            kind = condition.get("type")
            if kind == "fixed_temperature":
                temperature = condition.get("temperature_c")
                if (
                    temperature is None or isinstance(temperature, bool)
                    or not isinstance(temperature, (int, float))
                    or not isfinite(temperature)
                ):
                    raise ValueError(f"boundary {boundary!r} requires a finite temperature_c")
            elif kind != "insulated":
                raise ValueError(
                    f"boundary {boundary!r} type must be 'fixed_temperature' or 'insulated'"
                )
        if (
            len(set(self.boundary_precedence)) != len(self.boundary_precedence)
            or any(not isinstance(name, str) for name in self.boundary_precedence)
        ):
            raise ValueError("thermal boundary_precedence must contain unique boundary names")
        if set(self.boundary_precedence) - allowed_boundaries:
            raise ValueError("thermal boundary_precedence contains an unknown boundary")


@dataclass
class Conductor:
    name: str
    shape: str = "round"
    construction: str = "solid"
    radius: float | None = None
    width: float | None = None
    height: float | None = None
    strands: int | None = None
    strand_diameter: float | None = None
    material: str = "copper"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnPlacement:
    center: list[float]
    conductor: str = "conductor_1"
    circuit: str = "circuit_1"
    current_sign: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    parallel_path: int | None = None
    current_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.parallel_path is not None and (
            isinstance(self.parallel_path, bool)
            or not isinstance(self.parallel_path, int)
            or self.parallel_path < 0
        ):
            raise ValueError("parallel_path must be a non-negative integer")
        if self.current_fraction is not None and (
            isinstance(self.current_fraction, bool)
            or not isfinite(self.current_fraction)
            or not 0.0 < self.current_fraction <= 1.0
        ):
            raise ValueError("current_fraction must be finite and in (0, 1]")


@dataclass
class Winding:
    name: str
    turns: list[TurnPlacement] = field(default_factory=list)
    conductor: str = "conductor_1"
    circuit: str = "circuit_1"
    metadata: dict[str, Any] = field(default_factory=dict)
    parallel_paths: int = 1

    def __post_init__(self) -> None:
        if (isinstance(self.parallel_paths, bool) or not isinstance(self.parallel_paths, int)
                or self.parallel_paths < 1):
            raise ValueError("parallel_paths must be a positive integer")
        if len(self.turns) % self.parallel_paths:
            raise ValueError("physical conductor count must be divisible by parallel_paths")


@dataclass
class Circuit:
    name: str
    turns: int = 0
    current: float = 0.0
    voltage: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Excitation:
    type: str = "current"
    frequency: float = 0.0
    phasor_convention: str = "cosine"
    time: float | None = None
    circuits: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MeshSettings:
    max_size: float | None = None
    algorithm: str = "default"
    order: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverSettings:
    type: str = "axisymmetric_magnetostatic"
    tolerance: float = 1e-10
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputSettings:
    directory: str | None = None
    fields: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FEMModel:
    schema: str = "pyMagBEM"
    version: int = SCHEMA_VERSION
    metadata: Metadata = field(default_factory=Metadata)
    geometry: Geometry = field(default_factory=Geometry)
    materials: list[Material] = field(default_factory=list)
    conductors: list[Conductor] = field(default_factory=list)
    windings: list[Winding] = field(default_factory=list)
    circuits: list[Circuit] = field(default_factory=list)
    excitation: Excitation = field(default_factory=Excitation)
    mesh: MeshSettings = field(default_factory=MeshSettings)
    solver: SolverSettings = field(default_factory=SolverSettings)
    output: OutputSettings = field(default_factory=OutputSettings)
    extensions: dict[str, Any] = field(default_factory=dict)
    thermal: ThermalSettings | None = None
    _legacy: dict[str, Any] = field(default_factory=dict, repr=False)

    def physical_volume_summary(self) -> ComponentVolumeSummary:
        """Return the physical core-material and copper volumes for this model."""
        from .volumes import physical_volume_summary

        return physical_volume_summary(self)

    def legacy_geometry(self) -> dict[str, Any]:
        """Return the normalized flat geometry mapping used by the FEM backend."""
        if self._legacy:
            return dict(self._legacy)
        if self.geometry.core is None or self.geometry.winding_window is None:
            raise ValueError("geometry requires core and winding_window")
        gaps = self.geometry.air_gaps
        conductors = self.conductors
        conductor = conductors[0] if conductors else Conductor("conductor_1")
        radius = conductor.radius or next(
            (item.radius for item in conductors if item.radius is not None), None
        )
        # Kept only as a numeric compatibility field for callers that inspect
        # the flat mapping; rectangular conductors use their per-turn dimensions.
        radius = float(radius or 0.0)
        winding_names = []
        winding_circuits = []
        turn_centers = []
        conductor_signs = []
        conductor_current_fractions = []
        conductor_shapes = []
        conductor_widths = []
        conductor_heights = []
        conductor_radii = []
        conductors_by_name = {item.name: item for item in conductors}
        conductor_parallel_paths = []
        conductor_parallel_path_ids = []
        for winding in self.windings:
            for turn_index, turn in enumerate(winding.turns):
                definition = conductors_by_name.get(
                    turn.conductor or winding.conductor, conductor
                )
                if definition.shape == "rectangular":
                    if definition.width is None or definition.height is None:
                        raise ValueError(
                            f"rectangular conductor {definition.name!r} requires width and height"
                        )
                    conductor_shapes.append("rectangular")
                    conductor_widths.append(float(definition.width))
                    conductor_heights.append(float(definition.height))
                    conductor_radii.append(0.0)
                else:
                    if definition.radius is None:
                        raise ValueError(f"round conductor {definition.name!r} requires radius")
                    conductor_shapes.append("round")
                    conductor_widths.append(0.0)
                    conductor_heights.append(0.0)
                    conductor_radii.append(float(definition.radius))
                turn_centers.append(list(turn.center))
                winding_names.append(winding.name)
                winding_circuits.append(turn.circuit or winding.circuit)
                conductor_signs.append(float(turn.current_sign))
                conductor_current_fractions.append(
                    turn.current_fraction
                    if turn.current_fraction is not None
                    else 1.0 / winding.parallel_paths
                )
                conductor_parallel_paths.append(winding.parallel_paths)
                conductor_parallel_path_ids.append(
                    turn.parallel_path
                    if turn.parallel_path is not None
                    else turn_index % winding.parallel_paths
                )
        return {
            "core_type": self.geometry.core.extra.get("core_type", "Single"),
            "p_outer": self.geometry.core.corners,
            "p_ww": self.geometry.winding_window.corners,
            "p_shunt_corners": [shunt.corners for shunt in self.geometry.shunts],
            "shunt_names": [shunt.name for shunt in self.geometry.shunts],
            "p_bobbin_corners": (
                self.geometry.bobbin.corners if self.geometry.bobbin is not None else []
            ),
            "p_air_gap_center": [g.center for g in gaps if g.center is not None],
            "widths_air_gap": [float((g.size or [0, 0])[0]) for g in gaps],
            "lengths_air_gap": [float((g.size or [0, 0])[1]) for g in gaps],
            "p_cond_center_1": turn_centers,
            "conductor_signs": conductor_signs,
            "conductor_current_fractions": conductor_current_fractions,
            "conductor_parallel_paths": conductor_parallel_paths,
            "conductor_parallel_path_ids": conductor_parallel_path_ids,
            "conductor_windings": winding_names,
            "conductor_circuits": winding_circuits,
            "radius_cond_1": radius,
            "conductor_shapes": conductor_shapes,
            "conductor_widths": conductor_widths,
            "conductor_heights": conductor_heights,
            "conductor_radii": conductor_radii,
        }


def _read(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf-8-sig") as stream:
            source = json.load(stream)
    if not isinstance(source, Mapping):
        raise TypeError("model source must be a path or mapping")
    return dict(source)


def _region(data: Mapping[str, Any], default_name: str, material: str = "air") -> Region:
    return Region(name=str(data.get("name", default_name)), material=str(data.get("material", material)),
                  corners=_points(data.get("corners", data.get("points", [])), default_name)
                  if data.get("corners", data.get("points")) else [],
                  center=[float(x) for x in data["center"]] if data.get("center") is not None else None,
                  size=[float(x) for x in data["size"]] if data.get("size") is not None else None,
                        extra={**dict(data.get("extra", {})),
                                 **{k: v for k, v in data.items() if k not in
                                     {"name", "material", "corners", "points", "center", "size", "extra"}}})


def _from_legacy(data: Mapping[str, Any]) -> FEMModel:
    core = Region("core", "core", _points(data["p_outer"], "p_outer"), extra={"core_type": data.get("core_type", "Single")})
    window = Region("winding_window", "air", _points(data["p_ww"], "p_ww"))
    gaps = [Region(f"air_gap_{i + 1}", "air", center=_points([center], "p_air_gap_center")[0],
                   size=[0.0, float(length)]) for i, (center, length) in
            enumerate(zip(data["p_air_gap_center"], data["lengths_air_gap"]))]
    radius = float(data["radius_cond_1"])
    turns = [TurnPlacement([float(point[0]), float(point[1])]) for point in data["p_cond_center_1"]]
    model = FEMModel(metadata=Metadata(name="legacy model"), geometry=Geometry(core=core, air_gaps=gaps, winding_window=window),
                     conductors=[Conductor("conductor_1", radius=radius)],
                     windings=[Winding("winding_1", turns)], circuits=[Circuit("circuit_1", len(turns))],
                     _legacy=dict(data))
    return model


def normalize(source: str | Path | Mapping[str, Any] | FEMModel) -> FEMModel:
    """Load and normalize a current or legacy model into :class:`FEMModel`."""
    if isinstance(source, FEMModel):
        validate(source)
        return source
    data = _read(source)
    if "schema" not in data and "version" not in data and "p_outer" in data:
        model = _from_legacy(data)
    else:
        version = int(data.get("version", 1))
        if version > SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {version}")
        g = data.get("geometry", {})
        core = _region(g.get("core", {}), "core", "core")
        window = _region(g.get("winding_window", g.get("window", {})), "winding_window")
        core_material = core.material
        gaps = [_region(x, f"air_gap_{i + 1}") for i, x in enumerate(g.get("air_gaps", []))]
        geometry_extra = dict(g.get("extra", {}))
        geometry_extra.update({
            key: value
            for key, value in g.items()
            if key not in {
                "coordinate_system", "core", "air_gaps", "shunts", "winding_window", "window",
                "extra", "bobbin",
            }
        })
        geometry = Geometry(
            g.get("coordinate_system", "axisymmetric_rz"),
            core,
            gaps,
            [
                _region(x, f"shunt_{i + 1}", core_material)
                for i, x in enumerate(g.get("shunts", []))
            ],
            window,
            geometry_extra,
            _region(g["bobbin"], "bobbin") if g.get("bobbin") is not None else None,
        )
        model = FEMModel(schema=str(data.get("schema", "pyMagBEM")), version=version, geometry=geometry)
        model.materials = [
            Material(
                name=str(x["name"]),
                relative_permeability=float(x.get("relative_permeability", 1.0)),
                permeability_loss_angle_deg=float(
                    x.get("permeability_loss_angle_deg", 0.0)
                ),
                conductivity=float(x.get("conductivity", 0.0)),
                relative_permittivity=float(x.get("relative_permittivity", 0.0)),
                permittivity_loss_angle_deg=float(
                    x.get("permittivity_loss_angle_deg", 0.0)
                ),
                properties=dict(x.get("properties", {})),
                thermal=(
                    ThermalProperties(**x["thermal"])
                    if x.get("thermal") is not None
                    else None
                ),
            )
            for x in data.get("materials", [])
        ]
        model.conductors = [Conductor(str(x["name"]), **{k: x[k] for k in ("shape", "construction", "radius", "width", "height", "strands", "strand_diameter", "material") if k in x}, metadata=dict(x.get("metadata", {}))) for x in data.get("conductors", [])]
        model.windings = [
            Winding(
                str(x["name"]),
                [
                    TurnPlacement(
                        list(t["center"]),
                        t.get("conductor", "conductor_1"),
                        t.get("circuit", "circuit_1"),
                        float(t.get("current_sign", 1.0)),
                        dict(t.get("metadata", {})),
                        t.get("parallel_path"),
                        t.get("current_fraction"),
                    )
                    for t in x.get("turns", [])
                ],
                x.get("conductor", "conductor_1"),
                x.get("circuit", "circuit_1"),
                dict(x.get("metadata", {})),
                parallel_paths=x.get("parallel_paths", 1),
            )
            for x in data.get("windings", [])
        ]
        model.circuits = [Circuit(str(x["name"]), int(x.get("turns", 0)), float(x.get("current", 0.0)), x.get("voltage"), dict(x.get("metadata", {}))) for x in data.get("circuits", [])]
        model.metadata = Metadata(**{k: data.get("metadata", {}).get(k, getattr(Metadata(), k)) for k in ("name", "description", "author", "units")}, extra=dict(data.get("metadata", {}).get("extra", {})))
        model.excitation = Excitation(**{k: data.get("excitation", {}).get(k, getattr(Excitation(), k)) for k in ("type", "frequency", "phasor_convention", "time", "circuits")}, metadata=dict(data.get("excitation", {}).get("metadata", {})))
        model.mesh = MeshSettings(**{k: data.get("mesh", {}).get(k, getattr(MeshSettings(), k)) for k in ("max_size", "algorithm", "order")}, metadata=dict(data.get("mesh", {}).get("metadata", {})))
        model.solver = SolverSettings(
            type=data.get("solver", {}).get("type", SolverSettings().type),
            tolerance=float(
                data.get("solver", {}).get("tolerance", SolverSettings().tolerance)
            ),
            metadata=dict(data.get("solver", {}).get("metadata", {})),
        )
        model.output = OutputSettings(**{k: data.get("output", {}).get(k, getattr(OutputSettings(), k)) for k in ("directory", "fields")}, metadata=dict(data.get("output", {}).get("metadata", {})))
        model.extensions = dict(data.get("extensions", {}))
        if data.get("thermal") is not None:
            model.thermal = ThermalSettings(**data["thermal"])
    validate(model)
    return model


def validate(model: FEMModel | Mapping[str, Any]) -> FEMModel:
    """Validate a normalized model and return it."""
    if not isinstance(model, FEMModel):
        model = normalize(model)
    if model.version < 1 or model.version > SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {model.version}")
    if model.excitation.type not in {"current", "voltage"}:
        raise ValueError("excitation.type must be 'current' or 'voltage'")
    if model.excitation.phasor_convention not in {"cosine", "sine"}:
        raise ValueError("excitation.phasor_convention must be 'cosine' or 'sine'")
    if model.excitation.type != "current":
        raise ValueError("only current excitation is supported by the magnetostatic solver")
    if model.geometry.core is None or not model.geometry.core.corners:
        raise ValueError("geometry.core.corners is required")
    if model.geometry.winding_window is None or not model.geometry.winding_window.corners:
        raise ValueError("geometry.winding_window.corners is required")
    core = model.geometry.core
    window = model.geometry.winding_window
    window_bounds = (
        min(point[0] for point in window.corners),
        max(point[0] for point in window.corners),
        min(point[1] for point in window.corners),
        max(point[1] for point in window.corners),
    )
    shunt_bounds = []
    for shunt in model.geometry.shunts:
        if shunt.material != core.material:
            raise ValueError(
                f"magnetic shunt {shunt.name!r} must use the core material "
                f"{core.material!r}"
            )
        if len(shunt.corners) < 4 or any(len(point) < 2 for point in shunt.corners):
            raise ValueError(f"magnetic shunt {shunt.name!r} requires rectangular corners")
        coordinates = [
            (float(point[0]), float(point[1]))
            for point in shunt.corners
        ]
        if not all(isfinite(value) for point in coordinates for value in point):
            raise ValueError(f"magnetic shunt {shunt.name!r} corners must be finite")
        bounds = (
            min(point[0] for point in coordinates),
            max(point[0] for point in coordinates),
            min(point[1] for point in coordinates),
            max(point[1] for point in coordinates),
        )
        if (
            bounds[0] < window_bounds[0]
            or bounds[1] > window_bounds[1]
            or bounds[2] < window_bounds[2]
            or bounds[3] > window_bounds[3]
            or bounds[0] >= bounds[1]
            or bounds[2] >= bounds[3]
        ):
            raise ValueError(f"magnetic shunt {shunt.name!r} must fit inside the winding window")
        for previous in shunt_bounds:
            radial_overlap = min(bounds[1], previous[1]) - max(bounds[0], previous[0])
            axial_overlap = min(bounds[3], previous[3]) - max(bounds[2], previous[2])
            if radial_overlap > 1e-12 and axial_overlap > 1e-12:
                raise ValueError("magnetic shunts must not overlap")
        shunt_bounds.append(bounds)
    bobbin = model.geometry.bobbin
    if bobbin is not None:
        if bobbin.material != "air":
            raise ValueError("bobbin must use air electromagnetic material")
        if len(bobbin.corners) != 4 or any(len(point) != 2 for point in bobbin.corners):
            raise ValueError("bobbin requires four rectangular corners")
        coordinates = [(float(point[0]), float(point[1])) for point in bobbin.corners]
        if not all(isfinite(value) for point in coordinates for value in point):
            raise ValueError("bobbin corners must be finite")
        r0, r1 = min(p[0] for p in coordinates), max(p[0] for p in coordinates)
        z0, z1 = min(p[1] for p in coordinates), max(p[1] for p in coordinates)
        if (
            r0 >= r1 or z0 >= z1
            or set(coordinates) != {(r0, z0), (r0, z1), (r1, z0), (r1, z1)}
            or r0 < window_bounds[0] or r1 > window_bounds[1]
            or z0 < window_bounds[2] or z1 > window_bounds[3]
        ):
            raise ValueError("bobbin must be a rectangle inside the winding window")
        for sr0, sr1, sz0, sz1 in shunt_bounds:
            if min(r1, sr1) - max(r0, sr0) > 1e-12 and min(z1, sz1) - max(z0, sz0) > 1e-12:
                raise ValueError("bobbin must not overlap a magnetic shunt")
        definitions = {conductor.name: conductor for conductor in model.conductors}
        for winding in model.windings:
            for turn in winding.turns:
                name = turn.conductor or winding.conductor
                if name not in definitions:
                    raise ValueError(f"unknown conductor {name!r} in bobbin overlap check")
                conductor = definitions[name]
                r, z = turn.center
                if conductor.shape == "round":
                    if conductor.radius is None:
                        raise ValueError(f"conductor {name!r} requires a radius")
                    dr = max(r0 - r, 0.0, r - r1)
                    dz = max(z0 - z, 0.0, z - z1)
                    overlap = (dr * dr + dz * dz) ** 0.5 < conductor.radius - 1e-12
                elif conductor.shape == "rectangular":
                    if conductor.width is None or conductor.height is None:
                        raise ValueError(f"conductor {name!r} requires width and height")
                    overlap = (
                        min(r1, r + conductor.width / 2) - max(r0, r - conductor.width / 2) > 1e-12
                        and min(z1, z + conductor.height / 2) - max(z0, z - conductor.height / 2) > 1e-12
                    )
                else:
                    raise ValueError(f"unsupported conductor shape: {conductor.shape}")
                if overlap:
                    raise ValueError(f"bobbin overlaps conductor in winding {winding.name!r}")
    if not model.conductors and model.windings:
        raise ValueError("at least one conductor is required for windings")
    circuit_names = {c.name for c in model.circuits}
    if model.excitation.type == "current":
        unknown = set(model.excitation.circuits) - circuit_names
        if unknown:
            raise ValueError(f"excitation references unknown circuits: {sorted(unknown)}")
    for conductor in model.conductors:
        if conductor.shape not in {"round", "rectangular"}:
            raise ValueError(f"unsupported conductor shape: {conductor.shape}")
        if conductor.construction not in {"solid", "litz"}:
            raise ValueError(f"unsupported conductor construction: {conductor.construction}")
        if conductor.shape == "round" and (conductor.radius is None or conductor.radius <= 0):
            raise ValueError(f"conductor {conductor.name} needs a positive radius")
        if conductor.shape == "rectangle" and (conductor.width is None or conductor.height is None or
                                                 conductor.width <= 0 or conductor.height <= 0):
            raise ValueError(f"conductor {conductor.name} needs positive width and height")
        if conductor.construction == "litz" and (conductor.strands is None or conductor.strands < 1):
            raise ValueError(f"litz conductor {conductor.name} needs a positive strand count")
    return model


def load(source: str | Path | Mapping[str, Any]) -> FEMModel:
    """Read, migrate, validate, and normalize a model JSON document."""
    return normalize(source)
