---
description: "Use when changing pyMagFEM model construction, meshing, solver, material, post-processing, loss, or reporting behavior."
---

# Backend Guide

This is a navigation map and a summary of important contracts, not a substitute
for reading the relevant implementation and tests. Keep it synchronized when
those contracts or module responsibilities change. User-facing usage belongs
in the [project README](../../README.md).

## Data flow and ownership

- [`pymagfem`](../../pymagfem/__init__.py) exposes the public `fem` and `model`
  namespaces; their `__init__.py` files list exported APIs.
- [`model/chambers.py`](../../model/chambers.py) lays out winding sections and
  shunts. `RadialStack`, `AxialStack`, and `WindowStack` produce layouts whose
  `build_model()` compiles physical placements. [`model/constructor.py`](../../model/constructor.py)
  supplies conductor, insulation, core, gap, and shunt specifications.
- [`model/schema.py`](../../model/schema.py) owns the model representation,
  loading, normalization, validation, and conversion to solver geometry.
  [`model/volumes.py`](../../model/volumes.py) calculates physical core and
  copper volumes from the model without a mesh. Thermal properties and
  optional `ThermalSettings` are versioned schema data.
- [`fem/preprocess.py`](../../fem/preprocess.py) converts the model to an
  axisymmetric Gmsh mesh. It retains physical conductor regions and identifies
  main-core and shunt domains. `winding_conductor_domains()` maps placement
  order to conductor regions and can check the mesh. Mesh sizes are targets,
  not strict edge limits.
- [`fem/simulation.py`](../../fem/simulation.py) is the high-level
  frequency-domain facade and result object. [`fem/solver.py`](../../fem/solver.py)
  implements the magnetostatic solve; [`fem/frequency_solver.py`](../../fem/frequency_solver.py),
  [`fem/nonlinear_solver.py`](../../fem/nonlinear_solver.py), and
  [`fem/voltage_solver.py`](../../fem/voltage_solver.py) provide lower-level
  frequency, nonlinear, and voltage-excitation solvers. The facade's
  `solve_voltage()` iterates current to reach terminal voltage.
- [`fem/materials.py`](../../fem/materials.py), [`fem/constitutive.py`](../../fem/constitutive.py),
  [`fem/litz.py`](../../fem/litz.py), and [`fem/nonlinear.py`](../../fem/nonlinear.py)
  handle material conversion, effective properties, Litz behavior, and measured
  nonlinear material adaptation.
- [`fem/losses.py`](../../fem/losses.py) provides elementwise loss components;
  [`fem/postprocess.py`](../../fem/postprocess.py) computes integrated losses,
  linkages, voltages, powers, and inductance identification.
  [`fem/plot.py`](../../fem/plot.py) and [`fem/report.py`](../../fem/report.py)
  present these results.
- [`fem/thermal_mesh.py`](../../fem/thermal_mesh.py) builds thermal-only
  interface layers; [`fem/thermal_sources.py`](../../fem/thermal_sources.py)
  composes volumetric heat sources; [`fem/thermal.py`](../../fem/thermal.py)
  solves steady axisymmetric conduction and reports temperatures and heat balance.
  [`fem/thermal_connectors.py`](../../fem/thermal_connectors.py) couples signed,
  lumped connector heat flows to domain-mean temperatures by damped iteration.
  It also returns elementwise heat-flux density and plots its magnitude and direction.
  `fem.plot_thermal_scheme()` overlays bobbin and interface domains and explicit
  boundary conditions on the winding layout; thermal plots accept metres or millimetres.

## Contracts to preserve

- Geometry lengths are in metres and frequencies in hertz. Frequency-domain
  loss and power calculations use peak phasors. Material APIs use relative
  permeability; FEM assembly uses absolute permeability. Lossy relative
  permeability uses the negative-imaginary convention.
- Follow the [winding and parallel-path instructions](winding-parallel-paths.instructions.md)
  for physical placements, equal sharing, and branch-model limitations.
  In the frequency-domain facade, solid conductors use total-current
  constraints; Litz bundles are homogenized and use impressed current density
  with effective properties.
- Nonlinear core permeability and conductivity override the static core values
  in the nonlinear solve and loss calculations. Passing no permittivity to
  `material_from_materialdatabase()` gives zero nonlinear conductivity; it
  does not fall back to static core conductivity.
- Loss-density arrays and integrated losses share the same decomposition.
  Integrate densities with axisymmetric element volumes, and preserve
  conductor-specific and Litz effective properties in solve results and
  post-processing. Domain selection for core losses changes integration,
  not the field solution.
- Thermal meshes preserve the electromagnetic element sequence as a prefix,
  so densities from that mesh can be reused directly. Every material
  conductivity and exposed non-axis boundary condition is explicit. Thermal
  conduction currently assumes full axisymmetry and omits convection,
  radiation, transient storage, and temperature-dependent properties.
- Connector heat flow is transport, not electromagnetic generation. Preserve
  the original source and report signed applied connector flow separately from
  net FEM input and boundary reactions. Endpoint mappings follow idealized
  path-local placement ordering, not a validated wiring network. Connector
  reports retain both assumed and solved hot temperatures.
- The optional inner-clearance bobbin is an air-equivalent electromagnetic
  region and a distinct thermal domain. Its conforming boundary is inserted
  before the EM solve; conductor and shunt overlaps are invalid. Assign its
  thermal conductivity explicitly.
- Models without thermal fields remain loadable. Keep thermal interface and
  boundary settings serializable through the model schema round trip; do not
  add design-specific material values or boundary temperatures to generic
  defaults.
- Per-conductor source voltages include resistive and induced contributions;
  terminal voltages combine them under the ideal-sharing model. Inductance
  matrix identification is linear, not an incremental nonlinear calculation.

## Verification

Trace changes through the relevant public facade, backend consumers, and
result/report paths. Use focused tests in [`tests/`](../../tests/) for the
affected contracts, including serialization and older-model loading when the
schema changes. Run affected examples or notebook cells when practical; avoid
committing generated results or unrelated notebook output.
