# pyMagFEM

pyMagFEM is a Python toolkit for 2-D axisymmetric electromagnetic
finite-element analysis of inductors and transformers. It supports
magnetostatic and frequency-domain solves, current and voltage excitation,
complex and nonlinear core materials, solid and Litz conductors, loss
calculation, and visualization. Geometry is meshed with Gmsh through pygmsh;
assembly uses NumPy and SciPy.

## Installation

Python 3.10 or newer is required. From the repository root:

```bash
python -m pip install -e .
python -m pip install -e ".[dev]"  # notebooks, plotting and tests
```

The N49 notebook and the measured-material example below require the fitted
`materialdatabase.Data` API (materialdatabase 0.4.0 or newer). PyPI releases
through 0.3.0 do not provide this API. Install an editable local clone of
[upb-lea/materialdatabase](https://github.com/upb-lea/materialdatabase), for
example a sibling checkout, into the same environment:

```bash
python -m pip install -e ../materialdatabase
```

Restart running notebook kernels after installation.

## Quick start

This complete example creates a gapped inductor and solves a current-driven
operating point. Lengths are in metres, frequency in hertz, and current
phasors use peak amplitudes.

```python
import numpy as np
from pymagfem import fem, model

current_a = 4.5
conductor = model.RoundConductor("copper_wire", radius=0.0013, material="copper")
primary = model.WindingDefinition(
    "primary", conductor, turns=14, circuit="primary", current=current_a
)
insulation = model.InsulationSpec(
    c2w_left=0.003, c2w_right=0.00235,
    c2w_top=0.0073, c2w_bottom=0.001, w2w=0.0005,
)
layout = model.RadialStack(
    sections=(model.WindingSection(
        "primary", conductor_count=14, parallel_paths=1, layers=2,
    ),),
    split_ins=0.0005,
).layout(core_area=np.pi * 0.00745**2, windings=(primary,), insulation=insulation)
component = layout.build_model(
    air_gaps=(model.AirGapSpec(
        "center_gap", center_r=0.00745 / 2, center_z=0.0,
        radial_width=0.00745, axial_length=0.0005,
    ),),
)
component.materials = [
    model.Material("core", relative_permeability=1500.0, permeability_loss_angle_deg=5.0),
    model.Material("air"),
    model.Material("copper", conductivity=fem.COPPER_CONDUCTIVITY_AT_20C_S_PER_M),
]
component.excitation.frequency = 500_000.0
component.excitation.circuits = {"primary": current_a}

simulation = fem.FrequencyDomainSimulation(component)
mesh = simulation.create_mesh(
    max_size=0.001, conductor_geometry_size=0.00025,
    conductor_size=0.00025, conductor_max_growth=1.25,
)
result = simulation.solve()
print(result.winding_terminal_voltages())
print(result.loss_summary())  # W
```

The existing top-level `fem` and `model` imports also remain supported. For
complete, runnable workflows, start Jupyter from the repository root with
`python -m jupyter lab`:

- [Minimal inductor](notebooks/example_inductor_minimal.ipynb): geometry,
  meshing, solving, reports, and plots.
- [Inductor](notebooks/example_inductor.ipynb): N49 or custom linear core,
  comparing current- and voltage-driven operation.
- [Transformer](notebooks/example_transformer.ipynb): two-winding analysis.

## Geometry and windings

`RadialStack` orders winding sections inside-to-outside; `AxialStack` orders
them top-to-bottom. Each `WindingDefinition.turns` is the electrical series
turn count **per path**. Each `WindingSection.conductor_count` is the integer
number of physical conductor bundles in that section; `layers` is the number
of radial layers in the section. For a winding with `P` parallel paths, all
sections must use the same `parallel_paths`, and their conductor counts must
sum to `turns * P`. Repeated sections of a winding are supported, and
individual sections need not be divisible by `P`.

The compiler assigns physical bundles round-robin across paths in section
order. Paths carry equal terminal-current fractions; this is not a branch
network or an unequal-current/circulating-current solution. For example, two
series turns and four paths require eight bundles, each carrying one quarter
of the terminal current.

`InsulationSpec` accepts either scalar `w2w` or a symmetric `w2w_matrix` in
metres, ordered by winding definition. Matrix diagonal values specify
same-winding spacing; `WindingDefinition.turn_insulation` can override it.
`h_loc`, `v_loc`, and `layers` control placement inside each section. The
layout provides the resulting chamber and physical window dimensions.

Use `WindowStack` for ordered winding sections and magnetic shunts:

```python
stack = model.WindowStack(
    scheme="axial_top_to_bottom",
    items=(
        model.WindowStackItem(
            model.WindingSection("primary", conductor_count=primary_turns, layers=1),
            spacing_after_m=primary_to_shunt_m,
        ),
        model.WindowStackItem(
            model.MagneticShunt(
                name="shunt_1", height_m=shunt_height_m,
                inner_core_clearance_m=inner_clearance_m,
                outer_core_clearance_m=outer_clearance_m,
            ),
            spacing_after_m=shunt_to_secondary_m,
        ),
        model.WindowStackItem(
            model.WindingSection("secondary", conductor_count=secondary_turns, layers=1),
        ),
    ),
)
layout = stack.layout(core_area=core_area_m2, windings=windings, insulation=insulation)
component = layout.build_model()
```

Shunts are supported in axial stacks. Gaps adjacent to a shunt must be explicit;
adjacent winding gaps can default to the corresponding winding insulation.
The shunt defaults to the main core material. Direct chamber construction is
also available through `initial_chamber`, `split_chamber`, and
`build_chambered_model` for less regular layouts.

For Litz, use `RoundConductor` with `construction="litz"`, `strands`, and the
bare `strand_diameter`, or use `RoundConductor.litz(...)` to calculate one of
bundle diameter, fill factor, strand count, and strand diameter from the other
three. A calculated strand count is rounded to an integer. Strands are
homogenized, not individually meshed. `winding_losses()` sums losses for all
physical bundles; do not divide again by the path count. The older
`winding_copper_losses()` result method is solid-only and rejects Litz.
`fem.analytical_dc_winding_resistances(component)` estimates terminal DC
resistance for windings with Litz strand data.

## Meshing and simulation

`simulation.create_mesh()` and `fem.build_mesh()` accept `max_size`,
`conductor_geometry_size`, `conductor_size`, `conductor_max_growth`, and
`physics_adaptive`. Sizes are target lengths in metres, not strict limits on
triangle edges. `conductor_geometry_size` refines conductor boundaries;
`conductor_size` controls solid-conductor skin-depth refinement.
`conductor_max_growth` limits conductor-interior target sizes relative to the
boundary target without refining the core or air. It must be at least 1;
`None` leaves the default grading.

`simulation.solve()` uses the component's frequency and circuit-current
phasors. `simulation.solve_voltage(voltage_v, winding="primary")` iteratively
adjusts one winding's current to reach the terminal voltage phasor and reuses
the mesh. Both accept `nonlinear_materials`; `solve()` also accepts
`nonlinear_tolerance`. Voltage solving preserves the other circuit currents.

For independent current-driven operating points on an existing mesh:

```python
result = fem.solve_operating_point(
    component, mesh=mesh, frequency_hz=frequency_hz, currents=terminal_phasors,
)
```

This copies the model rather than changing the identification inputs; omitted
circuits have zero current. The lower-level `fem.solve_axisymmetric` provides
magnetostatic field solves. `model.load` and `fem.mesh_from_json` load
serialized models for lower-level workflows.

## Steady thermal conduction

The thermal solver consumes element loss densities in W/m^3 and solves
steady, axisymmetric conduction only. It does not model convection, radiation,
or temperature-dependent properties. Material conductivities and boundary
conditions are explicit; no thermal defaults are applied.

The electromagnetic mesh is unchanged. `build_thermal_mesh()` retains its
original element order, then optionally adds thermal-only interface layers
outside the top, right, and bottom core boundaries. `CornerTIMSpec` adds the
top-right or bottom-right domain; an omitted corner thickness inherits the
corresponding side thickness. Each active layer has a material name and at
least one element through its thickness.

For a full-height inner-clearance bobbin, set
`component.geometry.bobbin = layout.inner_bobbin()` before creating the
electromagnetic mesh. It is an air-equivalent electromagnetic region and a
separate `bobbin` thermal domain; explicitly assign its thermal conductivity.
The rectangle must not overlap conductors or magnetic shunts. Adding it
fragments the electromagnetic mesh, so rerun electromagnetic solves.

```python
thermal_mesh = fem.build_thermal_mesh(
    mesh,
    bottom=fem.SideTIMSpec(
        thickness_m=bottom_tim_thickness_m,
        material="bottom_tim",
        n_layers=2,
    ),
)
heat = fem.HeatSource(thermal_mesh)
heat.add_loss_densities(result.loss_densities())

# Assign every thermal domain to a named material. Replace these mappings and
# conductivity values with the selected design's thermal data.
domain_materials = {
    domain: (
        "ferrite" if domain == "main_core" or domain.startswith("shunt:")
        else "copper" if domain.startswith("conductor_")
        else "bottom_tim" if domain.startswith("tim:")
        else "potting"
    )
    for domain in thermal_mesh.domains
}
boundary_conditions = {
    "top": fem.FixedTemperature(60.0),
    "right": fem.Inulated(),
    "tim:bottom": fem.FixedTemperature(25.0),
}
thermal = fem.solve_thermal(
    thermal_mesh,
    materials={
        "ferrite": fem.ThermalMaterial(k_r_w_per_m_k=5.0),
        "copper": fem.ThermalMaterial(k_r_w_per_m_k=390.0),
        "potting": fem.ThermalMaterial(k_r_w_per_m_k=7.0),
        "bottom_tim": fem.ThermalMaterial(k_r_w_per_m_k=3.0),
    },
    domain_materials=domain_materials,
    heat_source=heat,
    boundary_conditions=boundary_conditions,
)
print(thermal.domain_temperatures)
print(thermal.energy_balance_residual_w)
```

`HeatSource` supports uniform domain losses, per-element densities, selected
loss-density components, and a spatial shape normalized to a target power.
Additions combine by default. Electromagnetic loss arrays are accepted without
interpolation because the original electromagnetic elements are a prefix of
the thermal mesh. Sweeps and multi-solve loss accounting can add contributions
from their own result arrays independently.

`fem.winding_conductor_domains(component, mesh)` maps winding placement order
to physical `conductor_N` domains and checks that the mesh regions match.

For Litz winding ends, `winding_end_connectors()` creates one lumped thermal
link at each end of every parallel path. Each link uses the strand copper
cross-section and its specified full length. The endpoint allocation follows
the model's idealized path IDs and turn ordering, not verified wiring; contact
resistance is not included. Supply the copper thermal conductivity, length,
and reservoir temperature explicitly:

```python
connectors = fem.winding_end_connectors(
    component, length_m=connector_length_m,
    copper_conductivity_w_per_m_k=copper_thermal_conductivity_w_per_m_k,
    cold_temperature_c=heatsink_temperature_c,
)
coupled = fem.solve_thermal_with_connectors(
    thermal_mesh, materials=materials, domain_materials=domain_materials,
    heat_source=heat, boundary_conditions=boundary_conditions,
    connectors=connectors, temperature_tolerance_k=1.0,
)
thermal = coupled.thermal_result
print(coupled.generated_heat_w, coupled.connector_heat_flow_w)
print(coupled.energy_balance_residual_w)
```

The damped iteration starts with zero connector flow, compares each assumed
hot temperature with its solved domain volume mean, and raises on failure to
converge. Applied connector flow is signed and may heat the component when
the reservoir is hotter. `connector_flows` records the applied flow and both
temperatures; they need only agree within the requested tolerance. The
original source is unchanged, and generated heat equals outward boundary
flow plus signed connector flow. The FEM solution instead reports the net
heat input after connector exchange. `coupled.report()` provides a
JSON-serializable summary including the applied flows, assumed and solved
temperatures, convergence, heat balance, and underlying thermal report.

Boundary conditions are explicit for every exposed non-axis boundary:
`FixedTemperature` or `Insulated`. The axis at `r=0` is always insulated by
symmetry. The solver rejects incompatible fixed temperatures at shared corner
nodes unless `boundary_precedence` is supplied. Results include nodal and
element temperatures, per-domain statistics, boundary heat flows, and an
energy-balance residual; `plot_temperature(show_tim=False)` hides the interface
layers for a core/window view, and `report()` returns a JSON-serializable
summary.

`heat_flux_density_w_per_m2` contains elementwise radial and axial components
of `-k grad(T)`. `plot_heat_flux_density()` shows their magnitude and normalized
direction arrows. These piecewise-constant FEM fluxes are not the conservative
boundary reaction heat flows reported by the solver.

To compare the component and its cooling setup with the temperature field, use
the thermal mesh and the same boundary conditions and material mapping passed
to the solve:

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
fem.plot_thermal_scheme(
    component, thermal_mesh, boundary_conditions=boundary_conditions,
    domain_materials=domain_materials, ax=axes[0], show_mm_grid=True,
)
thermal.plot_temperature(ax=axes[1], length_unit="mm")
```

The scheme includes winding labels, thermal interface domains and material
names, exposed boundary conditions, and axis symmetry. `plot_temperature()`
defaults to metres; both plots accept `"m"` or `"mm"`.

Thermal data can also be stored with the versioned model schema. Set
`Material.thermal` to `model.ThermalProperties(k_r_w_per_m_k=..., ...)` and
`FEMModel.thermal` to `model.ThermalSettings`. Settings store interface
specifications, domain-to-material names, boundary conditions (types
`"fixed_temperature"` or `"insulated"`), and corner precedence. Use
`build_thermal_mesh(mesh, settings=component.thermal)`,
`fem.thermal_materials_from_model(component)`, and
`solve_thermal(..., settings=component.thermal)` to apply them. Models without
thermal fields continue to load with no thermal assumptions.

The thermal interpretation assumes full axisymmetry. A non-axisymmetric core
feature, such as an E-core outer leg, is represented as a complete ring; this
changes its cooling area and heat spreading. Temperature feedback into material
properties, convection, radiation, segmented boundaries, and transient
conduction are not implemented.

## Results, plots, and reports

`FrequencyDomainResult` provides `magnetic_flux_density()`,
`magnetic_field_intensity()`, `winding_flux_linkages()`, `winding_losses()`,
`core_losses()`, `loss_densities()`, and `loss_summary()`. Core losses return
magnetic, electrical, and total watts. `core_losses(domain="main_core")`
excludes shunts, while `domain="shunt:shunt_1"` selects a named shunt; the
default `"all"` includes all ferrite. These options change integration, not
the field solution.

`winding_voltages()` returns per-conductor source voltages including resistive
and induced contributions; `winding_terminal_voltages()` combines them by
winding using the ideal current fractions. It does not solve per-branch
voltage mismatch. `winding_complex_powers()` returns absorbed complex powers
using peak phasors.

```python
report = result.report()
report.print()
report.write_json("result.json")
report_data = report.to_dict()
volumes = model.physical_volume_summary(component)
print(volumes.core_material_volume_m3, volumes.copper_volume_by_winding_m3)
```

The volume calculation includes shunts and subtracts air gaps. Copper volume
counts conductors whose material is named `"copper"`, using actual physical
placements and, for Litz, strand copper area. Reports include model, mesh,
excitation, field and loss results.

Plot a mesh with `fem.plot_mesh(mesh)` and a winding layout with
`fem.plot_winding_scheme(component)`. For solved fields:

```python
result.plot_physical_field(fem.PhysicalField.B)
result.plot_physical_field(fem.PhysicalField.LOSS_DENSITY, color_scale="log")
```

Available fields include `B`, `H`, `J`, `E`, `MU`, `MU_REAL`, `MU_IMAG`,
`LOSS_DENSITY`, `MAG_LOSS_DENSITY`, and `ELECTRIC_LOSS_DENSITY`.
Log colour scaling masks non-positive values and requires a positive value;
spatial axes remain linear. `MU_REAL` and `MU_IMAG` display relative
permeability in core elements. Lossy permeability uses
`mu_r = mu_r_real - j * mu_r_loss`, so use linear colours for negative
`MU_IMAG`. Loss densities are in W/m³ and use the same solid/Litz and
linear/nonlinear core decomposition as integrated losses.

## Materials

`fem.copper_conductivity_at_temperature_s_per_m(temperature_c)` computes
copper conductivity using the supplied temperature in °C and configurable
reference properties. Assign the result to the conductor's material;
solvers do not apply this correction automatically.

Material permeability is relative; the solver converts it to absolute
permeability using `mu = mu0 * mu_r`. To use fitted materialdatabase data:

```python
import materialdatabase as mdb

material_data = mdb.Data()
permeability = material_data.get_complex_permeability(
    material=mdb.Material.N49,
    data_source=mdb.DataSource.LEA_MTB,
    pv_fit_function=mdb.FitFunction.enhancedSteinmetz,
)
permittivity = material_data.get_complex_permittivity(
    material=mdb.Material.N49, data_source=mdb.DataSource.LEA_MTB,
)
core = fem.material_from_materialdatabase(
    permeability, permittivity, frequency=frequency_hz, temperature=core_temperature_c,
)
result = simulation.solve(nonlinear_materials={"core": core})
fig = fem.plot_nonlinear_core_material(core, material_name="N49")
```

The adapter expects fitted permeability and permittivity objects exposing
`fit_real_and_imaginary_part_at_f_and_T`. Passing `None` for permittivity
sets nonlinear core conductivity to zero rather than falling back to the
static core material, omitting dielectric losses. A nonlinear core's
permeability and conductivity take precedence over static core properties.

## Transformer identification

`fem.inductance_matrix(component, mesh=mesh)` returns a complex matrix in H:
rows are linked windings and columns are driven windings, in model order.
It performs linear frequency-domain identification with distinct circuits,
not incremental nonlinear inductance identification. `winding_order`,
`test_current`, and `return_results=True` customize the cases; all cases
reuse the mesh and the input model is not mutated.

For a two-winding matrix, `fem.transformer_equivalent(matrix_h)` extracts an
inductive T-equivalent from its real part. The default `"balanced_leakage"`
uses `sqrt(L11/L22)` as the referral ratio. Other `equivalent_type` values
are `"physical_turns_ratio"` (requires `physical_turns_ratio`),
`"primary_concentrated_leakage"`, and `"secondary_concentrated_leakage"`.
An optional `secondary_series_inductance_h` is referred by the selected
ratio squared. Negative branch leakage indicates a non-passive branch split
for that choice. Use `.print()` or `.to_dict()` to inspect the result.

## Development

The public namespace is `pymagfem`; [`model/`](model/) owns construction and
model validation, and [`fem/`](fem/) owns meshing, solving, post-processing,
and plotting. The schema and low-level constructors are useful for extensions
or geometries not expressible by the high-level schemes.

Run tests with `python -m pytest`. Runtime dependencies are in
[`requirements.txt`](requirements.txt), development dependencies in
[`requirements-dev.txt`](requirements-dev.txt), and package metadata in
[`pyproject.toml`](pyproject.toml).
