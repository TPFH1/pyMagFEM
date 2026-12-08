from dataclasses import asdict
import json

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection

import fem
from fem import (
    AxisymmetricMesh,
    CornerTIMSpec,
    FixedTemperature,
    HeatSource,
    Insulated,
    LossDensities,
    SideTIMSpec,
    ThermalMaterial,
    build_thermal_mesh,
    solve_thermal,
)
from model import (
    Circuit,
    Conductor,
    FEMModel,
    Geometry,
    Material,
    Region,
    ThermalProperties,
    ThermalSettings,
    TurnPlacement,
    Winding,
    normalize,
)


def test_winding_conductor_domains_preserves_placement_order_and_checks_mesh():
    component = FEMModel(windings=[
        Winding("primary", turns=[TurnPlacement([0, 0]), TurnPlacement([0, 0])]),
        Winding("secondary", turns=[TurnPlacement([0, 0])]),
    ])
    mesh = rectangular_mesh()
    mesh.conductor_regions = {f"conductor_{index}": np.array([index]) for index in range(3)}
    assert fem.winding_conductor_domains(component, mesh) == {
        "primary": ("conductor_0", "conductor_1"),
        "secondary": ("conductor_2",),
    }
    del mesh.conductor_regions["conductor_1"]
    with pytest.raises(ValueError, match="do not match"):
        fem.winding_conductor_domains(component, mesh)
    component.windings[1].name = "primary"
    with pytest.raises(ValueError, match="duplicate winding"):
        fem.winding_conductor_domains(component)


def test_winding_end_connectors_follow_path_local_order_and_handle_one_turn():
    wire = Conductor("wire", construction="litz", strands=400, strand_diameter=70e-6)
    turns = [
        TurnPlacement([0.0, 0.0], conductor="wire", parallel_path=path,
                      metadata={"turn_index": index})
        for path, index in [(0, 0), (1, 0), (0, 1), (1, 1)]
    ]
    component = FEMModel(
        conductors=[wire],
        windings=[
            Winding("primary", turns=turns, circuit="p", parallel_paths=2),
            Winding("secondary", turns=[TurnPlacement([0, 0], conductor="wire")],
                    circuit="s"),
        ],
        circuits=[Circuit("p", turns=2), Circuit("s", turns=1)],
    )
    connectors = fem.winding_end_connectors(
        component, length_m=0.03, copper_conductivity_w_per_m_k=400,
        cold_temperature_c=55,
    )
    assert [link.domain for link in connectors] == [
        "conductor_0", "conductor_2", "conductor_1", "conductor_3",
        "conductor_4", "conductor_4",
    ]
    assert 1 / connectors[0].conductance_w_per_k == pytest.approx(48.7209, rel=1e-5)
    turns[1].metadata.clear()
    with pytest.raises(ValueError, match="turn_index"):
        fem.winding_end_connectors(
            component, length_m=0.03, copper_conductivity_w_per_m_k=400,
            cold_temperature_c=55,
        )
    turns[1].metadata["turn_index"] = 0
    turns[2].metadata["turn_index"] = 0
    with pytest.raises(ValueError, match="turn ordering"):
        fem.winding_end_connectors(
            component, length_m=0.03, copper_conductivity_w_per_m_k=400,
            cold_temperature_c=55,
        )


@pytest.mark.parametrize("cold_c, expected_sign", [(0.0, 1), (100.0, -1)])
def test_connector_thermal_iteration_balances_heat_and_preserves_generation(cold_c, expected_sign):
    mesh = build_thermal_mesh(rectangular_mesh())
    source = HeatSource(mesh).add_uniform("window", total_w=10.0)
    original_density = source.density_w_per_m3.copy()
    boundaries = {"top": Insulated(), "right": FixedTemperature(20.0), "bottom": Insulated()}
    materials = {"window": ThermalMaterial(1.0)}
    baseline = solve_thermal(mesh, materials=materials, heat_source=source,
                             boundary_conditions=boundaries)
    one_watt_sink = source.copy().add_uniform_exchange("window", outward_w=1.0)
    cooled = solve_thermal(mesh, materials=materials, heat_source=one_watt_sink,
                           boundary_conditions=boundaries)
    baseline_mean = baseline.domain_temperatures["window"].volume_mean_c
    thermal_resistance = baseline_mean - cooled.domain_temperatures["window"].volume_mean_c
    links = (
        fem.ThermalConnector("first", "window", 10.0, cold_c),
        fem.ThermalConnector("last", "window", 10.0, cold_c),
    )
    result = fem.solve_thermal_with_connectors(
        mesh, materials=materials, heat_source=source, connectors=links,
        boundary_conditions=boundaries, temperature_tolerance_k=1e-8, max_iterations=300,
    )
    assert result.iterations > 1
    assert result.max_temperature_difference_k < 1e-8
    assert expected_sign * result.connector_heat_flow_w > 0
    assert result.connector_heat_flow_w == pytest.approx(
        20.0 * (baseline_mean - cold_c) / (1.0 + 20.0 * thermal_resistance),
        abs=3e-7,
    )
    assert result.generated_heat_w == pytest.approx(10)
    assert result.thermal_result.total_heat_input_w == pytest.approx(
        10 - result.connector_heat_flow_w
    )
    assert result.energy_balance_residual_w == pytest.approx(0, abs=1e-9)
    report = result.report()
    json.dumps(report)
    assert report["generated_heat_w"] == pytest.approx(10)
    assert report["connector_heat_flow_w"] == pytest.approx(result.connector_heat_flow_w)
    assert report["energy_balance_residual_w"] == pytest.approx(0, abs=1e-9)
    assert report["connector_flows"][0]["outward_w"] == pytest.approx(
        result.connector_flows[0].outward_w
    )
    assert report["connector_flows"][0]["solved_hot_c"] == pytest.approx(
        result.connector_flows[0].solved_hot_temperature_c
    )
    for flow in result.connector_flows:
        assert flow.outward_w == pytest.approx(
            flow.connector.conductance_w_per_k * (flow.assumed_hot_temperature_c - cold_c)
        )
        assert abs(flow.solved_hot_temperature_c - flow.assumed_hot_temperature_c) < 1e-8
    np.testing.assert_array_equal(source.density_w_per_m3, original_density)
    assert len(source.contributions) == 1


def test_explicit_heat_exchange_preserves_negative_source_warning():
    mesh = build_thermal_mesh(rectangular_mesh())
    with pytest.warns(RuntimeWarning, match="negative density"):
        HeatSource(mesh).add_uniform("window", total_w=-1)
    source = HeatSource(mesh).add_uniform_exchange("window", outward_w=1)
    assert source.total_w() == pytest.approx(-1)
    assert source.contributions[0].total_w == pytest.approx(-1)


def test_connector_thermal_iteration_reports_nonconvergence():
    mesh = build_thermal_mesh(rectangular_mesh())
    with pytest.raises(RuntimeError, match="did not converge"):
        fem.solve_thermal_with_connectors(
            mesh,
            materials={"window": ThermalMaterial(1.0)},
            heat_source=HeatSource(mesh).add_uniform("window", total_w=10),
            connectors=[fem.ThermalConnector("lead", "window", 1.0, 0.0)],
            boundary_conditions={
                "top": Insulated(), "right": FixedTemperature(20.0), "bottom": Insulated(),
            },
            max_iterations=1,
        )


def rectangular_mesh():
    points = np.array([
        [0.0, 0.0], [1.0, 0.0], [2.0, 0.0],
        [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
    ])
    triangles = np.array([
        [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
    ])
    return AxisymmetricMesh(
        points=points,
        triangles=triangles,
        regions=np.full(4, "air", dtype="U8"),
        boundaries={},
        geometry={
            "p_outer": [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]],
            "p_ww": [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]],
        },
    )
def cylinder_mesh(radial_elements):
    radii = np.linspace(0.0, 1.0, radial_elements + 1)
    points = np.asarray([[r, z] for z in (-0.5, 0.5) for r in radii])
    triangles = []
    for radial_index in range(radial_elements):
        lower_left = radial_index
        lower_right = radial_index + 1
        upper_left = radial_elements + 1 + radial_index
        upper_right = upper_left + 1
        triangles.extend((
            [lower_left, lower_right, upper_right],
            [lower_left, upper_right, upper_left],
        ))
    corners = [[0.0, -0.5], [1.0, -0.5], [1.0, 0.5], [0.0, 0.5]]
    return AxisymmetricMesh(
        points=points,
        triangles=np.asarray(triangles),
        regions=np.full(len(triangles), "air", dtype="U8"),
        boundaries={},
        geometry={"p_outer": corners, "p_ww": corners},
    )


def test_thermal_mesh_preserves_em_prefix_and_builds_conforming_tim_corners():
    electromagnetic = rectangular_mesh()
    assert set(electromagnetic.boundary_edges) == {"axis", "top", "right", "bottom"}
    thermal = build_thermal_mesh(
        electromagnetic,
        top=SideTIMSpec(0.2, "top_tim", n_layers=2),
        right=SideTIMSpec(0.15, "right_tim", n_layers=2),
        bottom=SideTIMSpec(0.1, "bottom_tim"),
        top_right=CornerTIMSpec("corner_tim"),
        bottom_right=CornerTIMSpec("corner_tim"),
    )

    assert thermal.em_element_count == len(electromagnetic.triangles)
    np.testing.assert_array_equal(thermal.points[:len(electromagnetic.points)], electromagnetic.points)
    np.testing.assert_array_equal(thermal.triangles[:thermal.em_element_count],
                                  electromagnetic.triangles)
    assert {"tim:top", "tim:right", "tim:bottom",
            "tim:top_right", "tim:bottom_right"}.issubset(thermal.domains)
    assert "axis" in thermal.boundary_edges
    assert {"tim:top", "tim:right", "tim:bottom",
            "tim:top_right", "tim:bottom_right"}.issubset(thermal.boundary_edges)
    assert "tim:top|window" in thermal.interface_edges
    assert sum(map(len, thermal.domains.values())) == len(thermal.triangles)


@pytest.mark.parametrize("corner_r, corner_z", [(0.08, 0.1), (0.25, 0.3)])
def test_thermal_mesh_matches_interfaces_for_stepped_corner_thicknesses(corner_r, corner_z):
    mesh = build_thermal_mesh(
        rectangular_mesh(),
        top=SideTIMSpec(0.2, "top", n_layers=2),
        right=SideTIMSpec(0.15, "right", n_layers=2),
        top_right=CornerTIMSpec(
            "corner", thickness_r_m=corner_r, thickness_z_m=corner_z,
            n_layers_r=2, n_layers_z=2,
        ),
    )
    assert "tim:top|tim:top_right" in mesh.interface_edges
    assert "tim:right|tim:top_right" in mesh.interface_edges
    assert "tim:top_right" in mesh.boundary_edges


def test_active_corner_must_share_an_edge_with_a_side_layer():
    with pytest.raises(ValueError, match="positive-length edge"):
        build_thermal_mesh(
            rectangular_mesh(),
            top_right=CornerTIMSpec(
                "corner", thickness_r_m=0.1, thickness_z_m=0.1,
            ),
        )


def test_heat_source_composition_integrates_uniform_and_localized_power():
    mesh = build_thermal_mesh(
        rectangular_mesh(), top=SideTIMSpec(0.2, "tim", n_layers=2),
    )
    source = HeatSource(mesh)
    source.add_uniform("window", total_w=2.0)
    source.add_distributed("tim:top", 3.0, lambda r, z: r + z + 1.0)

    assert source.totals_w()["window"] == pytest.approx(2.0)
    assert source.totals_w()["tim:top"] == pytest.approx(3.0)
    assert source.total_w() == pytest.approx(5.0)


def test_thermal_solve_conserves_heat_and_requires_explicit_materials_and_boundaries():
    mesh = build_thermal_mesh(rectangular_mesh())
    source = HeatSource(mesh).add_uniform("window", total_w=1.5)
    result = solve_thermal(
        mesh,
        materials={"window": ThermalMaterial(7.0)},
        heat_source=source,
        boundary_conditions={
            "top": FixedTemperature(40.0),
            "bottom": FixedTemperature(20.0),
            "right": Insulated(),
        },
    )
    assert result.total_heat_input_w == pytest.approx(1.5)
    assert sum(result.boundary_heat_flow_w.values()) == pytest.approx(1.5)
    assert result.energy_balance_residual_w == pytest.approx(0.0, abs=1e-10)
    assert result.domain_temperatures["window"].maximum_c >= 40.0
    assert result.temperature_c.shape == (len(mesh.points),)
    assert result.report()["heat_input_w"]["total"] == pytest.approx(1.5)
    axes = result.plot_temperature(show_tim=False)
    assert axes.collections
    assert axes.get_xlabel() == "Radius r [m]"
    axes_mm = result.plot_temperature(length_unit="mm")
    assert axes_mm.get_xlabel() == "Radius r [mm]"
    assert axes_mm.get_xlim() == pytest.approx(np.asarray(axes.get_xlim()) * 1000)
    plt.close(axes.figure)
    plt.close(axes_mm.figure)

    with pytest.raises(ValueError, match="thermal material"):
        solve_thermal(
            mesh,
            materials={},
            heat_source=source,
            boundary_conditions={
                "top": FixedTemperature(40.0),
                "bottom": FixedTemperature(20.0),
                "right": Insulated(),
            },
        )
    with pytest.raises(ValueError, match="required for"):
        solve_thermal(
            mesh,
            materials={"window": ThermalMaterial(7.0)},
            heat_source=source,
            boundary_conditions={"top": FixedTemperature(20.0)},
        )


def test_heat_flux_density_respects_anisotropy_and_plots_direction():
    mesh = build_thermal_mesh(rectangular_mesh())
    result = solve_thermal(
        mesh,
        materials={"window": ThermalMaterial(7.0, 3.0)},
        heat_source=HeatSource(mesh),
        boundary_conditions={
            "top": FixedTemperature(40.0),
            "bottom": FixedTemperature(20.0),
            "right": Insulated(),
        },
    )
    np.testing.assert_allclose(result.heat_flux_density_w_per_m2[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(result.heat_flux_density_w_per_m2[:, 1], -60.0, atol=1e-12)
    axes = result.plot_heat_flux_density(length_unit="mm")
    assert axes.get_xlabel() == "Radius r [mm]"
    assert len(axes.collections) >= 2
    plt.close(axes.figure)


def test_radial_heat_flux_for_uniform_cylindrical_heating():
    mesh = build_thermal_mesh(cylinder_mesh(40))
    result = solve_thermal(
        mesh,
        materials={"window": ThermalMaterial(7.0, 3.0)},
        heat_source=HeatSource(mesh).add_uniform("window", density_w_per_m3=1.0),
        boundary_conditions={
            "top": Insulated(),
            "bottom": Insulated(),
            "right": FixedTemperature(20.0),
        },
    )
    centroid_r = mesh.points[mesh.triangles, 0].mean(axis=1)
    np.testing.assert_allclose(
        result.heat_flux_density_w_per_m2[:, 0], centroid_r / 2,
        rtol=0.05, atol=0.006,
    )
    np.testing.assert_allclose(result.heat_flux_density_w_per_m2[:, 1], 0, atol=0.002)


@pytest.mark.parametrize("with_tim", [False, True])
def test_plot_thermal_scheme_shows_tim_and_actual_boundary_segments(with_tim):
    kwargs = {}
    if with_tim:
        kwargs = {
            "top": SideTIMSpec(0.2, "top_material"),
            "right": SideTIMSpec(0.15, "right_material"),
            "bottom": SideTIMSpec(0.1, "bottom_material"),
            "top_right": CornerTIMSpec("top_corner"),
            "bottom_right": CornerTIMSpec("bottom_corner"),
        }
    mesh = build_thermal_mesh(rectangular_mesh(), **kwargs)
    corners = mesh.geometry["p_outer"]
    component = FEMModel(geometry=Geometry(
        core=Region("core", corners=corners),
        winding_window=Region("window", corners=corners),
    ))
    boundaries = {
        name: FixedTemperature(35.0) if "bottom" in name else Insulated()
        for name in mesh.boundary_edges if name != "axis"
    }
    overrides = {"tim:bottom": "alternate"} if with_tim else {}
    fig, ax = plt.subplots()
    returned = fem.plot_thermal_scheme(
        component, mesh, boundary_conditions=boundaries, domain_materials=overrides,
        ax=ax, show_mm_grid=True,
    )
    try:
        assert returned is ax
        fig.canvas.draw()
        labels = {text.get_text() for text in ax.get_legend().get_texts()}
        assert "axis: symmetry" in labels
        for name, condition in boundaries.items():
            description = "35 °C" if isinstance(condition, FixedTemperature) else "insulated"
            assert f"{name}: {description}" in labels
        tim_domains = [name for name in mesh.domains if name.startswith("tim:")]
        assert len([item for item in ax.collections if isinstance(item, PolyCollection)]) == len(
            tim_domains
        )
        for domain in tim_domains:
            assert f"{domain}: {overrides.get(domain, mesh.domain_materials[domain])}" in labels
        boundary_collections = [
            item for item in ax.collections if isinstance(item, LineCollection)
        ][-len(mesh.boundary_edges):]
        for (name, edges), collection in zip(mesh.boundary_edges.items(), boundary_collections):
            np.testing.assert_allclose(collection.get_segments(), mesh.points[edges] * 1000)
        np.testing.assert_allclose(
            [*ax.get_xlim(), *ax.get_ylim()],
            [mesh.points[:, 0].min() * 1000, mesh.points[:, 0].max() * 1000,
             mesh.points[:, 1].min() * 1000, mesh.points[:, 1].max() * 1000],
        )
    finally:
        plt.close(fig)

    with pytest.raises(ValueError, match="required for"):
        fem.plot_thermal_scheme(component, mesh, boundary_conditions={})
    with pytest.raises(ValueError, match="unknown thermal boundaries"):
        fem.plot_thermal_scheme(
            component, mesh, boundary_conditions={**boundaries, "nonexistent": Insulated()},
        )


def test_conflicting_corner_temperatures_require_precedence():
    mesh = build_thermal_mesh(rectangular_mesh())
    source = HeatSource(mesh)
    materials = {"window": ThermalMaterial(1.0)}
    with pytest.raises(ValueError, match="conflicting fixed temperatures"):
        solve_thermal(
            mesh,
            materials=materials,
            heat_source=source,
            boundary_conditions={
                "top": FixedTemperature(20.0),
                "right": FixedTemperature(30.0),
                "bottom": Insulated(),
            },
        )
    resolved = solve_thermal(
        mesh,
        materials=materials,
        heat_source=source,
        boundary_conditions={
            "top": FixedTemperature(20.0),
            "right": FixedTemperature(30.0),
            "bottom": Insulated(),
        },
        boundary_precedence=("top", "right"),
    )
    assert resolved.temperature_c[5] == pytest.approx(20.0)


def test_uniformly_heated_cylinder_matches_analytic_radial_temperature():
    radius_m = 1.0
    conductivity = 10.0
    source_density = 1e6
    em_mesh = cylinder_mesh(192)
    mesh = build_thermal_mesh(em_mesh)
    heat = HeatSource(mesh).add_uniform(
        "window", density_w_per_m3=source_density,
    )
    result = solve_thermal(
        mesh,
        materials={"window": ThermalMaterial(conductivity)},
        heat_source=heat,
        boundary_conditions={
            "top": Insulated(),
            "right": FixedTemperature(0.0),
            "bottom": Insulated(),
        },
    )
    exact = source_density / (4.0 * conductivity) * (
        radius_m**2 - em_mesh.points[:, 0] ** 2
    )
    np.testing.assert_allclose(
        result.temperature_c[:len(em_mesh.points)], exact, rtol=0.0015, atol=1e-8,
    )


def test_heat_sources_reject_mixed_meshes_and_replace_domain_contributions():
    first = build_thermal_mesh(rectangular_mesh())
    second = build_thermal_mesh(
        rectangular_mesh(), top=SideTIMSpec(0.1, "tim"),
    )
    source = HeatSource(first).add_uniform("window", total_w=1.0)
    source.add_uniform("window", total_w=2.0, replace=True)
    assert source.total_w() == pytest.approx(2.0)
    with pytest.raises(ValueError, match="same mesh"):
        solve_thermal(
            second,
            materials={"window": ThermalMaterial(1.0), "tim": ThermalMaterial(1.0)},
            heat_source=source,
            boundary_conditions={
                "top": FixedTemperature(20.0),
                "bottom": FixedTemperature(20.0),
                "right": Insulated(),
                "tim:top": Insulated(),
            },
        )


def test_loss_density_objects_carry_and_validate_the_em_mesh_identity():
    em_mesh = rectangular_mesh()
    thermal_mesh = build_thermal_mesh(em_mesh)
    densities = LossDensities(
        np.ones(len(em_mesh.triangles)),
        np.zeros(len(em_mesh.triangles)),
        mesh_fingerprint="different-mesh",
    )
    with pytest.raises(ValueError, match="different EM meshes"):
        HeatSource(thermal_mesh).add_loss_densities(densities)


def test_thermal_settings_and_material_properties_round_trip():
    component = FEMModel(
        geometry=Geometry(
            core=Region("core", "ferrite", [[0.0, -0.5], [2.0, -0.5], [2.0, 0.5], [0.0, 0.5]]),
            winding_window=Region(
                "window", "air", [[0.5, -0.25], [1.5, -0.25], [1.5, 0.25], [0.5, 0.25]],
            ),
        ),
        materials=[
            Material("ferrite", thermal=ThermalProperties(5.0, 4.0)),
            Material("potting", thermal=ThermalProperties(7.0)),
        ],
        thermal=ThermalSettings(
            interfaces={
                "bottom": {
                    "thickness_m": 0.001, "material": "potting", "n_layers": 2,
                },
            },
            domain_materials={"window": "potting"},
            boundary_conditions={
                "bottom": {"type": "fixed_temperature", "temperature_c": 25.0},
            },
            boundary_precedence=["bottom"],
        ),
    )
    restored = normalize(asdict(component))
    assert restored.version == 2
    assert restored.thermal == component.thermal
    assert restored.materials[0].thermal == ThermalProperties(5.0, 4.0)
    assert restored.materials[1].thermal == ThermalProperties(7.0)
    assert fem.thermal_materials_from_model(restored) == {
        "ferrite": fem.ThermalMaterial(5.0, 4.0),
        "potting": fem.ThermalMaterial(7.0),
    }


def test_serialized_thermal_settings_configure_mesh_materials_and_boundaries():
    settings = ThermalSettings(
        interfaces={
            "bottom": {"thickness_m": 0.1, "material": "tim", "n_layers": 2},
        },
        domain_materials={"window": "potting"},
        boundary_conditions={
            "top": {"type": "fixed_temperature", "temperature_c": 40.0},
            "right": {"type": "insulated"},
            "tim:bottom": {"type": "fixed_temperature", "temperature_c": 20.0},
        },
    )
    mesh = build_thermal_mesh(rectangular_mesh(), settings=settings)
    source = HeatSource(mesh).add_uniform("window", total_w=1.0)
    result = solve_thermal(
        mesh,
        materials={"potting": ThermalMaterial(7.0), "tim": ThermalMaterial(1.0)},
        heat_source=source,
        settings=settings,
    )
    assert result.boundary_heat_flow_w["tim:bottom"] > 0.0
    assert result.domain_temperatures["window"].volume_mean_c > 20.0
