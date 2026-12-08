from contextlib import nullcontext
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from fem import build_mesh, plot_winding_scheme
from model import (
    AirGapSpec,
    Align,
    AxialStack,
    Chamber,
    ChamberWindingAssignment,
    CoreSpec,
    Distribute,
    InsulationSpec,
    MagneticShunt,
    RadialStack,
    RectangularConductor,
    Region,
    RoundConductor,
    SplitDirection,
    WindingDefinition,
    WindingSchemeLayout,
    WindingSection,
    WindingStart,
    WindowStack,
    WindowStackItem,
    build_chambered_model,
    core_for_window,
    initial_chamber,
    normalize,
    split_chamber,
)


def test_equal_vertical_split_reserves_shared_insulation_and_builds_tree():
    parent = Chamber("window", 0.01, 0.03, -0.02, 0.02)

    lower, upper = split_chamber(
        parent,
        split_dir=SplitDirection.VERTICAL,
        count=2,
        split_ins=0.002,
    )

    assert lower.bounds == pytest.approx((0.01, 0.03, -0.02, -0.001))
    assert upper.bounds == pytest.approx((0.01, 0.03, 0.001, 0.02))
    assert lower.parent == upper.parent == "window"
    assert parent.children == [lower, upper]
    assert parent.split_direction is SplitDirection.VERTICAL
    assert parent.split_positions_percent == pytest.approx((50.0,))


def test_explicit_horizontal_split_positions_are_percentages_from_low_edge():
    chamber = Chamber("window", 0.0, 0.1, 0.0, 0.04)

    left, middle, right = split_chamber(
        chamber,
        split_dir="horizontal",
        positions_percent=(25, 75),
        split_ins=0.004,
    )

    expected_bounds = (
        (0.0, 0.023, 0.0, 0.04),
        (0.027, 0.073, 0.0, 0.04),
        (0.077, 0.1, 0.0, 0.04),
    )
    for child, expected in zip((left, middle, right), expected_bounds):
        assert child.bounds == pytest.approx(expected)


@pytest.mark.parametrize("kwargs", [
    {"count": 1},
    {"count": 3, "positions_percent": (50,)},
    {"positions_percent": ()},
    {"positions_percent": (50, 25)},
    {"positions_percent": (0,)},
])
def test_invalid_split_specification_is_rejected(kwargs):
    with pytest.raises(ValueError):
        split_chamber(
            Chamber("window", 0.0, 0.1, 0.0, 0.1),
            split_dir="vertical",
            split_ins=0.0,
            **kwargs,
        )


def test_split_rejects_insulation_that_collapses_a_child():
    with pytest.raises(ValueError, match="positive child"):
        split_chamber(
            Chamber("window", 0.0, 0.1, 0.0, 0.1),
            split_dir="vertical",
            positions_percent=(1, 99),
            split_ins=0.01,
        )


def small_core():
    return CoreSpec(
        "core", "core", outer_radius=0.03, outer_half_height=0.01,
        window_inner_radius=0.01, window_outer_radius=0.02, window_half_height=0.004,
    )


def test_core_for_window_preserves_equal_area_core_sections():
    from math import pi

    core = core_for_window(
        core_area=100e-6,
        window_outer_radius=0.02,
        window_half_height=0.01,
    )
    center_radius = core.window_inner_radius
    assert pi * center_radius**2 == pytest.approx(100e-6)
    assert pi * (core.outer_radius**2 - core.window_outer_radius**2) == pytest.approx(100e-6)
    yoke_height = core.outer_half_height - core.window_half_height
    assert 2.0 * pi * center_radius * yoke_height == pytest.approx(100e-6)


def test_initial_chamber_applies_core_to_winding_insulation_without_changing_window():
    core = small_core()
    insulation = InsulationSpec(
        c2w_left=0.001, c2w_right=0.002, c2w_bottom=0.0015, c2w_top=0.0005,
    )

    chamber = initial_chamber(core, insulation)
    model = build_chambered_model(
        core=core,
        windings=(WindingDefinition("primary", RoundConductor("wire", radius=0.001), 1),),
        root_chamber=chamber,
        assignments=(ChamberWindingAssignment(chamber, "primary", conductor_count=1),),
        insulation=insulation,
    )

    assert chamber.bounds == pytest.approx((0.011, 0.018, -0.0025, 0.0035))
    assert model.geometry.winding_window.corners == core.regions()[1].corners
    assert model.windings[0].turns[0].center == pytest.approx([0.0145, 0.0005])


def test_multiple_air_gaps_preserve_their_vertical_positions_and_lengths():
    core = small_core()
    insulation = InsulationSpec(c2w_left=0.001, c2w_right=0.001)
    chamber = initial_chamber(core, insulation)
    air_gaps = (
        AirGapSpec("lower_gap", 0.005, -0.003, 0.01, 0.002),
        AirGapSpec("upper_gap", 0.005, 0.003, 0.01, 0.002),
    )

    component = build_chambered_model(
        core=core,
        windings=(WindingDefinition("primary", RoundConductor("wire", radius=0.001), 1),),
        root_chamber=chamber,
        assignments=(ChamberWindingAssignment(chamber, "primary", conductor_count=1),),
        insulation=insulation,
        air_gaps=air_gaps,
    )

    assert [region.center for region in component.geometry.air_gaps] == [
        [0.005, -0.003],
        [0.005, 0.003],
    ]
    assert [region.size for region in component.geometry.air_gaps] == [
        [0.01, 0.002],
        [0.01, 0.002],
    ]


@pytest.mark.parametrize(
    ("position_percent", "expected_center_z"),
    [(100, 0.009), (0, 0.0), (-100, -0.009)],
)
def test_air_gap_percent_position_aligns_top_center_or_bottom(
    position_percent, expected_center_z,
):
    gap = AirGapSpec.from_window_position_percent(
        "gap",
        center_r=0.005,
        radial_width=0.01,
        axial_length=0.002,
        position_percent=position_percent,
        window_half_height=0.01,
    )

    assert gap.center_z == pytest.approx(expected_center_z)


@pytest.mark.parametrize("position_percent", [-101, 101, float("nan")])
def test_air_gap_percent_position_must_be_finite_and_within_range(position_percent):
    with pytest.raises(ValueError, match="finite|position_percent"):
        AirGapSpec.from_window_position_percent(
            "gap", 0.005, 0.01, 0.002, position_percent, window_half_height=0.01,
        )


def test_air_gap_percent_position_rejects_a_gap_longer_than_the_window():
    with pytest.raises(ValueError, match="must fit inside the winding window"):
        AirGapSpec.from_window_position_percent(
            "gap", 0.005, 0.01, 0.021, 0, window_half_height=0.01,
        )


def small_winding_layout():
    core = small_core()
    insulation = InsulationSpec(c2w_left=0.001, c2w_right=0.001)
    chamber = initial_chamber(core, insulation)
    winding = WindingDefinition("primary", RoundConductor("wire", radius=0.001), 1)
    assignment = ChamberWindingAssignment(chamber, "primary", conductor_count=1)
    return WindingSchemeLayout(
        scheme="test",
        core=core,
        root_chamber=chamber,
        windings=(winding,),
        assignments=(assignment,),
        insulation=insulation,
        chamber_width_m=chamber.r_max - chamber.r_min,
        chamber_height_m=chamber.z_max - chamber.z_min,
    )


def test_inner_bobbin_round_trip_mesh_and_overlap_validation():
    from fem import build_thermal_mesh

    layout = small_winding_layout()
    component = layout.build_model()
    component.geometry.bobbin = layout.inner_bobbin()
    restored = normalize(asdict(component))
    assert restored.geometry.bobbin == component.geometry.bobbin
    old_model = asdict(component)
    old_model["geometry"].pop("bobbin")
    assert normalize(old_model).geometry.bobbin is None
    mesh = build_mesh(restored, max_size=0.002)
    thermal = build_thermal_mesh(mesh)
    assert "bobbin" in thermal.domains
    assert "bobbin|window" in thermal.interface_edges
    np.testing.assert_array_equal(thermal.triangles[:len(mesh.triangles)], mesh.triangles)
    assert np.all(mesh.regions[thermal.domains["bobbin"]] == "air")

    corners = restored.geometry.bobbin.corners
    restored.geometry.shunts = [Region(
        "intersecting", material=restored.geometry.core.material,
        corners=[
            [corners[0][0], corners[0][1]],
            [corners[1][0], corners[0][1]],
            [corners[1][0], 0.0],
            [corners[0][0], 0.0],
        ],
    )]
    with pytest.raises(ValueError, match="bobbin must not overlap a magnetic shunt"):
        normalize(restored)
    restored.geometry.shunts = []
    restored.geometry.bobbin.corners[1][0] = restored.geometry.winding_window.corners[1][0]
    restored.geometry.bobbin.corners[2][0] = restored.geometry.winding_window.corners[1][0]
    with pytest.raises(ValueError, match="bobbin overlaps conductor"):
        build_mesh(restored, max_size=0.002)


@pytest.mark.parametrize(
    ("bound", "direction"),
    [("r_min", -1), ("r_max", 1), ("z_min", -1), ("z_max", 1)],
)
@pytest.mark.parametrize(
    ("excess_m", "accepted"),
    [(None, True), (5e-13, True), (2e-12, False)],
)
def test_child_chamber_containment_allows_roundoff_but_rejects_overflow(
    bound, direction, excess_m, accepted,
):
    layout = small_winding_layout()
    root = layout.root_chamber
    child = Chamber("child", *root.bounds, parent=root.name)
    boundary = getattr(root, bound)
    setattr(
        child, bound,
        np.nextafter(boundary, direction * np.inf)
        if excess_m is None else boundary + direction * excess_m,
    )
    root.children = [child]
    expectation = nullcontext() if accepted else pytest.raises(
        ValueError, match="child chamber 'child' exceeds its parent bounds",
    )
    with expectation:
        build_chambered_model(
            core=layout.core,
            windings=layout.windings,
            root_chamber=root,
            assignments=(ChamberWindingAssignment(child, "primary", conductor_count=1),),
            insulation=layout.insulation,
        )


def test_layout_builds_air_gaps_from_catalog_positions():
    layout = small_winding_layout()

    air_gaps = layout.air_gaps_from_positions((
        {"position_percent": 100, "axial_length_m": 0.001},
        {"position_percent": 0, "axial_length_m": 0.001},
        {"position_percent": -100, "axial_length_m": 0.001},
    ))

    assert [gap.name for gap in air_gaps] == [
        "center_gap_1", "center_gap_2", "center_gap_3",
    ]
    assert [gap.center_r for gap in air_gaps] == pytest.approx([0.005] * 3)
    assert [gap.radial_width for gap in air_gaps] == pytest.approx([0.01] * 3)
    assert [gap.center_z for gap in air_gaps] == pytest.approx([0.0035, 0.0, -0.0035])


def test_layout_air_gap_wrapper_accepts_no_gaps_and_rejects_incomplete_definitions():
    layout = small_winding_layout()

    assert layout.air_gaps_from_positions(()) == ()
    with pytest.raises(ValueError, match="requires position_percent and axial_length_m"):
        layout.air_gaps_from_positions(({"position_percent": 0},))
    with pytest.raises(TypeError, match="must be a mapping"):
        layout.air_gaps_from_positions((None,))


def test_air_gaps_must_fit_the_center_leg_and_not_overlap():
    core = small_core()
    insulation = InsulationSpec(c2w_left=0.001, c2w_right=0.001)
    chamber = initial_chamber(core, insulation)
    winding = WindingDefinition("primary", RoundConductor("wire", radius=0.001), 1)
    assignment = (ChamberWindingAssignment(chamber, "primary", conductor_count=1),)

    with pytest.raises(ValueError, match="must fit inside the winding window"):
        build_chambered_model(
            core=core,
            windings=(winding,),
            root_chamber=chamber,
            assignments=assignment,
            insulation=insulation,
            air_gaps=(AirGapSpec("outside_gap", 0.005, 0.0045, 0.01, 0.002),),
        )

    with pytest.raises(ValueError, match="overlap"):
        build_chambered_model(
            core=core,
            windings=(winding,),
            root_chamber=chamber,
            assignments=assignment,
            insulation=insulation,
            air_gaps=(
                AirGapSpec("first_gap", 0.005, 0.0, 0.01, 0.004),
                AirGapSpec("second_gap", 0.005, 0.002, 0.01, 0.004),
            ),
        )


def test_turns_can_span_chambers_and_parallel_path_metadata_is_preserved():
    core = small_core()
    insulation = InsulationSpec(c2w_left=0.001, c2w_right=0.001)
    root = initial_chamber(core, insulation)
    left, right = split_chamber(
        root, split_dir="horizontal", count=2, split_ins=0.001,
    )
    model = build_chambered_model(
        core=core,
        windings=(WindingDefinition("primary", RoundConductor("wire", radius=0.001), 3),),
        root_chamber=root,
        assignments=(
            ChamberWindingAssignment(left, "primary", conductor_count=2, parallel_paths=2),
            ChamberWindingAssignment(right, "primary", conductor_count=4, parallel_paths=2),
        ),
        insulation=insulation,
    )

    winding = model.windings[0]
    assert len(winding.turns) == 6
    assert winding.parallel_paths == 2
    assert model.circuits[0].turns == 3
    assert [turn.parallel_path for turn in winding.turns] == [0, 1, 0, 1, 0, 1]
    assert [turn.metadata["turn_index"] for turn in winding.turns] == [0, 0, 1, 1, 2, 2]
    assert [turn.metadata["chamber"] for turn in winding.turns] == [
        "winding_window.1", "winding_window.1", "winding_window.2",
        "winding_window.2", "winding_window.2", "winding_window.2",
    ]
    assert model.legacy_geometry()["conductor_current_fractions"] == [0.5] * 6
    restored = normalize(asdict(model))
    assert restored.geometry.extra["chamber_layout"]["assignments"][0]["conductor_count"] == 2


def test_integer_conductor_counts_split_parallel_paths_across_axial_sections():
    primary_conductor = RoundConductor("primary_wire", radius=0.00135)
    secondary_conductor = RoundConductor("secondary_wire", radius=0.00135)
    windings = (
        WindingDefinition("primary", primary_conductor, turns=12, turn_insulation=0.0005),
        WindingDefinition("secondary", secondary_conductor, turns=3, turn_insulation=0.0005),
    )
    insulation = InsulationSpec(
        c2w_left=0.001,
        c2w_right=0.001,
        c2w_top=0.001,
        c2w_bottom=0.001,
        w2w_matrix=[[0.0005, 0.0005], [0.0005, 0.0005]],
    )
    sections = (
        WindingSection(
            "secondary", parallel_paths=2, layers=3, conductor_count=3,
        ),
        WindingSection(
            "primary", parallel_paths=1, layers=3, conductor_count=12,
        ),
        WindingSection(
            "secondary", parallel_paths=2, layers=3, conductor_count=3,
        ),
    )
    layout = AxialStack(sections=sections, split_ins=0.0005).layout(
        core_area=200e-6,
        windings=windings,
        insulation=insulation,
    )

    component = layout.build_model()
    secondary = component.windings[1]

    assert len(secondary.turns) == 6
    assert [turn.parallel_path for turn in secondary.turns] == [0, 1, 0, 1, 0, 1]
    assert [turn.metadata["turn_index"] for turn in secondary.turns] == [0, 0, 1, 1, 2, 2]
    assert [turn.current_fraction for turn in secondary.turns] == [0.5] * 6
    assert [circuit.turns for circuit in component.circuits] == [12, 3]


def test_axial_window_stack_places_magnetic_shunt_and_respects_individual_spacing():
    conductor = RoundConductor("wire", radius=0.001)
    windings = (
        WindingDefinition("primary", conductor, turns=1),
        WindingDefinition("secondary", conductor, turns=1),
    )
    insulation = InsulationSpec(
        c2w_left=0.001,
        c2w_right=0.001,
        c2w_top=0.001,
        c2w_bottom=0.001,
        w2w_matrix=[[0.0, 0.001], [0.001, 0.0]],
    )
    stack = WindowStack(
        scheme="axial_top_to_bottom",
        items=(
            WindowStackItem(
                WindingSection("secondary", conductor_count=1),
                spacing_after_m=0.001,
            ),
            WindowStackItem(MagneticShunt(
                "shunt",
                inner_core_clearance_m=0.0,
                outer_core_clearance_m=0.0,
                height_m=0.002,
            ), spacing_after_m=0.002),
            WindowStackItem(WindingSection("primary", conductor_count=1)),
        ),
    )

    layout = stack.layout(core_area=100e-6, windings=windings, insulation=insulation)
    component = layout.build_model()
    shunt = component.geometry.shunts[0]

    assert len(component.geometry.shunts) == 1
    assert shunt.material == component.geometry.core.material
    assert shunt.corners[0][0] == pytest.approx(component.geometry.winding_window.corners[0][0])
    assert shunt.corners[1][0] == pytest.approx(component.geometry.winding_window.corners[1][0])
    assert (shunt.corners[0][1] + shunt.corners[2][1]) / 2.0 == pytest.approx(0.0005)
    assert layout.spacing_m == pytest.approx((0.001, 0.002))


def test_window_stack_rejects_subminimum_winding_spacing_and_radial_shunts():
    conductor = RoundConductor("wire", radius=0.001)
    windings = (
        WindingDefinition("primary", conductor, turns=1),
        WindingDefinition("secondary", conductor, turns=1),
    )
    insulation = InsulationSpec(w2w_matrix=[[0.0, 0.001], [0.001, 0.0]])
    with pytest.raises(ValueError, match="below the required winding insulation"):
        WindowStack(
            scheme="axial_top_to_bottom",
            items=(
                WindowStackItem(
                    WindingSection("secondary", conductor_count=1),
                    spacing_after_m=0.0005,
                ),
                WindowStackItem(WindingSection("primary", conductor_count=1)),
            ),
        ).layout(core_area=100e-6, windings=windings, insulation=insulation)

    with pytest.raises(ValueError, match="below the required winding insulation"):
        WindowStack(
            scheme="axial_top_to_bottom",
            items=(
                WindowStackItem(
                    WindingSection("secondary", conductor_count=1),
                    spacing_after_m=0.001,
                ),
                WindowStackItem(
                    MagneticShunt("shunt", 0.0, 0.0, 0.002),
                    spacing_after_m=0.001,
                ),
                WindowStackItem(WindingSection("primary", conductor_count=1)),
            ),
        ).layout(
            core_area=100e-6,
            windings=windings,
            insulation=InsulationSpec(w2w_matrix=[[0.0, 0.01], [0.01, 0.0]]),
        )

    with pytest.raises(ValueError, match="only supported in axial"):
        WindowStack(
            scheme="radial_inside_to_outside",
            items=(
                WindowStackItem(WindingSection("primary", conductor_count=1)),
                WindowStackItem(MagneticShunt(
                    "shunt", 0.0, 0.0, 0.002,
                )),
            ),
        )


def test_window_stack_magnetic_shunt_is_meshed_as_core_material():
    conductor = RoundConductor("wire", radius=0.001)
    windings = (WindingDefinition("primary", conductor, turns=1),)
    insulation = InsulationSpec(
        c2w_left=0.001,
        c2w_right=0.001,
        c2w_top=0.001,
        c2w_bottom=0.001,
    )
    layout = WindowStack(
        scheme="axial_top_to_bottom",
        items=(
            WindowStackItem(
                WindingSection("primary", conductor_count=1),
                spacing_after_m=0.001,
            ),
            WindowStackItem(MagneticShunt(
                "shunt",
                inner_core_clearance_m=0.0005,
                outer_core_clearance_m=0.0005,
                height_m=0.002,
            )),
        ),
    ).layout(core_area=100e-6, windings=windings, insulation=insulation)
    component = layout.build_model()
    max_size = 0.0015
    mesh = build_mesh(component, max_size=max_size, physics_adaptive=True)
    centroids = mesh.points[mesh.triangles].mean(axis=1)
    shunt = component.geometry.shunts[0]
    r_min = shunt.corners[0][0]
    r_max = shunt.corners[1][0]
    z_min = shunt.corners[0][1]
    z_max = shunt.corners[2][1]
    inside_shunt = (
        (centroids[:, 0] > r_min) & (centroids[:, 0] < r_max)
        & (centroids[:, 1] > z_min) & (centroids[:, 1] < z_max)
    )

    assert inside_shunt.any()
    assert np.all(mesh.regions[inside_shunt] == "core")
    domains = mesh.core_domains()
    np.testing.assert_array_equal(domains["shunt:shunt"], np.flatnonzero(inside_shunt))
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(domains.values()))),
        np.flatnonzero(mesh.regions == "core"),
    )

    edges = np.unique(np.sort(np.concatenate((
        mesh.triangles[:, [0, 1]],
        mesh.triangles[:, [1, 2]],
        mesh.triangles[:, [2, 0]],
    )), axis=1), axis=0)
    edge_lengths = np.linalg.norm(
        mesh.points[edges[:, 0]] - mesh.points[edges[:, 1]],
        axis=1,
    )
    for corner in shunt.corners:
        corner_rz = np.asarray(corner[:2], dtype=float)
        node_index = int(np.argmin(np.linalg.norm(mesh.points - corner_rz, axis=1)))
        assert np.linalg.norm(mesh.points[node_index] - corner_rz) < 1e-9
        incident_edge_lengths = edge_lengths[np.any(edges == node_index, axis=1)]
        assert np.max(incident_edge_lengths) <= 0.5 * max_size + 1e-12


@pytest.mark.parametrize(
    ("length_unit", "scale", "show_mm_grid"),
    [
        ("mm", 1e3, False),
        ("m", 1.0, False),
        ("mm", 1e3, True),
        ("m", 1.0, True),
    ],
)
def test_plot_winding_scheme_draws_geometry_labels_and_optional_mm_grid(
    length_unit, scale, show_mm_grid
):
    primary = RoundConductor("primary_wire", radius=0.001)
    secondary = RoundConductor("secondary_wire", radius=0.001)
    windings = (
        WindingDefinition("primary", primary, turns=2),
        WindingDefinition("secondary", secondary, turns=1, turn_insulation=0.0005),
    )
    insulation = InsulationSpec(
        c2w_left=0.001,
        c2w_right=0.001,
        c2w_top=0.001,
        c2w_bottom=0.001,
        w2w_matrix=[[0.0005, 0.0005], [0.0005, 0.0005]],
    )
    layout = RadialStack(
            sections=(
                WindingSection("primary", conductor_count=2, layers=1),
                WindingSection("secondary", conductor_count=2, parallel_paths=2, layers=1),
        ),
        split_ins=0.001,
    ).layout(core_area=100e-6, windings=windings, insulation=insulation)
    component = layout.build_model()

    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    canvas = FigureCanvasAgg(fig)
    ax.set_aspect("equal", adjustable="datalim")
    if show_mm_grid:
        plot_winding_scheme(
            component, ax=ax, length_unit=length_unit, show_mm_grid=True
        )
    else:
        plot_winding_scheme(component, ax=ax, length_unit=length_unit)
    try:
        canvas.draw()
        assert [text.get_text() for text in ax.texts] == ["p1", "p2", "s1", "s1"]
        assert len(ax.patches) == 6
        assert ax.get_xlabel() == f"r [{length_unit}]"
        assert ax.get_ylabel() == f"z [{length_unit}]"
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
        assert ax.spines["left"].get_visible()
        assert ax.spines["bottom"].get_visible()
        if show_mm_grid:
            grid_spacing = scale * 1e-3
            for axis in (ax.xaxis, ax.yaxis):
                locations = axis.get_minorticklocs()
                assert len(locations) > 1
                assert np.allclose(
                    np.diff(locations) / grid_spacing,
                    np.round(np.diff(locations) / grid_spacing),
                )
                assert all(tick.gridline.get_visible() for tick in axis.get_minor_ticks())
        else:
            assert all(
                not tick.gridline.get_visible()
                for axis in (ax.xaxis, ax.yaxis)
                for tick in axis.get_minor_ticks()
            )
        core_corners = component.geometry.core.corners
        assert ax.get_xlim() == pytest.approx(
            (min(point[0] for point in core_corners) * scale,
             max(point[0] for point in core_corners) * scale)
        )
        assert ax.get_ylim() == pytest.approx(
            (min(point[1] for point in core_corners) * scale,
             max(point[1] for point in core_corners) * scale)
        )
        right_edge, middle = ax.transData.transform(
            (ax.get_xlim()[1], sum(ax.get_ylim()) / 2)
        )
        pixels = np.asarray(canvas.buffer_rgba())
        row = round(pixels.shape[0] - middle)
        assert pixels[row, int(right_edge) + 1:int(right_edge) + 3, 0].min() < 160
    finally:
        plt.close(ax.figure)


def test_winding_section_requires_explicit_conductor_count():
    with pytest.raises(TypeError, match="unexpected keyword argument 'turns'"):
        WindingSection("secondary", turns=1, parallel_paths=2)
    with pytest.raises(ValueError, match="conductor_count must be a positive integer"):
        WindingSection("secondary", conductor_count=1.5, parallel_paths=2)


def test_chamber_assignment_rejects_wrong_turn_total_and_mismatched_paths():
    core = small_core()
    insulation = InsulationSpec(
        c2w_left=0.001, c2w_right=0.001, c2w_bottom=0.001, c2w_top=0.001,
    )
    root = initial_chamber(core, insulation)
    left, right = split_chamber(root, split_dir="horizontal", count=2, split_ins=0.001)
    winding = WindingDefinition("primary", RoundConductor("wire", radius=0.001), 3)

    with pytest.raises(ValueError, match="expected 3"):
        build_chambered_model(
            core=core,
            windings=(winding,),
            root_chamber=root,
            assignments=(
                ChamberWindingAssignment(left, "primary", conductor_count=1),
                ChamberWindingAssignment(right, "primary", conductor_count=1),
            ),
            insulation=insulation,
        )
    with pytest.raises(ValueError, match="parallel_paths must match"):
        build_chambered_model(
            core=core,
            windings=(winding,),
            root_chamber=root,
            assignments=(
                ChamberWindingAssignment(left, "primary", conductor_count=1, parallel_paths=1),
                ChamberWindingAssignment(right, "primary", conductor_count=4, parallel_paths=2),
            ),
            insulation=insulation,
        )


def test_every_leaf_chamber_requires_an_assignment():
    core = small_core()
    insulation = InsulationSpec(c2w_left=0.001, c2w_right=0.001)
    root = initial_chamber(core, insulation)
    left, _right = split_chamber(root, split_dir="horizontal", count=2, split_ins=0.001)
    with pytest.raises(ValueError, match="leaf chambers need winding assignments"):
        build_chambered_model(
            core=core,
            windings=(WindingDefinition("primary", RoundConductor("wire", radius=0.001), 1),),
            root_chamber=root,
            assignments=(ChamberWindingAssignment(left, "primary", conductor_count=1),),
            insulation=insulation,
        )


def test_serpentine_progression_and_location_modes_generate_bundle_centers():
    core = small_core()
    insulation = InsulationSpec(
        c2w_left=0.001, c2w_right=0.001, c2w_bottom=0.001, c2w_top=0.001,
    )
    chamber = initial_chamber(core, insulation)
    model = build_chambered_model(
        core=core,
        windings=(WindingDefinition("primary", RoundConductor("wire", radius=0.001), 7),),
        root_chamber=chamber,
        assignments=(ChamberWindingAssignment(
            chamber,
            "primary",
            conductor_count=7,
            h_loc=Align.Left,
            v_loc=Align.Bot,
            start=WindingStart.Bottom,
        ),),
        insulation=insulation,
    )

    centers = [turn.center for turn in model.windings[0].turns]
    assert [center[0] for center in centers] == pytest.approx([0.012] * 3 + [0.014] * 3 + [0.016])
    assert [center[1] for center in centers[:3]] == pytest.approx([-.002, 0.0, 0.002])
    assert [center[1] for center in centers[3:6]] == pytest.approx([0.002, 0.0, -.002])

    distributed = build_chambered_model(
        core=core,
        windings=(WindingDefinition(
            "secondary", RectangularConductor("bar", width=0.001, rectangular_height=0.001), 7,
        ),),
        root_chamber=chamber,
        assignments=(ChamberWindingAssignment(
            chamber,
            "secondary",
            conductor_count=7,
            h_loc=Distribute.Horizontally,
            v_loc=Distribute.Vertically,
        ),),
        insulation=insulation,
    )
    assert distributed.conductors[0].shape == "rectangular"
    assert len({turn.center[0] for turn in distributed.windings[0].turns}) == 2


@pytest.mark.parametrize(
    ("layout", "secondary_paths", "interwinding_insulation"),
    [("concentric", 3, 0.001), ("concentric", 2, 0.001), ("vertical", 3, 0.0005)],
)
def test_d_series_notebook_chamber_layouts_fit(
    layout, secondary_paths, interwinding_insulation,
):
    core = core_for_window(
        core_area=301.23e-6,
        window_outer_radius=0.028,
        window_half_height=0.015,
    )
    insulation = InsulationSpec(
        c2w_left=0.0019,
        c2w_right=0.003,
        c2w_top=0.0019,
        c2w_bottom=0.0019,
        w2w_matrix=[
            [0.0005, interwinding_insulation],
            [interwinding_insulation, 0.0005],
        ],
    )
    root = initial_chamber(core, insulation)
    split_direction = "vertical" if layout == "vertical" else "horizontal"
    primary_chamber, secondary_chamber = split_chamber(
        root,
        split_dir=split_direction,
        count=2,
        split_ins=interwinding_insulation,
    )
    primary = WindingDefinition(
        "primary",
        RoundConductor("primary_litz", radius=0.00275 / 2, construction="litz",
                       strands=400, strand_diameter=0.0001),
        8,
        turn_insulation=0.0005,
    )
    secondary = WindingDefinition(
        "secondary",
        RoundConductor("secondary_litz", radius=0.00275 / 2, construction="litz",
                       strands=400, strand_diameter=0.0001),
        2,
        turn_insulation=0.0005,
    )
    component = build_chambered_model(
        core=core,
        windings=(primary, secondary),
        root_chamber=root,
        assignments=(
            ChamberWindingAssignment(
                primary_chamber,
                "primary",
                conductor_count=8,
                h_loc=Align.Center if layout == "vertical" else Align.Left,
            ),
            ChamberWindingAssignment(
                secondary_chamber,
                "secondary",
                conductor_count=2 * secondary_paths,
                parallel_paths=secondary_paths,
                h_loc=Align.Center if layout == "vertical" else Align.Right,
            ),
        ),
        insulation=insulation,
    )

    assert [circuit.turns for circuit in component.circuits] == [8, 2]
    assert [len(winding.turns) for winding in component.windings] == [
        8,
        2 * secondary_paths,
    ]


def test_radial_stack_derives_d2_window_and_orders_primary_inside_secondary():
    insulation = InsulationSpec(
        c2w_left=0.0019,
        c2w_right=0.003,
        c2w_top=0.0019,
        c2w_bottom=0.0019,
        w2w_matrix=[[0.0005, 0.001], [0.001, 0.0005]],
    )
    primary = WindingDefinition(
        "primary", RoundConductor("primary", radius=0.00275 / 2), 8,
    )
    secondary = WindingDefinition(
        "secondary", RoundConductor("secondary", radius=0.00275 / 2), 2,
    )
    layout = RadialStack(
        sections=(
            WindingSection("primary", conductor_count=8, layers=1, h_loc=Align.Left),
            WindingSection(
                "secondary", conductor_count=4, parallel_paths=2, layers=1,
                h_loc=Align.Right,
            ),
        ),
        split_ins=0.001,
    ).layout(
        core_area=301.23e-6,
        windings=(primary, secondary),
        insulation=insulation,
    )

    assert layout.scheme == "radial_inside_to_outside"
    assert layout.chamber_width_m == pytest.approx(0.0065)
    assert layout.chamber_height_m == pytest.approx(0.0255)
    assert layout.window_outer_radius_m == pytest.approx(
        (301.23e-6 / 3.141592653589793) ** 0.5 + 0.0019 + 0.0065 + 0.003
    )
    assert layout.window_height_m == pytest.approx(0.0293)
    assert layout.assignments[0].chamber.r_max < layout.assignments[1].chamber.r_min
    component = layout.build_model()
    assert [turn.center[0] for turn in component.windings[0].turns] == sorted(
        turn.center[0] for turn in component.windings[0].turns
    )


def test_axial_stack_derives_d3_window_with_primary_above_secondary():
    insulation = InsulationSpec(
        c2w_left=0.0019,
        c2w_right=0.003,
        c2w_top=0.0019,
        c2w_bottom=0.0019,
        w2w_matrix=[[0.0005, 0.0005], [0.0005, 0.0005]],
    )
    primary = WindingDefinition(
        "primary", RoundConductor("primary", radius=0.00275 / 2), 8,
    )
    secondary = WindingDefinition(
        "secondary", RoundConductor("secondary", radius=0.00275 / 2), 2,
    )
    layout = AxialStack(
        sections=(
            WindingSection("primary", conductor_count=8, layers=2, h_loc=Align.Center),
            WindingSection(
                "secondary", conductor_count=6, parallel_paths=3, layers=2,
                h_loc=Align.Center,
            ),
        ),
        split_ins=0.0005,
    ).layout(
        core_area=301.23e-6,
        windings=(primary, secondary),
        insulation=insulation,
    )

    assert layout.scheme == "axial_top_to_bottom"
    assert layout.chamber_width_m == pytest.approx(0.006)
    assert layout.chamber_height_m == pytest.approx(0.02225)
    assert layout.window_height_m == pytest.approx(0.02605)
    component = layout.build_model()
    primary_z = [turn.center[1] for turn in component.windings[0].turns]
    secondary_z = [turn.center[1] for turn in component.windings[1].turns]
    assert min(primary_z) > max(secondary_z)
    assert [assignment.layers for assignment in layout.assignments] == [2, 2]