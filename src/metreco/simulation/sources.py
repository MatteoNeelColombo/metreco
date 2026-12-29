"""Factory functions for the simulation sources.

Back-to-back 511 keV pairs (point, line, cylinder, sphere and phantom sources),
monoenergetic single photons (``add_gamma_*``) and Na-22 or Zr-89 ion decays.
"""

from __future__ import annotations

import opengate as gate

mm = gate.g4_units.mm
keV = gate.g4_units.keV
Bq = gate.g4_units.Bq


def _configure_b2b(source: gate.sources.generic.GenericSource, activity_bq: float):
    """Apply common back-to-back settings."""
    source.particle = "back_to_back"
    source.energy.type = "mono"
    source.energy.mono = 511 * keV
    source.direction.type = "iso"
    source.activity = activity_bq * Bq


def add_point_source(
    sim: gate.Simulation,
    position_mm: tuple[float, float, float] = (0, 0, 0),
    activity_bq: float = 100_000,
    name: str = "point_source",
) -> gate.sources.generic.GenericSource:
    """Add a point source emitting back-to-back 511 keV gammas."""
    source = sim.add_source("GenericSource", name)
    _configure_b2b(source, activity_bq)
    source.position.type = "point"
    source.position.translation = [p * mm for p in position_mm]
    return source


def add_line_source(
    sim: gate.Simulation,
    positions_mm: list[tuple[float, float, float]],
    activity_bq: float = 100_000,
) -> list[gate.sources.generic.GenericSource]:
    """Add multiple point sources (e.g. along a line)."""
    sources = []
    for i, pos in enumerate(positions_mm):
        s = add_point_source(sim, pos, activity_bq, name=f"source_{i}")
        sources.append(s)
    return sources


def add_nema_source(
    sim: gate.Simulation,
    bg_radius_mm: float = 80.0,
    bg_half_height_mm: float = 24.0,
    sphere_diameters_mm: list[float] | None = None,
    sphere_orbit_radius_mm: float = 51.0,
    sphere_ratio: float = 4.0,
    lung_diameter_mm: float = 0.0,
    lung_half_height_mm: float = 0.0,
    bg_activity_bq: float = 100_000,
    name: str = "nema",
) -> list[gate.sources.generic.GenericSource]:
    """Add a NEMA IEC-like phantom: background cylinder + hot spheres + cold lung insert.

    NO ATTENUATING MEDIUM. Every volume built here is G4_AIR; they exist only to
    confine the activity distribution. There is no water, no plastic, and no lung
    material — so a scatter-fraction or attenuation-correction study run on this
    phantom measures the detector's own scatter, and a CRC measured here will not
    transfer to the physical phantom.

    Spheres are evenly spaced in a circle at z=0. The lung insert is a
    cold cylinder at the center (activity = 0).

    Parameters
    ----------
    bg_radius_mm : background cylinder radius
    bg_half_height_mm : background cylinder half-height
    sphere_diameters_mm : list of sphere diameters (default: [9, 12, 15, 20, 25, 33])
    sphere_orbit_radius_mm : radius of the circle on which sphere centers sit
    sphere_ratio : activity ratio sphere/background (e.g. 4.0 = 4x hotter)
    lung_diameter_mm : diameter of the cold lung insert (0 = no insert)
    lung_half_height_mm : half-height of the lung insert (0 = same as bg); no
        other value is supported
    bg_activity_bq : activity of the full background cylinder in Bq; with a lung
        insert the emitted activity is reduced by the volume of the insert
    """
    import numpy as np

    if sphere_diameters_mm is None:
        sphere_diameters_mm = [9.0, 12.0, 15.0, 20.0, 25.0, 33.0]

    lung_r = lung_diameter_mm / 2.0
    if lung_half_height_mm <= 0:
        lung_half_height_mm = bg_half_height_mm
    if lung_r > 0 and lung_half_height_mm != bg_half_height_mm:
        # The confinement volume below is an annulus over the FULL cylinder
        # height, so a partial-height insert cannot be built. Accepting one would
        # give a full-height hole with a wrong annulus concentration, and a
        # ground truth (cold only over |z| <= lung_half_height_mm) with activity
        # where GATE emits none.
        raise NotImplementedError(
            f"lung_half_height_mm={lung_half_height_mm} differs from "
            f"bg_half_height_mm={bg_half_height_mm}, but the cold insert is built "
            "as a full-height annulus: a partial-height insert would need a "
            "second confinement volume, and the ground truth would have to match "
            "it. Leave lung_half_height_mm at 0 (= full height)."
        )

    sources = []

    if lung_r > 0:
        # Background with hole: annular cylinder (rmin=lung_r, rmax=bg_radius)
        bg_volume_full = np.pi * bg_radius_mm**2 * (2 * bg_half_height_mm)
        lung_volume = np.pi * lung_r**2 * (2 * lung_half_height_mm)
        bg_volume = bg_volume_full - lung_volume
        bg_concentration = bg_activity_bq / bg_volume_full  # keep same concentration
        bg_activity_annular = bg_concentration * bg_volume

        # Annular confinement volume
        annular_vol = sim.add_volume("Tubs", f"{name}_bg_vol")
        annular_vol.rmin = lung_r * mm
        annular_vol.rmax = bg_radius_mm * mm
        annular_vol.dz = bg_half_height_mm * mm
        annular_vol.material = "G4_AIR"

        # Box source confined to annulus
        bg_src = sim.add_source("GenericSource", f"{name}_bg")
        _configure_b2b(bg_src, bg_activity_annular)
        bg_src.position.type = "box"
        d = 2 * bg_radius_mm * mm
        h = 2 * bg_half_height_mm * mm
        bg_src.position.size = [d, d, h]
        bg_src.position.confine = f"{name}_bg_vol"
        sources.append(bg_src)
    else:
        # Simple background cylinder (no lung insert)
        bg_src = add_cylinder_source(
            sim,
            radius_mm=bg_radius_mm,
            half_height_mm=bg_half_height_mm,
            activity_bq=bg_activity_bq,
            name=f"{name}_bg",
        )
        sources.append(bg_src)
        bg_volume_full = np.pi * bg_radius_mm**2 * (2 * bg_half_height_mm)
        bg_concentration = bg_activity_bq / bg_volume_full

    # Hot spheres — extra activity on top of background
    n_spheres = len(sphere_diameters_mm)
    for i, diam in enumerate(sphere_diameters_mm):
        angle = 2 * np.pi * i / n_spheres
        cx = sphere_orbit_radius_mm * np.cos(angle)
        cy = sphere_orbit_radius_mm * np.sin(angle)
        r = diam / 2.0

        sphere_volume = (4 / 3) * np.pi * r**3
        extra_concentration = bg_concentration * (sphere_ratio - 1)
        sphere_activity = extra_concentration * sphere_volume

        src = sim.add_source("GenericSource", f"{name}_sphere_{i}")
        _configure_b2b(src, sphere_activity)
        src.position.type = "sphere"
        src.position.radius = r * mm
        src.position.translation = [cx * mm, cy * mm, 0]
        sources.append(src)

    return sources


def add_nema_topi_source(
    sim: gate.Simulation,
    body_radius_mm: float = 15.0,
    section_half_height_mm: float = 10.0,
    cold_insert_diameter_mm: float = 8.0,
    cold_insert_orbit_radius_mm: float = 7.0,
    cold_ratio: float = 4.0,
    rod_diameters_mm: list[float] | None = None,
    rod_orbit_radius_mm: float = 8.0,
    bg_activity_bq: float = 100_000,
    name: str = "nema_topi",
) -> list[gate.sources.generic.GenericSource]:
    """Add a small-animal (mouse-sized) NEMA-like phantom: two axial sections of
    a cylinder, 30 mm in diameter and 40 mm long by default.

    Section A (z<0) — cold contrast: background with two cold inserts
    (one at zero activity, one at bg/ratio).
    Section B (z>0) — hot resolution: 5 hot rods (diameters 1-5 mm) in a cold surround.

    NO ATTENUATING MEDIUM: every volume here is G4_AIR, including the ones named
    ``_water_insert`` and the "PMMA" surround. The names describe the physical
    phantom being mimicked, not the material Geant4 tracks through — the volumes
    only shape where the activity sits. See add_nema_source above.

    Daughter volumes are used so that the background source confined to
    section A automatically excludes the cold insert regions (Geant4
    navigation: points inside a daughter are not inside the mother).

    Parameters
    ----------
    body_radius_mm : phantom body radius (default 15 = diameter 30)
    section_half_height_mm : half-height of each section (default 10 → 20 mm each, 40 mm total)
    cold_insert_diameter_mm : diameter of cold inserts in section A
    cold_insert_orbit_radius_mm : distance of insert centres from axis
    cold_ratio : background-to-water activity ratio (e.g. 4.0)
    rod_diameters_mm : list of rod diameters for section B (default [1,2,3,4,5])
    rod_orbit_radius_mm : distance of rod centres from axis
    bg_activity_bq : total activity if the full section A volume were at bg concentration
    """
    import numpy as np

    if rod_diameters_mm is None:
        rod_diameters_mm = [1.0, 2.0, 3.0, 4.0, 5.0]

    R = body_radius_mm
    h = section_half_height_mm
    r_insert = cold_insert_diameter_mm / 2.0
    z_a = -h  # section A centre
    z_b = +h  # section B centre

    sources: list[gate.sources.generic.GenericSource] = []

    # ---- Section A: liquid isotope background with cold inserts -----------
    # Mother volume for section A
    sec_a = sim.add_volume("Tubs", f"{name}_sec_a")
    sec_a.rmin = 0
    sec_a.rmax = R * mm
    sec_a.dz = h * mm
    sec_a.translation = [0, 0, z_a * mm]
    sec_a.material = "G4_AIR"

    # Air insert (daughter of sec_a) — placed at +Y
    air_vol = sim.add_volume("Tubs", f"{name}_air_insert")
    air_vol.mother = f"{name}_sec_a"
    air_vol.rmin = 0
    air_vol.rmax = r_insert * mm
    air_vol.dz = h * mm
    air_vol.translation = [0, cold_insert_orbit_radius_mm * mm, 0]
    air_vol.material = "G4_AIR"

    # Water insert (daughter of sec_a) — placed at -Y
    water_vol = sim.add_volume("Tubs", f"{name}_water_insert")
    water_vol.mother = f"{name}_sec_a"
    water_vol.rmin = 0
    water_vol.rmax = r_insert * mm
    water_vol.dz = h * mm
    water_vol.translation = [0, -cold_insert_orbit_radius_mm * mm, 0]
    water_vol.material = "G4_AIR"

    # Activity calculations
    V_full_a = np.pi * R**2 * (2 * h)
    V_insert = np.pi * r_insert**2 * (2 * h)
    V_bg = V_full_a - 2 * V_insert
    C_bg = bg_activity_bq / V_full_a  # bg concentration

    # Background source (confined to sec_a → excludes daughter volumes)
    bg_src = sim.add_source("GenericSource", f"{name}_bg")
    _configure_b2b(bg_src, C_bg * V_bg)
    bg_src.position.type = "box"
    bg_src.position.size = [2 * R * mm, 2 * R * mm, 2 * h * mm]
    bg_src.position.translation = [0, 0, z_a * mm]
    bg_src.position.confine = f"{name}_sec_a"
    sources.append(bg_src)

    # Water insert source (activity = C_bg / ratio)
    water_src = sim.add_source("GenericSource", f"{name}_water")
    _configure_b2b(water_src, (C_bg / cold_ratio) * V_insert)
    water_src.position.type = "box"
    water_src.position.size = [2 * r_insert * mm, 2 * r_insert * mm, 2 * h * mm]
    water_src.position.translation = [0, -cold_insert_orbit_radius_mm * mm, z_a * mm]
    water_src.position.confine = f"{name}_water_insert"
    sources.append(water_src)

    # Air insert: no source (activity = 0)

    # ---- Section B: hot rods in cold PMMA ---------------------------------
    n_rods = len(rod_diameters_mm)
    for i, diam in enumerate(rod_diameters_mm):
        angle = 2 * np.pi * i / n_rods
        cx = rod_orbit_radius_mm * np.cos(angle)
        cy = rod_orbit_radius_mm * np.sin(angle)
        r_rod = diam / 2.0

        # Confinement volume
        rod_vol = sim.add_volume("Tubs", f"{name}_rod_{i}")
        rod_vol.rmin = 0
        rod_vol.rmax = r_rod * mm
        rod_vol.dz = h * mm
        rod_vol.translation = [cx * mm, cy * mm, z_b * mm]
        rod_vol.material = "G4_AIR"

        # Source (same concentration as bg)
        rod_volume = np.pi * r_rod**2 * (2 * h)
        rod_src = sim.add_source("GenericSource", f"{name}_rod_{i}")
        _configure_b2b(rod_src, C_bg * rod_volume)
        rod_src.position.type = "box"
        rod_src.position.size = [diam * mm, diam * mm, 2 * h * mm]
        rod_src.position.translation = [cx * mm, cy * mm, z_b * mm]
        rod_src.position.confine = f"{name}_rod_{i}"
        sources.append(rod_src)

    return sources


def add_sphere_line_source(
    sim: gate.Simulation,
    positions_mm: list[tuple[float, float, float]],
    diameter_mm: float = 4.0,
    activity_bq: float = 100_000,
    name: str = "spheres",
) -> list[gate.sources.generic.GenericSource]:
    """Add identical spherical sources at given positions.

    Parameters
    ----------
    positions_mm : list of (x, y, z) positions in mm.
    diameter_mm : diameter of each sphere.
    activity_bq : activity per sphere in Bq.
    """
    r = diameter_mm / 2.0
    sources = []
    for i, pos in enumerate(positions_mm):
        src = sim.add_source("GenericSource", f"{name}_{i}")
        _configure_b2b(src, activity_bq)
        src.position.type = "sphere"
        src.position.radius = r * mm
        src.position.translation = [p * mm for p in pos]
        sources.append(src)
    return sources


def add_na22_sphere_source(
    sim: gate.Simulation,
    position_mm: tuple[float, float, float] = (0, 0, 0),
    core_radius_mm: float = 1.0,
    capsule_thickness_mm: float = 2.0,
    activity_bq: float = 100_000,
    name: str = "na22_sphere",
) -> gate.sources.generic.GenericSource:
    """Spherical Na-22 source encapsulated in a PMMA shell.

    Emits real Na-22 decay (β+ endpoint 545.7 keV + prompt 1274.5 keV γ)
    via GATE ion source. Positrons traverse PMMA before annihilating, so
    the realistic positron range is contained within the capsule.
    Requires ``sim.physics_manager.enable_decay = True``.
    """
    outer_radius_mm = core_radius_mm + capsule_thickness_mm

    capsule = sim.add_volume("Sphere", f"{name}_capsule")
    capsule.rmin = 0
    capsule.rmax = outer_radius_mm * mm
    capsule.material = "G4_PLEXIGLASS"
    capsule.translation = [p * mm for p in position_mm]

    source = sim.add_source("GenericSource", name)
    source.particle = "ion 11 22"
    source.energy.type = "mono"
    source.energy.mono = 0 * keV
    source.direction.type = "iso"
    source.activity = activity_bq * Bq
    source.user_particle_life_time = 0  # force immediate ion decay (Na-22 half-life 2.6 yr would never fire in tracking)
    source.position.type = "sphere"
    source.position.radius = core_radius_mm * mm
    source.position.translation = [p * mm for p in position_mm]
    return source


def add_na22_sphere_line_source(
    sim: gate.Simulation,
    positions_mm: list[tuple[float, float, float]],
    core_radius_mm: float = 1.0,
    capsule_thickness_mm: float = 2.0,
    activity_bq: float = 100_000,
    name: str = "na22",
) -> list[gate.sources.generic.GenericSource]:
    """Several identical PMMA-encapsulated Na-22 spheres, one per position.

    ``activity_bq`` is per source, as in :func:`add_line_source`. The capsules
    must not overlap (volume overlap checks are off in ``build_and_run``).
    """
    outer = core_radius_mm + capsule_thickness_mm
    for i, a in enumerate(positions_mm):
        for b in positions_mm[i + 1:]:
            if sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5 < 2 * outer:
                raise ValueError(f"Na-22 capsules at {a} and {b} overlap "
                                 f"(outer radius {outer} mm)")
    return [
        add_na22_sphere_source(sim, tuple(pos), core_radius_mm, capsule_thickness_mm,
                               activity_bq, name=f"{name}_{i}")
        for i, pos in enumerate(positions_mm)
    ]


def add_gamma_point_source(
    sim: gate.Simulation,
    position_mm: tuple[float, float, float] = (0, 0, 0),
    energy_keV: float = 909.0,
    activity_bq: float = 100_000,
    name: str = "gamma_point",
) -> gate.sources.generic.GenericSource:
    """Monoenergetic single-photon isotropic point source.

    Unlike :func:`add_point_source` (back-to-back 511 keV pairs for PET), this emits
    ONE photon per decay at a configurable energy. Useful for isolating physics
    contributions in Compton analysis (Doppler broadening study, etc.).
    """
    source = sim.add_source("GenericSource", name)
    source.particle = "gamma"
    source.energy.type = "mono"
    source.energy.mono = energy_keV * keV
    source.direction.type = "iso"
    source.activity = activity_bq * Bq
    source.position.type = "point"
    source.position.translation = [p * mm for p in position_mm]
    return source


def add_gamma_line_source(
    sim: gate.Simulation,
    positions_mm: list[tuple[float, float, float]],
    energy_keV: float = 661.7,
    activity_bq: float = 100_000,
    name: str = "gamma",
) -> list[gate.sources.generic.GenericSource]:
    """Several monoenergetic single-photon point sources, one per position.

    ``activity_bq`` is per source and counts PHOTONS per second, not decays: for a
    line with branching ratio BR the equivalent decay activity is activity_bq / BR.
    """
    return [
        add_gamma_point_source(sim, tuple(pos), energy_keV, activity_bq, name=f"{name}_{i}")
        for i, pos in enumerate(positions_mm)
    ]


def add_zr89_sphere_source(
    sim: gate.Simulation,
    position_mm: tuple[float, float, float] = (0, 0, 0),
    core_radius_mm: float = 0.5,
    capsule_thickness_mm: float = 2.0,
    activity_bq: float = 100_000,
    name: str = "zr89_sphere",
) -> gate.sources.generic.GenericSource:
    """Spherical Zr-89 source emitting real decay via GATE ion chain, PMMA-encapsulated.

    Zr-89 (Z=40, A=89, T_{1/2}=78.4 h) decays 22.7% β+ (E_max 897 keV) and
    76.6% EC; both branches feed Y-89m which de-excites via the 909 keV γ
    (BR ≈ 99% from that level). Per decay: ~99% emit a 909 keV prompt γ;
    22.7% additionally emit a positron (→ 2×511 keV after annihilation).

    The PMMA capsule (default 2 mm thick) contains the positron range so the
    511 keV annihilation photons are emitted within ~2 mm of the decay point —
    otherwise bare positrons in air travel macroscopic distances before
    annihilating and the 511 keV photons have no well-defined source location.

    Requires ``sim.physics_manager.enable_decay = True``.
    """
    outer_radius_mm = core_radius_mm + capsule_thickness_mm

    capsule = sim.add_volume("Sphere", f"{name}_capsule")
    capsule.rmin = 0
    capsule.rmax = outer_radius_mm * mm
    capsule.material = "G4_PLEXIGLASS"
    capsule.translation = [p * mm for p in position_mm]

    source = sim.add_source("GenericSource", name)
    source.particle = "ion 40 89"
    source.energy.type = "mono"
    source.energy.mono = 0 * keV
    source.direction.type = "iso"
    source.activity = activity_bq * Bq
    source.user_particle_life_time = 0  # force immediate ion decay (half-life 78 h would not fire during tracking)
    source.position.type = "sphere"
    source.position.radius = core_radius_mm * mm
    source.position.translation = [p * mm for p in position_mm]
    return source


def add_zr89_sphere_line_source(
    sim: gate.Simulation,
    positions_mm: list[tuple[float, float, float]],
    core_radius_mm: float = 0.5,
    capsule_thickness_mm: float = 2.0,
    activity_bq: float = 100_000,
    name: str = "zr89",
) -> list[gate.sources.generic.GenericSource]:
    """Several identical PMMA-encapsulated Zr-89 spheres, one per position.

    The Zr-89 counterpart of :func:`add_na22_sphere_line_source`: ``activity_bq`` is per
    source, and the capsules must not overlap.
    """
    outer = core_radius_mm + capsule_thickness_mm
    for i, a in enumerate(positions_mm):
        for b in positions_mm[i + 1:]:
            if sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5 < 2 * outer:
                raise ValueError(f"Zr-89 capsules at {a} and {b} overlap "
                                 f"(outer radius {outer} mm)")
    return [
        add_zr89_sphere_source(sim, tuple(pos), core_radius_mm, capsule_thickness_mm,
                               activity_bq, name=f"{name}_{i}")
        for i, pos in enumerate(positions_mm)
    ]


def add_cylinder_source(
    sim: gate.Simulation,
    radius_mm: float = 25.0,
    half_height_mm: float = 20.0,
    position_mm: tuple[float, float, float] = (0, 0, 0),
    activity_bq: float = 100_000,
    name: str = "cylinder_source",
) -> gate.sources.generic.GenericSource:
    """Add a cylindrical volume source emitting back-to-back 511 keV gammas.

    Uses a box source confined to a TubsVolume to work around OpenGATE
    cylinder source limitations.
    """
    # Create confinement cylinder
    cyl = sim.add_volume("Tubs", f"{name}_vol")
    cyl.rmin = 0
    cyl.rmax = radius_mm * mm
    cyl.dz = half_height_mm * mm
    cyl.material = "G4_AIR"
    cyl.translation = [p * mm for p in position_mm]

    # Box source confined to the cylinder
    source = sim.add_source("GenericSource", name)
    _configure_b2b(source, activity_bq)
    source.position.type = "box"
    d = 2 * radius_mm * mm
    h = 2 * half_height_mm * mm
    source.position.size = [d, d, h]
    source.position.translation = [p * mm for p in position_mm]
    source.position.confine = f"{name}_vol"
    return source
