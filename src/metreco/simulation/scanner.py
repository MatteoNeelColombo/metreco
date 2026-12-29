"""Build the MET PET scanner geometry in an OpenGATE simulation.

All dimensions are derived from ScannerConfig so the simulation
geometry always matches the reconstruction geometry.
"""

from __future__ import annotations

import opengate as gate

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG

mm = gate.g4_units.mm
gcm3 = gate.g4_units.g_cm3


def build_scanner(
    sim: gate.Simulation,
    config: ScannerConfig = DEFAULT_CONFIG,
) -> gate.geometry.volumes.BoxVolume:
    """Add the full cylindrical PET scanner to a simulation.

    Parameters
    ----------
    sim : opengate.Simulation
    config : ScannerConfig

    Returns
    -------
    crystal : the crystal volume (needed by digitizer actors)
    """
    # --- Materials ---
    # LYSO:Ce — Lu1.8Y0.2SiO5 doped with Ce, density 7.1 g/cm³
    sim.volume_manager.material_database.add_material_weights(
        "LYSO",
        ["Lu", "Y", "Si", "O", "Ce"],
        [0.7144, 0.0403, 0.0637, 0.1814, 0.0002],
        7.1 * gcm3,
    )

    # --- Cylindrical envelope ---
    # rmin/rmax must fully contain the rotated head boxes including tangential extent
    rmin = (config.scanner_radius_mm - config.crystal_thickness_mm / 2 - 5.0) * mm
    rmax = (config.scanner_radius_mm + config.crystal_thickness_mm + 5.0) * mm
    half_axial = (config.module_size_axial_mm / 2.0 + 1.0) * mm

    pet = sim.add_volume("Tubs", "cylindricalPET")
    pet.rmin = rmin
    pet.rmax = rmax
    pet.dz = half_axial
    pet.material = "G4_AIR"

    # --- Head (rsector) ---
    head = sim.add_volume("Box", "head")
    head.mother = "cylindricalPET"
    head.size = [
        config.crystal_thickness_mm * mm,
        config.module_size_trans_mm * mm,
        config.module_size_axial_mm * mm,
    ]
    head.material = "G4_AIR"

    translations, rotations = gate.geometry.utility.get_circular_repetition(
        config.n_sectors,
        [config.scanner_radius_mm * mm, 0, 0],
        start_angle_deg=0,
        axis=[0, 0, 1],
    )
    head.translation = translations
    head.rotation = rotations

    # --- Module (single per head) ---
    module = sim.add_volume("Box", "module")
    module.mother = "head"
    module.size = head.size.copy()
    module.translation = [0, 0, 0]
    module.material = "G4_AIR"

    # --- Submodule (2×2 per module) ---
    sub_spacing_trans = config.module_size_trans_mm / config.n_submodules_trans
    sub_spacing_axial = config.module_size_axial_mm / config.n_submodules_axial
    # Submodule box must fit within the spacing to avoid overlap
    sub_size_trans = sub_spacing_trans
    sub_size_axial = sub_spacing_axial

    submodule = sim.add_volume("Box", "submodule")
    submodule.mother = "module"
    submodule.size = [
        config.crystal_thickness_mm * mm,
        sub_size_trans * mm,
        sub_size_axial * mm,
    ]
    submodule.material = "G4_AIR"
    submodule.translation = gate.geometry.utility.get_grid_repetition(
        size=[1, config.n_submodules_trans, config.n_submodules_axial],
        spacing=[0, sub_spacing_trans * mm, sub_spacing_axial * mm],
    )

    # --- Crystal (16×16 per submodule) ---
    crystal = sim.add_volume("Box", "crystal")
    crystal.mother = "submodule"
    crystal.size = [
        config.crystal_thickness_mm * mm,
        config.crystal_size_trans_mm * mm,
        config.crystal_size_axial_mm * mm,
    ]
    crystal.material = "LYSO"
    crystal.translation = gate.geometry.utility.get_grid_repetition(
        size=[
            1,
            config.crystals_per_submodule_trans,
            config.crystals_per_submodule_axial,
        ],
        spacing=[
            0,
            config.crystal_pitch_trans_mm * mm,
            config.crystal_pitch_axial_mm * mm,
        ],
    )

    return crystal
