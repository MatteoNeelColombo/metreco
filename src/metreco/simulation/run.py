"""High-level simulation runner that wires together all components."""

from __future__ import annotations

import time
from pathlib import Path

import opengate as gate

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.simulation.scanner import build_scanner
from metreco.simulation.sources import (
    add_cylinder_source,
    add_gamma_line_source,
    add_gamma_point_source,
    add_line_source,
    add_na22_sphere_source,
    add_na22_sphere_line_source,
    add_nema_source,
    add_nema_topi_source,
    add_point_source,
    add_sphere_line_source,
    add_zr89_sphere_source,
    add_zr89_sphere_line_source,
)
from metreco.simulation.digitizer import add_digitizer_chain

s = gate.g4_units.s

# (factory, name of the activity kwarg the factory expects).
# nema / nema_topi take the total background activity, the rest take per-source activity.
SOURCE_FACTORIES: dict[str, tuple[callable, str]] = {
    "point":        (add_point_source,       "activity_bq"),
    "point_gamma":  (add_gamma_point_source, "activity_bq"),
    "gamma_line":   (add_gamma_line_source,  "activity_bq"),
    "line":         (add_line_source,        "activity_bq"),
    "cylinder":     (add_cylinder_source,    "activity_bq"),
    "nema":         (add_nema_source,        "bg_activity_bq"),
    "nema_topi":    (add_nema_topi_source,   "bg_activity_bq"),
    "sphere_line":  (add_sphere_line_source, "activity_bq"),
    "sphere_na22":  (add_na22_sphere_source, "activity_bq"),
    "sphere_na22_line": (add_na22_sphere_line_source, "activity_bq"),
    "sphere_zr89":  (add_zr89_sphere_source, "activity_bq"),
    "sphere_zr89_line": (add_zr89_sphere_line_source, "activity_bq"),
}


def build_and_run(
    name: str,
    run_id: int = 0,
    source_type: str = "point",
    source_kwargs: dict | None = None,
    activity_bq: float = 100_000,
    duration_s: float = 0.1,
    config: ScannerConfig = DEFAULT_CONFIG,
    n_threads: int = 1,
    physics_list: str | None = None,
    save_hits: bool = False,
    seed: int | str = "auto",
) -> Path:
    """Build and run a full PET simulation.

    GATE emits raw singles only; energy blurring, timing blurring, energy-window
    selection, coincidence sorting, and IC recovery are handled downstream by
    :mod:`metreco.common.io.coincidence_processor`.

    Parameters
    ----------
    name : str
        Simulation name. Output goes to data/raw/sim/{name}/ under the current
        directory.
    run_id : int
        Run index. Output file:
        data/raw/sim/{name}/{name}_{run_id:02d}_raw_singles.root.
    source_type : "point", "point_gamma", "gamma_line", "cylinder", "line", "nema", "nema_topi", "sphere_line", "sphere_na22", "sphere_na22_line", "sphere_zr89", "sphere_zr89_line"
    source_kwargs : extra kwargs for the source factory
    activity_bq : source activity in Bq
    duration_s : simulation duration in seconds
    config : ScannerConfig
    n_threads : number of threads (raw-singles output is thread-safe, since
        coincidences are sorted afterwards).
    physics_list : optional override for the Geant4 physics list.
    seed : Geant4 random seed. "auto" (the default) lets Geant4 draw one; pass
        an int to reproduce a run exactly. Either way the seed actually used is
        written to `{prefix}_seed.txt` next to the ROOT file, so an "auto" run
        can be replayed.

    Returns
    -------
    output_path : path to the raw-singles ROOT file.
    """
    if source_kwargs is None:
        source_kwargs = {}

    t_start = time.time()
    # Output layout: data/raw/sim/{sim_name}/
    sim_dir = Path("data") / "raw" / "sim" / name
    sim_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = f"{name}_{run_id:02d}"

    sim = gate.Simulation()
    sim.number_of_threads = n_threads
    sim.random_seed = seed
    sim.progress_bar = True
    sim.output_dir = str(sim_dir)
    # Geant4's overlap check is off for speed, so nothing at runtime would
    # notice a crystal poking through its submodule — Geant4 tracks through the
    # overlap and mis-assigns deposits at the boundary, silently. The prototype
    # has 17.5 um of slack per side (15*1.6 + 1.53 = 25.53 mm of crystals in a
    # 51.13/2 = 25.565 mm submodule), and module_size_trans_mm,
    # crystal_pitch_trans_mm and crystals_per_submodule_trans are all reachable
    # from a sim YAML. Check the arithmetic instead, which costs nothing.
    _span = ((config.crystals_per_submodule_trans - 1) * config.crystal_pitch_trans_mm
             + config.crystal_size_trans_mm)
    _sub_width = config.module_size_trans_mm / 2
    if _span > _sub_width:
        raise ValueError(
            f"The crystal grid spans {_span:.3f} mm transaxially but a submodule "
            f"is {_sub_width:.3f} mm wide: the crystals would stick out through "
            "the submodule wall, and with check_volumes_overlap off Geant4 would "
            "track through the overlap and mis-assign deposits at the boundary "
            "rather than complain. Check crystals_per_submodule_trans, "
            "crystal_pitch_trans_mm, crystal_size_trans_mm and "
            "module_size_trans_mm."
        )
    sim.check_volumes_overlap = False

    # World
    sim.world.size = [500 * gate.g4_units.mm] * 3
    sim.world.material = "G4_AIR"

    # Physics. Na-22 needs ion transport + radioactive decay; EM-only lists
    # don't track G4GenericIon so the ion never moves/decays.
    if physics_list is not None:
        sim.physics_manager.physics_list_name = physics_list
        if source_type in ("sphere_na22", "sphere_na22_line", "sphere_zr89", "sphere_zr89_line"):
            sim.physics_manager.enable_decay = True
    elif source_type in ("sphere_na22", "sphere_na22_line", "sphere_zr89", "sphere_zr89_line"):
        # G4EmStandardPhysics_option4 + decay tracks ions, positrons, and prompt γ
        # without needing the gamma-nuclear data, which is negligible below 2 MeV.
        sim.physics_manager.physics_list_name = "G4EmStandardPhysics_option4"
        sim.physics_manager.enable_decay = True
    else:
        sim.physics_manager.physics_list_name = "G4EmStandardPhysics_option4"

    # Scanner geometry
    crystal = build_scanner(sim, config)

    # Source
    try:
        factory, activity_kw = SOURCE_FACTORIES[source_type]
    except KeyError:
        raise ValueError(
            f"Unknown source type: {source_type!r}. "
            f"Valid types: {sorted(SOURCE_FACTORIES)}"
        ) from None
    factory(sim, **{activity_kw: activity_bq}, **source_kwargs)

    # Digitizer: GATE emits raw singles only; Python handles the rest.
    # If save_hits=True, an additional {file_prefix}_hits.root is produced with per-hit
    # ProcessDefinedStep + EventPosition — needed for Compton error-budget analysis.
    raw_singles_filename = f"{file_prefix}_raw_singles.root"
    hits_filename = f"{file_prefix}_hits.root" if save_hits else None
    add_digitizer_chain(sim, crystal, raw_singles_filename=raw_singles_filename,
                        hits_filename=hits_filename)

    # Stats
    stats = sim.add_actor("SimulationStatisticsActor", "stats")
    stats.output_filename = f"{file_prefix}_stats.txt"

    # Timing
    sim.run_timing_intervals = [[0, duration_s * s]]

    t_setup = time.time() - t_start
    print(f"[timing] Setup: {t_setup:.1f}s")

    # Run
    t0 = time.time()
    sim.run()
    t_sim = time.time() - t0
    print(f"[timing] GATE simulation: {t_sim:.1f}s")

    # The seed is only knowable after the run when it was "auto" (Geant4 draws
    # it internally). Recording it is what makes a Monte Carlo run repeatable.
    used_seed = getattr(sim, "current_random_seed", None)
    if used_seed is not None:
        (sim_dir / f"{file_prefix}_seed.txt").write_text(f"{used_seed}\n")
        print(f"Random seed: {used_seed} (recorded in {file_prefix}_seed.txt)")

    raw_path = sim_dir / raw_singles_filename
    if not raw_path.exists():
        # GATE writes no ROOT at all when the run produced no single (a handful
        # of decays can leave every crystal untouched). Announcing only the path
        # would read as success.
        print(f"WARNING: no singles were recorded; {raw_path} was not written. "
              f"Check activity_bq * duration_s and the source geometry.")
    t_total = time.time() - t_start
    print(f"[timing] Total: {t_total:.1f}s")
    print(f"Raw singles: {raw_path}")
    print(f"Next step: extract the listmodes with 'metreco extract -c <config>', "
          f"where the config has io.raw_dir: {sim_dir}")
    print("  ('metreco extract --write-template <config>' writes a complete one).")
    return raw_path
