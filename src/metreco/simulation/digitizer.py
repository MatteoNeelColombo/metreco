"""Digitizer chain for PET simulation (raw-singles output only).

GATE emits *raw singles* (post-adder, pre-blur, pre-energy-window). All
downstream digitization — energy blurring, timing blurring, energy-window
selection, coincidence sorting, and IC recovery — happens in Python via
:mod:`metreco.common.io.coincidence_processor`. The Python side has access to
the ground-truth time and energy of every single, which is what makes IC
recovery possible.

Rationale: GATE's ``CoincidenceSorterActor`` is single-thread only and cannot
emit the 3-single clusters needed for IC recovery. A single digitizer in
Python has neither limitation.
"""

from __future__ import annotations

import opengate as gate


def add_digitizer_chain(
    sim: gate.Simulation,
    crystal_volume,
    raw_singles_filename: str,
    hits_filename: str | None = None,
) -> str:
    """Attach a minimal GATE digitizer chain: Hits → Adder → raw singles ROOT.

    Parameters
    ----------
    sim : opengate.Simulation
    crystal_volume : the crystal volume from :func:`build_scanner`
    raw_singles_filename : output ROOT filename for the raw singles stream.
    hits_filename : if given, also write the per-step Hits tree to this filename.
        Needed for the ``cx_truth_vertices`` extraction option and to analyse the
        Compton angular error, which needs per-hit positions, process names and
        the source position (``EventPosition``). Hits take much more disk space
        than singles. Default None = no hits on disk.

    Returns
    -------
    raw_singles_filename : echoed back for caller convenience.
    """
    save_hits = hits_filename is not None

    # Hits collection. If save_hits, write to disk with the extra attributes of
    # the Compton truth (process name, source position).
    hc = sim.add_actor("DigitizerHitsCollectionActor", "Hits")
    hc.attached_to = crystal_volume
    hc.authorize_repeated_volumes = True
    base_attrs = [
        "EventID",
        "PostPosition",
        "TotalEnergyDeposit",
        "PreStepUniqueVolumeID",
        "GlobalTime",
    ]
    if save_hits:
        hc.output_filename = hits_filename
        hc.write_to_disk = True
        # TrackID + ParentID disambiguate hits from the same decay EventID that belong
        # to different primary photons (critical for multi-γ decays like Zr-89, I-124).
        hc.attributes = base_attrs + [
            "ProcessDefinedStep",
            "EventPosition",
            "TrackID",
            "ParentID",
            "KineticEnergy",
        ]
    else:
        hc.output_filename = raw_singles_filename  # unused but required by GATE
        hc.write_to_disk = False
        hc.attributes = base_attrs

    # Adder: one single per event and crystal, with the summed energy and the
    # energy-weighted centroid of the step positions.
    #
    # The centroid is what a real readout measures: the crystal is read through
    # the light it emits, light is proportional to the deposited energy, and two
    # interactions in one crystal cannot be resolved. GATE's alternative,
    # "EnergyWinnerPosition" (position of the largest deposit), is information
    # that no electronics has. Only the depth derived from this position is used
    # downstream: the transverse coordinates are those of the crystal centre.
    #
    # Output is written directly to disk, with no further GATE-side processing.
    adder = sim.add_actor("DigitizerAdderActor", "Singles")
    adder.input_digi_collection = "Hits"
    adder.attached_to = crystal_volume
    adder.authorize_repeated_volumes = True
    adder.policy = "EnergyWeightedCentroidPosition"
    adder.output_filename = raw_singles_filename
    adder.write_to_disk = True
    if save_hits:
        adder.skip_attributes = [
            "ProcessDefinedStep", "EventPosition", "TrackID", "ParentID", "KineticEnergy",
        ]

    return raw_singles_filename
