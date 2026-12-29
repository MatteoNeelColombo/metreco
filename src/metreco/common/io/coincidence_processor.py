"""Post-processing pipeline for coincidence sorting with IC recovery.

Events, for a scintillator detector read out in groups of channels:

* SC (standard coincidence): the two annihilation photons each deposit their
  energy in one crystal, in two different sectors (rsectors).
* IC (inter-crystal): one of the two photons Compton-scatters and is absorbed in
  a second crystal of the same sector, so one side has two deposits ("double IC"
  when both sides do). The two deposits are merged into one line of response.
* CX (Compton): a single photon scatters and is absorbed within one submodule.
  The two vertices and their energies define a Compton cone, used for
  Compton-camera reconstruction (e.g. CORESI).

Reads raw singles from GATE (post-adder clustering and nothing else) and
produces the PET (SC and IC) and Compton (CX) event arrays. The time blur, the
energy blur, the energy window and the coincidence sorting all happen here: GATE
applies none of them (see ``metreco.simulation.digitizer``), so the singles must
not be blurred upstream.

The order of the chain matters. The time is blurred first, because the bunches
form on the measured times; then the singles are sorted and bunched; then the
energy and the depth of interaction are each measured once per single, with a
width that depends on how the single was read out (:func:`_singles_in_cluster`),
which is only known after bunching; then the bunches are classified. Energy and
depth each draw from their own random generator, so neither changes when another
decision consumes random numbers.

Classification of a timing bunch:
    SC: exactly 2 singles, in different sectors at least ``min_sector_gap``
        apart, both inside the energy window.
    IC: exactly 3 singles, one in sector A inside the window and two in sector B
        whose energy sum is inside the window.
    Double IC: exactly 4 singles, two in each of two sectors, both sums inside
        the window.
    For IC and double IC the two sectors must also be at least
    ``min_sector_gap`` apart.
    CX: searched in every bunch of 2 or more singles, independently of the PET
        classification: two singles in the same sector and submodule whose
        energy sum is inside the window (:func:`find_cx_pairs`). CX events go to
        a separate listmode.
    Everything else is discarded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import uproot
from scipy.special import ndtr, ndtri

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.common.geometry.scanner import build_crystal_positions
from metreco.errors import ConfigError
from metreco.common.io.gate_ids import parse_opengate_volume_id, gate_ids_to_crystal_id, compute_doi_mm


def _measure_doi(
    doi_true: np.ndarray,
    sigma_mm: np.ndarray,
    thickness_mm: float,
    policy: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure the depth of interaction of every single (one draw each).

    Parameters
    ----------
    doi_true : (N,) true depth from the crystal front face, mm.
    sigma_mm : (N,) Gaussian width of the measurement, mm; 0 means exact.
    thickness_mm : crystal length along the depth axis, mm.
    policy : what to do with a depth outside the crystal
        (:attr:`CoincidenceConfig.doi_out_of_crystal`): "drop", "clip" or
        "truncate".
    rng : generator for the measurement noise.

    Returns ``(doi, unmeasurable)``, both (N,). ``unmeasurable`` is all False
    except under ``policy="drop"``, where it marks the singles whose measured
    depth fell outside the crystal. They are marked, not removed: removing one
    would make a 3-single bunch indistinguishable from a genuine 2-single one and
    have it classified SC.
    """
    if policy == "truncate":
        # Gaussian centred on the true depth and truncated to the crystal,
        # sampled by inverting its CDF: no rejection loop, no lost event, no
        # endpoint outside the volume that the sensitivity samples.
        #
        # Where sigma_mm is 0 the measured depth is doi_true, without sampling.
        # Without this guard sigma = 0 with doi_true = 0 (no position branch in
        # the ROOT file: both arrays are zero) gives 0/0 = nan, and
        # rng.uniform(nan, nan) raises OverflowError.
        doi = doi_true.astype(np.float64, copy=True)
        positive = sigma_mm > 0.0
        if np.any(positive):
            t = doi_true[positive]
            s = sigma_mm[positive]
            lo = ndtr((0.0 - t) / s)
            hi = ndtr((thickness_mm - t) / s)
            doi[positive] = t + s * ndtri(rng.uniform(lo, hi))
        return doi, np.zeros(len(doi_true), dtype=bool)
    doi = doi_true + sigma_mm * rng.standard_normal(len(doi_true))
    outside = (doi < 0.0) | (doi > thickness_mm)
    if policy == "clip":
        return np.clip(doi, 0.0, thickness_mm), np.zeros(len(doi), dtype=bool)
    if policy == "drop":
        return doi, outside
    raise ValueError(f"policy.doi_out_of_crystal: unknown value {policy!r} "
                     "(drop | clip | truncate)")


@dataclass
class _EventBuffer:
    """Per-bunch accumulator for SC + IC + double-IC PET events.

    Holds the parallel lists the classifier appends to (one entry per event);
    consumers call :meth:`to_arrays` once at the end to materialise them.
    Bundling these into one object keeps the call sites cleaner and lets the
    classifier sub-functions take a single buffer argument.
    """
    cid_1: list = field(default_factory=list)
    cid_2: list = field(default_factory=list)
    e_1: list = field(default_factory=list)
    e_2: list = field(default_factory=list)
    px_1: list = field(default_factory=list)
    py_1: list = field(default_factory=list)
    px_2: list = field(default_factory=list)
    py_2: list = field(default_factory=list)
    idx_1: list = field(default_factory=list)
    idx_2: list = field(default_factory=list)
    """Index of the single behind each side, into the time-sorted per-single
    arrays; this is how the depth measured once per single is read back.
    ``-1`` where the side is not a single but a centroid of two (the
    ``ic_method="centroid"`` merge), whose depth is computed from the written
    endpoint."""
    endpoint_1: list = field(default_factory=list)
    endpoint_2: list = field(default_factory=list)
    event_id: list = field(default_factory=list)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Return the per-event arrays of the PET listmode: ``crystal_id_1/2``,
        ``energy_1/2_keV`` and ``event_id``."""
        return {
            "crystal_id_1": np.array(self.cid_1, dtype=np.uint16),
            "crystal_id_2": np.array(self.cid_2, dtype=np.uint16),
            "energy_1_keV": np.array(self.e_1, dtype=np.float32),
            "energy_2_keV": np.array(self.e_2, dtype=np.float32),
            "event_id": np.array(self.event_id, dtype=np.int64),
        }


@dataclass
class _ComptonBuffer:
    """Per-bunch accumulator for CX (Compton-scatter same-rsector) events."""
    cid_1: list = field(default_factory=list)
    cid_2: list = field(default_factory=list)
    e_1: list = field(default_factory=list)
    e_2: list = field(default_factory=list)
    px_1: list = field(default_factory=list)
    py_1: list = field(default_factory=list)
    px_2: list = field(default_factory=list)
    py_2: list = field(default_factory=list)
    idx_1: list = field(default_factory=list)
    idx_2: list = field(default_factory=list)
    rsector: list = field(default_factory=list)
    event_id: list = field(default_factory=list)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "crystal_id_1": np.array(self.cid_1, dtype=np.uint16),
            "crystal_id_2": np.array(self.cid_2, dtype=np.uint16),
            "energy_1_keV": np.array(self.e_1, dtype=np.float32),
            "energy_2_keV": np.array(self.e_2, dtype=np.float32),
            "rsector": np.array(self.rsector, dtype=np.uint8),
            "event_id": np.array(self.event_id, dtype=np.int64),
        }


@dataclass
class _ClassifyContext:
    """Context shared by the classifier functions.

    Built once before the loop over the bunches. Each ``_process_n2/3/4`` reads it
    and mutates ``stats``, ``buf`` and ``cx_buf`` in place; nothing else is
    reassigned.
    """
    config: "CoincidenceConfig"
    scanner_config: ScannerConfig
    rng: np.random.Generator
    stats: "ProcessingStats"
    buf: _EventBuffer
    cx_buf: _ComptonBuffer
    pos_x: np.ndarray | None
    pos_y: np.ndarray | None
    time_ns_gt: np.ndarray
    has_pos: bool
    n_sectors: int
    cpg: int
    e_lo: float
    e_hi: float
    compt_shoulder_keV: float
    use_direct_endpoints: bool
    # Measured depth of every single, mm; zeros where the ROOT file has no
    # position branch. The centroid IC merge reads it through idx_1/idx_2.
    doi_single: np.ndarray | None = None
    # IC centroid extras (only populated when ic_method == "centroid")
    crystal_pos: np.ndarray | None = None
    sector_cos: np.ndarray | None = None
    sector_sin: np.ndarray | None = None
    # Ground-truth EventID per single, sorted like the other arrays; maps events
    # back to their emission. None if the ROOT file has no such branch.
    event_id: np.ndarray | None = None
    # Three independent random streams, so that switching one decision on does
    # not move the others: ``rng`` for the PET events (time blur and IC merge),
    # ``cx_rng`` for the CX vertex ordering of 2-single bunches,
    # ``cx_bunch_rng`` for that of bunches with 3 or more singles. On a shared
    # stream, extracting CX events would change the PET listmode.
    cx_rng: np.random.Generator | None = None
    cx_bunch_rng: np.random.Generator | None = None


def _pick_compton_photo(
    rng: np.random.Generator,
    accuracy: float,
    idx_a: int,
    idx_b: int,
    t_a: float,
    t_b: float,
) -> tuple[int, int]:
    """Order the two singles of a cluster as (Compton scatter, photoabsorption).

    The true order is given by the ground-truth times ``t_a``, ``t_b`` (ns): the
    earlier single is the scatter. It is returned with probability ``accuracy``
    and swapped otherwise, modelling a wrong assignment by the detector.

    Returns ``(idx_compton, idx_photo)``.
    """
    if t_a <= t_b:
        idx_compton, idx_photo = idx_a, idx_b
    else:
        idx_compton, idx_photo = idx_b, idx_a
    if rng.random() < accuracy:
        return idx_compton, idx_photo
    return idx_photo, idx_compton


def _ic_centroid_merge(
    idx_pair: tuple[int, int] | list[int],
    b_cid: np.ndarray,
    e_pair_0: float,
    e_pair_1: float,
    has_pos: bool,
    crystal_pos: np.ndarray,
    sector_cos: np.ndarray,
    sector_sin: np.ndarray,
    cpg: int,
    doi_pair: tuple[float, float],
) -> tuple[int, tuple[float, float, float], tuple[float, float]]:
    """Merge the two singles of an IC pair at their energy-weighted centroid.

    1. Weights ``w0, w1`` proportional to the two energies ``e_pair_0/1`` (keV).
    2. 3D position of each single: crystal front face, shifted radially by its
       measured depth (``doi_pair``, mm; applied only if ``has_pos``).
    3. Merged crystal: the crystal of the same sector whose front face is nearest
       to the weighted centroid. The radial shift is perpendicular to the front
       face, so it does not change which crystal is nearest.
    4. Endpoint: transverse position of the merged crystal at the weighted mean
       depth, with the axial coordinate ``z`` of the centroid.

    Both depths lie inside the crystal, so their weighted mean does too.

    ``idx_pair`` indexes the two singles in ``b_cid``; ``crystal_pos`` is
    (n_crystals, 3) in mm; ``sector_cos``/``sector_sin`` give the radial direction
    of each sector; ``cpg`` is the number of crystals per sector.

    Returns ``(merged_cid, endpoint_xyz, centroid_xy)``, with ``centroid_xy`` the
    transverse centroid before snapping to the crystal.
    """
    e_pair_sum = e_pair_0 + e_pair_1
    w0 = e_pair_0 / e_pair_sum
    w1 = e_pair_1 / e_pair_sum
    cid_0 = int(b_cid[idx_pair[0]])
    cid_1 = int(b_cid[idx_pair[1]])
    sec_val = cid_0 // cpg

    pos3d_0 = crystal_pos[cid_0].copy()
    pos3d_1 = crystal_pos[cid_1].copy()
    cos_a = sector_cos[sec_val]
    sin_a = sector_sin[sec_val]
    if has_pos:
        d0, d1 = doi_pair
        pos3d_0[0] += d0 * cos_a
        pos3d_0[1] += d0 * sin_a
        pos3d_1[0] += d1 * cos_a
        pos3d_1[1] += d1 * sin_a

    centroid = pos3d_0 * w0 + pos3d_1 * w1
    sector_start = sec_val * cpg
    sector_positions = crystal_pos[sector_start:sector_start + cpg]
    dists = np.sum((sector_positions - centroid) ** 2, axis=1)
    merged_cid = sector_start + int(np.argmin(dists))

    cf = crystal_pos[merged_cid]
    doi_c = w0 * doi_pair[0] + w1 * doi_pair[1]
    endpoint = (
        cf[0] + doi_c * cos_a,
        cf[1] + doi_c * sin_a,
        float(centroid[2]),
    )
    return merged_cid, endpoint, (float(centroid[0]), float(centroid[1]))


def _submodule_id(crystal_id: int, scanner_config: ScannerConfig) -> int:
    """Submodule index within a sector of a global ``crystal_id``.

    ``cid = sector*cpg + axial*trans_n + trans`` (see
    ``metreco.common.io.gate_ids``). The submodules are the tiles of crystals
    inside a sector (2x2 tiles of 16x16 on the default scanner), numbered
    ``trans_tile * n_submodules_axial + axial_tile``.
    """
    cpg = scanner_config.crystals_per_sector
    trans_n = scanner_config.crystals_per_sector_trans
    local = crystal_id % cpg
    axial = local // trans_n
    trans = local % trans_n
    # Each index is divided by its own submodule size: a wrong id raises no
    # error, it silently changes which pairs become CX events.
    sub_trans = scanner_config.crystals_per_submodule_trans   # 16 by default
    sub_axial = scanner_config.crystals_per_submodule_axial   # 16 by default
    return ((trans // sub_trans) * scanner_config.n_submodules_axial
            + (axial // sub_axial))


def _singles_in_cluster(
    crystal_id: np.ndarray,
    sector: np.ndarray,
    bunch_starts: np.ndarray,
    bunch_ends: np.ndarray,
    scanner_config: ScannerConfig,
) -> np.ndarray:
    """Which singles share a readout channel cluster with another single.

    A single is "in cluster" when another single of the same timing bunch lies in
    the same ``(sector, submodule)``. Two singles of one sector but of different
    submodules are collected by independent groups of channels and both count as
    isolated. The energy and depth widths both depend on this mask only, whatever
    class the event is later given.

    ``crystal_id`` and ``sector`` are (N,) in time order; bunch ``i`` is
    ``[bunch_starts[i], bunch_ends[i])``. Returns a (N,) boolean mask.
    """
    in_cluster = np.zeros(len(crystal_id), dtype=bool)
    for bi in range(len(bunch_starts)):
        s, e = bunch_starts[bi], bunch_ends[bi]
        groups: dict[tuple[int, int], list[int]] = {}
        for k in range(s, e):
            key = (int(sector[k]), _submodule_id(int(crystal_id[k]), scanner_config))
            groups.setdefault(key, []).append(k)
        for members in groups.values():
            if len(members) >= 2:
                for k in members:
                    in_cluster[k] = True
    return in_cluster


DEFAULT_PHOTOPEAK_HALF_WIDTH = 0.15
"""Default photopeak half-window, as a fraction of the line energy."""


def photopeak_window_keV(e_line_keV: float = 511.0,
                         half_width: float = DEFAULT_PHOTOPEAK_HALF_WIDTH):
    """Symmetric photopeak window ``(E*(1-h), E*(1+h))`` in keV.

    ``e_line_keV`` is the line energy E and ``half_width`` the fraction h. The
    digitizer and the randoms estimator both take their window from here.
    """
    return (e_line_keV * (1.0 - half_width), e_line_keV * (1.0 + half_width))


SC_BLUR_REF_KEV = 511.0
"""Reference energy of the SC energy-blur law, keV."""


def sc_blur_sigma_keV(energy_keV, energy_resolution: float,
                      fixed_sigma_keV: float = 0.0,
                      law: str = "fixed"):
    """Absolute Gaussian sigma (keV) of the energy blur of an isolated single.

    ``sigma_ref = energy_resolution * 511 keV / 2.3548`` is the sigma that the
    FWHM fraction ``energy_resolution`` implies at ``SC_BLUR_REF_KEV``. The
    digitizer and the randoms estimator both use this function.

    Laws:

    * ``fixed`` (default): the same sigma for every energy, ``fixed_sigma_keV``
      if positive, else ``sigma_ref`` (12 % FWHM gives 26.04 keV). It models a
      readout dominated by its noise floor, and matches a reconstruction whose
      energy kernel assumes one width for every event.
    * ``inverse_square``: ``sigma_ref * sqrt(E_ref/E)``. Despite its name this
      is not the InverseSquare law of GATE: it applies the factor to the absolute
      sigma, so the noise grows at low energy (at 100 keV and 12 % FWHM, 58.9 keV
      against 11.5 keV for GATE's law). The two agree at 511 keV.
    * ``gate_inverse_square``: the law of GATE, which scales the relative
      resolution ``R(E) = R_ref * sqrt(E_ref/E)``; hence
      ``sigma(E) = sigma_ref * sqrt(E/E_ref)``.

    Args:
        energy_keV: deposited energies, keV.
        energy_resolution: FWHM fraction at 511 keV (0.12 = 12 %).
        fixed_sigma_keV: flat sigma for ``fixed``, keV; 0 derives it from
            ``energy_resolution``. Ignored by the other laws.
        law: ``fixed``, ``inverse_square`` or ``gate_inverse_square``.

    Returns:
        Absolute sigma per input energy, keV.
    """
    sigma_ref = energy_resolution * SC_BLUR_REF_KEV / 2.3548  # FWHM -> sigma
    if law == "fixed":
        sigma = float(fixed_sigma_keV) if fixed_sigma_keV > 0.0 else sigma_ref
        return np.full_like(np.asarray(energy_keV, dtype=np.float64), sigma)
    if law == "inverse_square":
        # Energies are clipped at 1 keV to keep the division finite.
        return sigma_ref * np.sqrt(SC_BLUR_REF_KEV / np.clip(energy_keV, 1.0, None))
    if law == "gate_inverse_square":
        return sigma_ref * np.sqrt(np.clip(energy_keV, 0.0, None) / SC_BLUR_REF_KEV)
    raise ValueError(
        f"noise.sc_blur_law: unknown value {law!r} "
        "(fixed | inverse_square | gate_inverse_square)"
    )


def energy_blur_sigma_keV(
    energy_keV: np.ndarray,
    in_cluster: np.ndarray,
    config: "CoincidenceConfig",
) -> np.ndarray:
    """Absolute Gaussian sigma (keV) of the energy blur, one value per single.

    The width depends on how the single was read out: a single in a channel
    cluster (``in_cluster``) takes the flat ``cluster_energy_sigma_keV``; an
    isolated single takes :func:`sc_blur_sigma_keV` with the configured law.
    ``cluster_energy_sigma_keV = 0`` means cluster deposits are measured without
    noise.

    Args:
        energy_keV: deposited energies, keV, time-sorted like ``in_cluster``.
        in_cluster: mask from :func:`_singles_in_cluster`.
        config: supplies ``cluster_energy_sigma_keV`` and the isolated-single law
            (``energy_resolution``, ``sc_energy_sigma_keV``, ``sc_blur_law``).

    Returns:
        Absolute sigma per single, keV.
    """
    sigma = sc_blur_sigma_keV(energy_keV, config.energy_resolution,
                              config.sc_energy_sigma_keV, config.sc_blur_law)
    return np.where(in_cluster, float(config.cluster_energy_sigma_keV), sigma)


@dataclass
class CoincidenceConfig:
    """Parameters for the post-processing coincidence pipeline."""

    min_energy_keV: float = 50.0
    """Minimum measured energy (keV) of a written deposit. It is applied to the
    two singles of an SC event and of a CX pair, after classification: there is no
    filter before bunching, so sub-threshold singles still count in the
    multiplicity. IC events are bounded by the energy window on the pair sum."""

    energy_window_keV: tuple[float, float] = field(
        default_factory=photopeak_window_keV)
    """Energy window (keV) on a full photon energy: an SC single, the sum of an IC
    pair, the sum of a CX pair."""

    energy_resolution: float = 0.12
    """Energy resolution (FWHM fraction at 511 keV) of isolated singles, i.e.
    those sharing their (sector, submodule) with no other single of the bunch,
    whatever event class they end up in."""

    sc_blur_law: str = "fixed"
    """Energy-blur law of isolated singles: ``fixed`` (default),
    ``inverse_square`` or ``gate_inverse_square``. See
    :func:`sc_blur_sigma_keV`."""

    sc_energy_sigma_keV: float = 0.0
    """Sigma (keV) of isolated singles under ``sc_blur_law: fixed``; 0 (default)
    derives it from ``energy_resolution`` at 511 keV (12 % FWHM gives 26.04 keV).
    It is independent of ``cluster_energy_sigma_keV``: the two describe two
    different readouts."""

    cluster_energy_sigma_keV: float = 12.0
    """Flat Gaussian sigma (keV), not scaled with energy, of a single in a channel
    cluster. The deposits of a cluster go through the same SiPM cluster, so the
    ASIC adds a roughly constant electronic noise to each of them. 0 means they
    are measured without noise.

    It applies per single, to IC and CX alike: an IC pair split across two
    submodules is two isolated readouts and takes the isolated width."""

    timing_resolution_ns: float = 0.200
    """Timing resolution FWHM in ns (Gaussian blur)."""

    coincidence_window_ns: float = 1.5
    """Timing window for coincidence grouping (ns)."""

    ic_method: str = "probabilistic"
    """IC merge method: "probabilistic" (pick the crystal of one of the two
    singles, see ``ic_accuracy``), "centroid" (energy-weighted centroid),
    "sc_only" (discard all IC events)."""

    ic_accuracy: float = 0.65
    """Probability that the probabilistic IC merge picks the true first
    interaction (the Compton crystal): 0.5 = random, 1.0 = ground truth. It
    does not affect the CX stream (see ``cx_order_accuracy``)."""

    cx_order_accuracy: float = 1.0
    """Probability of ordering a CX pair correctly (V1 = Compton scatter,
    V2 = photoabsorption). 1.0 (default) is the physical order, taken from the
    ground-truth times. A swapped pair inverts the apex of the cone and changes
    its half-angle. Separate from ``ic_accuracy``, which is a decision on the PET
    side."""

    min_sector_gap: int = 2
    """Minimum sector gap between the two sides of a coincidence."""

    doi_fwhm_sc_mm: float = 3.0
    """FWHM (mm) of the depth-of-interaction measurement of isolated singles.
    0 = exact."""

    doi_fwhm_cluster_mm: float = 3.0
    """FWHM (mm) of the depth measurement of singles in a channel cluster (IC,
    double IC and CX). Separate from ``doi_fwhm_sc_mm`` so that the two readouts
    can be given different resolutions."""

    doi_out_of_crystal: str = "drop"
    """What to do when the measured depth of a single falls outside
    [0, crystal thickness]:

    - "drop": discard the whole timing bunch of the single (an interaction cannot
      lie outside the crystal), counted in ``n_discard_bunch_doi_oob``. Dropping
      only the single would make a 3-single bunch look like a 2-single one and
      have it classified SC.
    - "clip": clamp to the crystal faces. Nothing is lost, but events pile up at
      the two faces.
    - "truncate": sample the measured depth from a Gaussian centred on the true
      one and truncated to the crystal. Nothing is lost and no endpoint leaves the
      crystal, but near the faces the measurement is biased inwards (3 mm FWHM,
      20 mm crystal: +0.51 mm on average over the first 2 mm, -0.51 mm over the
      last). The configured FWHM is the width before truncation; the effective
      one is smaller near the faces (standard deviation 0.77 mm at a face,
      against 1.27 mm nominal).

    It acts on the single, so the PET and CX listmodes lose the same bunches."""

    include_double_ic: bool = True
    """Include double-IC events (n=4). If False, they are discarded."""

    cx_legacy_strict: bool = False
    """If True, keep CX pairs only from bunches of exactly 2 singles in the whole
    detector. Leave it False to produce listmodes: for a back-to-back source this
    requires that the partner photon escaped detection, which depends on where the
    source is and not on where the vertex is. It biases the CX sensitivity towards
    the rim, while the analytical ``crystal_lattice`` sensitivity models the
    single-photon acceptance. With False, pairs are searched in every bunch
    (:func:`find_cx_pairs`). It is kept only to compare with this more
    restrictive selection."""

    cx_only_two_crystals_in_submodule: bool = True
    """If True, a CX pair is emitted only when its (sector, submodule) holds
    exactly two singles of the bunch, sub-threshold ones included. A third single
    there means that the photon interacted more than twice, so E1 is not the
    deposit of the first scatter alone and the two-vertex kinematics is wrong.
    This relies on there being no energy filter before bunching."""

    cx_truth_vertices: bool = False
    """If True, attach to each CX vertex the true point of the first photon
    interaction, read from the sibling ``*_hits.root`` of the raw-singles file:
    per (EventID, crystal), the earliest ``compt``/``phot`` hit (the recoil
    electron steps are ignored). The CORESI writer then writes these
    ``truth_xyz_{1,2}`` positions instead of crystal centre + depth. CX events
    whose crystal has no photon vertex are dropped and counted in
    ``n_discard_cx_no_truth_vertex``. Event selection and the PET stream are not
    affected."""

    E_i_keV: float = 511.0
    """Incident photon energy used for the Compton-shoulder cut (Ee_max)."""

    seed: int = 42
    """Seed of all the random generators of the pipeline."""


@dataclass
class ProcessingStats:
    """Counters collected during processing."""

    total_raw_singles: int = 0
    singles_after_prefilter: int = 0
    n_bunches: int = 0
    n_sc: int = 0
    n_ic: int = 0
    n_double_ic: int = 0
    n_cx: int = 0
    n_discard_gt4: int = 0
    n_discard_1single: int = 0
    n_discard_same_sector: int = 0
    n_discard_3sectors: int = 0
    n_discard_energy: int = 0
    n_discard_sector_gap: int = 0
    n_discard_cx_diff_submodule: int = 0
    n_discard_cx_energy: int = 0
    n_discard_cx_shoulder: int = 0
    n_discard_cx_no_truth_vertex: int = 0
    n_discard_bunch_doi_oob: int = 0
    """Bunches discarded whole because the measured depth of one of their singles
    fell outside the crystal (``doi_out_of_crystal="drop"``)."""
    n_discard_below_threshold: int = 0

    def print_summary(self, cx_written: int | None = None):
        """Print the counters. ``cx_written``, if given, is the number of CX events
        written to the listmodes, which leave out vertex pairs that are too close."""
        total_coinc = self.n_sc + self.n_ic + self.n_double_ic
        ic_frac = (self.n_ic + self.n_double_ic) / total_coinc * 100 if total_coinc > 0 else 0
        n_discard = (self.n_discard_gt4 + self.n_discard_1single +
                     self.n_discard_same_sector + self.n_discard_3sectors +
                     self.n_discard_energy + self.n_discard_sector_gap +
                     self.n_discard_cx_diff_submodule + self.n_discard_cx_energy +
                     self.n_discard_cx_shoulder +
                     self.n_discard_bunch_doi_oob +
                     self.n_discard_below_threshold)
        print(f"  --- Processing Stats ---")
        print(f"  Raw singles:          {self.total_raw_singles:>12,}")
        # There is no filter before bunching, so this equals the raw singles.
        print(f"  Singles to bunching:  {self.singles_after_prefilter:>12,}")
        print(f"  Timing bunches:       {self.n_bunches:>12,}")
        print(f"  SC (standard coinc):  {self.n_sc:>12,}")
        print(f"  IC (single):          {self.n_ic:>12,}")
        print(f"  IC (double):          {self.n_double_ic:>12,}")
        print(f"  IC fraction:          {ic_frac:>11.1f}%")
        if self.n_cx or self.n_discard_cx_diff_submodule or self.n_discard_cx_shoulder:
            if cx_written is None:
                print(f"  CX (Compton):         {self.n_cx:>12,}")
            else:
                print(f"  CX (Compton):         {cx_written:>12,}")
                print(f"    vertices too close: {self.n_cx - cx_written:>12,}")
            print(f"    diff submodule:     {self.n_discard_cx_diff_submodule:>12,}")
            print(f"    energy sum:         {self.n_discard_cx_energy:>12,}")
            print(f"    Compton shoulder:   {self.n_discard_cx_shoulder:>12,}")
            if self.n_discard_cx_no_truth_vertex:
                print(f"    no truth vertex:    {self.n_discard_cx_no_truth_vertex:>12,}")
        print(f"  Discarded total:      {n_discard:>12,}")
        print(f"    1 single:           {self.n_discard_1single:>12,}")
        print(f"    >4 singles:         {self.n_discard_gt4:>12,}")
        print(f"    same sector:        {self.n_discard_same_sector:>12,}")
        print(f"    3+ sectors:         {self.n_discard_3sectors:>12,}")
        print(f"    energy mismatch:    {self.n_discard_energy:>12,}")
        print(f"    sector gap:         {self.n_discard_sector_gap:>12,}")
        print(f"    DOI out-of-crystal: {self.n_discard_bunch_doi_oob:>12,}")
        if self.n_discard_below_threshold:
            print(f"    deposit <min_energy:{self.n_discard_below_threshold:>12,}")


def _emit_cx_pair(
    la: int,
    lb: int,
    s: int,
    b_cid: np.ndarray,
    b_sec: np.ndarray,
    b_energy: np.ndarray,
    ctx: _ClassifyContext,
    rng: np.random.Generator,
) -> bool:
    """Append one CX pair to ``ctx.cx_buf``.

    ``la``, ``lb`` are indices within the bunch that starts at ``s``; the caller
    guarantees same sector, same submodule and energy sum inside the window. This
    orders the pair (:func:`_pick_compton_photo`), applies the minimum energy and
    the Compton-edge cut on E1, and appends the event. Returns True if emitted.

    ``rng`` is ``ctx.cx_rng`` or ``ctx.cx_bunch_rng``, never the PET ``ctx.rng``.
    """
    config = ctx.config
    stats = ctx.stats
    v1_idx, v2_idx = _pick_compton_photo(
        rng, config.cx_order_accuracy, la, lb,
        ctx.time_ns_gt[s + la], ctx.time_ns_gt[s + lb],
    )
    e1 = float(b_energy[v1_idx])
    e2 = float(b_energy[v2_idx])
    # Minimum energy on the values that go to the listmode: an event is written
    # only if both deposits are above it.
    if e1 < config.min_energy_keV or e2 < config.min_energy_keV:
        stats.n_discard_below_threshold += 1
        return False
    if e1 >= ctx.compt_shoulder_keV:
        stats.n_discard_cx_shoulder += 1
        return False
    cx_buf = ctx.cx_buf
    cx_buf.cid_1.append(int(b_cid[v1_idx]))
    cx_buf.cid_2.append(int(b_cid[v2_idx]))
    cx_buf.e_1.append(e1)
    cx_buf.e_2.append(e2)
    cx_buf.rsector.append(int(b_sec[v1_idx]))
    cx_buf.event_id.append(
        int(ctx.event_id[s + v1_idx]) if ctx.event_id is not None else -1
    )
    if ctx.has_pos:
        cx_buf.px_1.append(ctx.pos_x[s + v1_idx])
        cx_buf.py_1.append(ctx.pos_y[s + v1_idx])
        cx_buf.px_2.append(ctx.pos_x[s + v2_idx])
        cx_buf.py_2.append(ctx.pos_y[s + v2_idx])
        cx_buf.idx_1.append(s + v1_idx)
        cx_buf.idx_2.append(s + v2_idx)
    stats.n_cx += 1
    return True


def find_cx_pairs(
    crystal_id: np.ndarray,
    sector: np.ndarray,
    energy: np.ndarray,
    scanner_config: ScannerConfig,
    *,
    esum_window_keV: tuple[float, float],
    e_ref_keV: float = 511.0,
    only_two_in_submodule: bool = True,
) -> list[tuple[int, int]]:
    """Select the CX pairs of a group of singles.

    The group is a timing bunch. The disjoint index pairs returned are genuine
    two-vertex Compton candidates:

      * both singles in the same ``(sector, submodule)``;
      * with ``only_two_in_submodule``, that ``(sector, submodule)`` holding
        exactly two singles of the group, sub-threshold ones included (a third
        means that the photon interacted more than twice there, so E1 is not the
        deposit of the first scatter and the two-vertex kinematics is wrong);
      * ``energy[i] + energy[j]`` inside ``esum_window_keV``;
      * ranked by ``|Esum - e_ref_keV|`` and taken greedily, so that a single
        belongs to one pair at most.

    There is no multiplicity condition on the group as a whole (see
    ``CoincidenceConfig.cx_legacy_strict``), and no single-energy threshold:
    ``min_energy_keV`` is applied to the written deposits by the caller.

    ``crystal_id``, ``sector`` and ``energy`` (keV) are (N,) arrays. Returns a list
    of ``(i, j)`` index pairs into them, in selection order.
    """
    n = len(crystal_id)
    if n < 2:
        return []

    groups = [
        (int(sector[i]), _submodule_id(int(crystal_id[i]), scanner_config))
        for i in range(n)
    ]

    census: dict[tuple[int, int], int] = {}
    if only_two_in_submodule:
        for g in groups:
            census[g] = census.get(g, 0) + 1

    cands: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if groups[i] != groups[j]:
                continue
            if only_two_in_submodule and census[groups[i]] != 2:
                continue
            esum = float(energy[i]) + float(energy[j])
            lo, hi = esum_window_keV
            if not (lo <= esum <= hi):
                continue
            cands.append((abs(esum - e_ref_keV), i, j))

    if not cands:
        return []

    cands.sort()
    used = [False] * n
    pairs: list[tuple[int, int]] = []
    for _, i, j in cands:
        if used[i] or used[j]:
            continue
        used[i] = used[j] = True
        pairs.append((i, j))
    return pairs


def _emit_cx_from_bunch(
    s: int,
    e: int,
    crystal_id: np.ndarray,
    sector: np.ndarray,
    energy: np.ndarray,
    ctx: _ClassifyContext,
) -> None:
    """Emit every CX pair of the bunch ``[s, e)`` of 3 or more singles.

    2-single bunches are handled by :func:`_process_n2`; both paths use
    :func:`find_cx_pairs` and :func:`_emit_cx_pair`. This one has its own random
    generator, so that neither the PET stream nor the ordering of the 2-single CX
    events depends on it.
    """
    config = ctx.config
    b_cid = crystal_id[s:e]
    b_sec = sector[s:e]
    b_energy = energy[s:e]
    for i, j in find_cx_pairs(
        b_cid, b_sec, b_energy, ctx.scanner_config,
        esum_window_keV=(ctx.e_lo, ctx.e_hi),
        e_ref_keV=config.E_i_keV,
        only_two_in_submodule=config.cx_only_two_crystals_in_submodule,
    ):
        _emit_cx_pair(i, j, s, b_cid, b_sec, b_energy, ctx, ctx.cx_bunch_rng)


def _process_n2(
    s: int,
    b_cid: np.ndarray,
    b_sec: np.ndarray,
    b_energy: np.ndarray,
    ctx: _ClassifyContext,
) -> None:
    """Classify a 2-single bunch: SC (different sectors) or CX (same sector and
    submodule).

    ``s`` is the start of the bunch in the per-single arrays and ``b_*`` are its
    crystal ids, sectors and energies (keV). Appends to ``ctx.buf`` or
    ``ctx.cx_buf`` and increments the matching counter of ``ctx.stats``.
    """
    config = ctx.config
    stats = ctx.stats
    has_pos = ctx.has_pos
    pos_x = ctx.pos_x
    pos_y = ctx.pos_y
    e_lo = ctx.e_lo
    e_hi = ctx.e_hi

    if b_sec[0] == b_sec[1]:
        # Same sector: Compton candidate, which requires the same submodule.
        # find_cx_pairs would reject a cross-submodule pair anyway; this test
        # only gives the discard its own counter.
        sub_0 = _submodule_id(int(b_cid[0]), ctx.scanner_config)
        sub_1 = _submodule_id(int(b_cid[1]), ctx.scanner_config)
        if sub_0 != sub_1:
            stats.n_discard_cx_diff_submodule += 1
            return
        # A 2-single bunch is a group of two for find_cx_pairs.
        pairs = find_cx_pairs(
            b_cid, b_sec, b_energy, ctx.scanner_config,
            esum_window_keV=(e_lo, e_hi),
            e_ref_keV=config.E_i_keV,
            only_two_in_submodule=config.cx_only_two_crystals_in_submodule,
        )
        if not pairs:
            stats.n_discard_cx_energy += 1
            return
        # Ordering, Compton-edge cut and append. The CX generator is separate
        # from the PET one: drawing the CX order from ctx.rng would shift the
        # stream of the IC merge, and the PET listmode would depend on whether CX
        # events were extracted.
        i, j = pairs[0]  # a group of two yields (0, 1) or nothing
        _emit_cx_pair(i, j, s, b_cid, b_sec, b_energy, ctx, ctx.cx_rng)
        return

    # SC (different sectors). The minimum energy of CX deposits is applied in
    # _emit_cx_pair.
    if b_energy[0] < config.min_energy_keV or b_energy[1] < config.min_energy_keV:
        stats.n_discard_below_threshold += 1
        return

    gap = abs(int(b_sec[0]) - int(b_sec[1]))
    gap = min(gap, ctx.n_sectors - gap)
    if gap < config.min_sector_gap:
        stats.n_discard_sector_gap += 1
        return
    if not (e_lo <= b_energy[0] <= e_hi and e_lo <= b_energy[1] <= e_hi):
        stats.n_discard_energy += 1
        return
    buf = ctx.buf
    buf.cid_1.append(b_cid[0])
    buf.cid_2.append(b_cid[1])
    buf.e_1.append(b_energy[0])
    buf.e_2.append(b_energy[1])
    if has_pos:
        buf.px_1.append(pos_x[s]); buf.py_1.append(pos_y[s])
        buf.px_2.append(pos_x[s + 1]); buf.py_2.append(pos_y[s + 1])
        buf.idx_1.append(s); buf.idx_2.append(s + 1)
    if ctx.use_direct_endpoints:
        buf.endpoint_1.append((np.nan, np.nan, np.nan))
        buf.endpoint_2.append((np.nan, np.nan, np.nan))
    buf.event_id.append(
        int(ctx.event_id[s]) if ctx.event_id is not None else -1
    )
    stats.n_sc += 1


def _process_n3(
    s: int,
    b_cid: np.ndarray,
    b_sec: np.ndarray,
    b_energy: np.ndarray,
    ctx: _ClassifyContext,
) -> None:
    """Classify a 3-single bunch as an IC (inter-crystal) coincidence.

    Requires exactly two sectors with a 1+2 split: one partner single inside the
    energy window in sector A, and two singles in sector B whose measured
    energies sum into it. The two are merged by :func:`_ic_centroid_merge`
    ("centroid") or :func:`_pick_compton_photo` ("probabilistic"). Arguments are
    as in :func:`_process_n2`.
    """
    config = ctx.config
    stats = ctx.stats
    rng = ctx.rng
    buf = ctx.buf
    has_pos = ctx.has_pos
    pos_x = ctx.pos_x
    pos_y = ctx.pos_y
    time_ns_gt = ctx.time_ns_gt
    e_lo = ctx.e_lo
    e_hi = ctx.e_hi

    if config.ic_method == "sc_only":
        stats.n_discard_1single += 1
        return
    unique_sectors = np.unique(b_sec)
    if len(unique_sectors) == 1:
        stats.n_discard_same_sector += 1
        return
    if len(unique_sectors) == 3:
        stats.n_discard_3sectors += 1
        return
    # Exactly 2 unique sectors: one has 1 single, the other has 2
    sec_counts: dict[int, list[int]] = {}
    for j in range(3):
        sec_counts.setdefault(int(b_sec[j]), []).append(j)

    sec_1, sec_2 = None, None
    idx_partner, idx_ic = None, None
    for sec_val, indices in sec_counts.items():
        if len(indices) == 1:
            sec_1 = sec_val
            idx_partner = indices[0]
        elif len(indices) == 2:
            sec_2 = sec_val
            idx_ic = indices

    if idx_partner is None or idx_ic is None:
        stats.n_discard_same_sector += 1
        return

    gap = abs(sec_1 - sec_2)
    gap = min(gap, ctx.n_sectors - gap)
    if gap < config.min_sector_gap:
        stats.n_discard_sector_gap += 1
        return

    # Each single already carries the width of its readout: the partner, alone in
    # its sector, the isolated one; the pair the cluster one only if the two share
    # a submodule.
    e_partner = b_energy[idx_partner]
    e_ic_0 = b_energy[idx_ic[0]]
    e_ic_1 = b_energy[idx_ic[1]]
    e_ic_sum = e_ic_0 + e_ic_1
    if not (e_lo <= e_partner <= e_hi):
        stats.n_discard_energy += 1
        return
    if not (e_lo <= e_ic_sum <= e_hi):
        stats.n_discard_energy += 1
        return

    # Valid IC — merge the two IC singles into one endpoint
    if config.ic_method == "centroid":
        doi_pair = (
            float(ctx.doi_single[s + idx_ic[0]]),
            float(ctx.doi_single[s + idx_ic[1]]),
        )
        merged_cid, ep, (cent_x, cent_y) = _ic_centroid_merge(
            idx_ic, b_cid, float(e_ic_0), float(e_ic_1), has_pos,
            ctx.crystal_pos, ctx.sector_cos, ctx.sector_sin, ctx.cpg,
            doi_pair,
        )
        buf.endpoint_1.append((np.nan, np.nan, np.nan))
        buf.endpoint_2.append(ep)
        buf.cid_1.append(b_cid[idx_partner])
        buf.cid_2.append(merged_cid)
        buf.e_1.append(e_partner)
        buf.e_2.append(e_ic_sum)
        if has_pos:
            buf.px_1.append(pos_x[s + idx_partner])
            buf.py_1.append(pos_y[s + idx_partner])
            buf.px_2.append(cent_x)
            buf.py_2.append(cent_y)
            # side 2 is a centroid of two singles, not a single: its depth
            # comes off the endpoint below, not out of doi_single.
            buf.idx_1.append(s + idx_partner); buf.idx_2.append(-1)
    else:
        idx_merged, _ = _pick_compton_photo(
            rng, config.ic_accuracy, idx_ic[0], idx_ic[1],
            time_ns_gt[s + idx_ic[0]], time_ns_gt[s + idx_ic[1]],
        )
        buf.cid_1.append(b_cid[idx_partner])
        buf.cid_2.append(b_cid[idx_merged])
        buf.e_1.append(e_partner)
        buf.e_2.append(e_ic_sum)
        if has_pos:
            buf.px_1.append(pos_x[s + idx_partner])
            buf.py_1.append(pos_y[s + idx_partner])
            buf.px_2.append(pos_x[s + idx_merged])
            buf.py_2.append(pos_y[s + idx_merged])
            buf.idx_1.append(s + idx_partner); buf.idx_2.append(s + idx_merged)
    buf.event_id.append(
        int(ctx.event_id[s]) if ctx.event_id is not None else -1
    )
    stats.n_ic += 1


def _process_n4(
    s: int,
    b_cid: np.ndarray,
    b_sec: np.ndarray,
    b_energy: np.ndarray,
    ctx: _ClassifyContext,
) -> None:
    """Classify a 4-single bunch as a double-IC coincidence: two singles in each
    of two sectors, both energy sums inside the window. Each pair is merged
    independently according to ``ic_method``. Arguments are as in
    :func:`_process_n2`.
    """
    config = ctx.config
    stats = ctx.stats
    rng = ctx.rng
    buf = ctx.buf
    has_pos = ctx.has_pos
    pos_x = ctx.pos_x
    pos_y = ctx.pos_y
    time_ns_gt = ctx.time_ns_gt
    e_lo = ctx.e_lo
    e_hi = ctx.e_hi

    if config.ic_method == "sc_only" or not config.include_double_ic:
        stats.n_discard_gt4 += 1
        return
    unique_sectors = np.unique(b_sec)
    if len(unique_sectors) != 2:
        stats.n_discard_3sectors += 1
        return
    sec_counts: dict[int, list[int]] = {}
    for j in range(4):
        sec_counts.setdefault(int(b_sec[j]), []).append(j)
    groups = list(sec_counts.values())
    if len(groups[0]) != 2 or len(groups[1]) != 2:
        stats.n_discard_same_sector += 1
        return
    secs = list(sec_counts.keys())
    gap = abs(secs[0] - secs[1])
    gap = min(gap, ctx.n_sectors - gap)
    if gap < config.min_sector_gap:
        stats.n_discard_sector_gap += 1
        return

    idx_a, idx_b = groups[0], groups[1]
    e_sum_a = b_energy[idx_a[0]] + b_energy[idx_a[1]]
    e_sum_b = b_energy[idx_b[0]] + b_energy[idx_b[1]]
    if not (e_lo <= e_sum_a <= e_hi and e_lo <= e_sum_b <= e_hi):
        stats.n_discard_energy += 1
        return

    merged_cids: list = []
    merged_energies: list[float] = []
    merged_px: list = []
    merged_py: list = []
    merged_idx: list[int] = []
    merged_centroids: list[tuple[float, float, float]] = []
    for idx_pair in (idx_a, idx_b):
        e_pair_0 = b_energy[idx_pair[0]]
        e_pair_1 = b_energy[idx_pair[1]]
        e_pair_sum = e_pair_0 + e_pair_1
        if config.ic_method == "centroid":
            doi_pair = (
                float(ctx.doi_single[s + idx_pair[0]]),
                float(ctx.doi_single[s + idx_pair[1]]),
            )
            merged_cid, ep, (cent_x, cent_y) = _ic_centroid_merge(
                idx_pair, b_cid, float(e_pair_0), float(e_pair_1), has_pos,
                ctx.crystal_pos, ctx.sector_cos, ctx.sector_sin, ctx.cpg,
                doi_pair,
            )
            merged_cids.append(merged_cid)
            merged_centroids.append(ep)
            if has_pos:
                merged_px.append(cent_x)
                merged_py.append(cent_y)
                # a centroid of two singles: depth read off the endpoint
                merged_idx.append(-1)
        else:
            chosen, _ = _pick_compton_photo(
                rng, config.ic_accuracy, idx_pair[0], idx_pair[1],
                time_ns_gt[s + idx_pair[0]], time_ns_gt[s + idx_pair[1]],
            )
            merged_cids.append(b_cid[chosen])
            if has_pos:
                merged_px.append(pos_x[s + chosen])
                merged_py.append(pos_y[s + chosen])
                merged_idx.append(s + chosen)
        merged_energies.append(e_pair_sum)

    buf.cid_1.append(merged_cids[0])
    buf.cid_2.append(merged_cids[1])
    buf.e_1.append(merged_energies[0])
    buf.e_2.append(merged_energies[1])
    if has_pos:
        buf.px_1.append(merged_px[0]); buf.py_1.append(merged_py[0])
        buf.px_2.append(merged_px[1]); buf.py_2.append(merged_py[1])
        buf.idx_1.append(merged_idx[0]); buf.idx_2.append(merged_idx[1])
    if ctx.use_direct_endpoints:
        if merged_centroids:
            buf.endpoint_1.append(merged_centroids[0])
            buf.endpoint_2.append(merged_centroids[1])
        else:
            buf.endpoint_1.append((np.nan, np.nan, np.nan))
            buf.endpoint_2.append((np.nan, np.nan, np.nan))
    buf.event_id.append(
        int(ctx.event_id[s]) if ctx.event_id is not None else -1
    )
    stats.n_double_ic += 1


def raw_singles_stem(name: str) -> str:
    """Basename shared by the files derived from one raw-singles ROOT file: the
    PET and CX listmodes and the sibling hits file.

    Strips the conventional ``_raw_singles.root`` suffix, or just ``.root`` for
    files that do not follow that convention, which extraction also accepts.
    """
    for suffix in ("_raw_singles.root", ".root"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def process_raw_singles(
    raw_singles_path: str | Path,
    config: CoincidenceConfig | None = None,
    scanner_config: ScannerConfig = DEFAULT_CONFIG,
) -> tuple[dict, ProcessingStats]:
    """Process one raw-singles ROOT file into coincidences.

    Parameters
    ----------
    raw_singles_path : path to ``*_raw_singles.root`` (GATE times in ns, energies
        in MeV, positions in mm).
    config : processing parameters; defaults to ``CoincidenceConfig()``.
    scanner_config : detector geometry.

    Returns
    -------
    events : dict of per-event arrays with ``crystal_id_1/2``,
        ``energy_1/2_keV`` and ``event_id``; ``doi_1/2_mm`` when the ROOT file has
        positions and there is at least one PET event; ``endpoint_1/2_xyz``
        (N, 3) in mm under the same conditions with ``ic_method="centroid"``,
        NaN where the crystal and depth apply. When there are CX events, ``events["compton"]`` is a dict with the same
        crystal, energy, depth and event-id arrays plus ``rsector``, and
        ``truth_xyz_1/2`` with ``cx_truth_vertices``.
    stats : :class:`ProcessingStats`.
    """
    if config is None:
        config = CoincidenceConfig()

    stats = ProcessingStats()
    rng = np.random.default_rng(config.seed)
    cpg = scanner_config.crystals_per_sector
    n_sectors = scanner_config.n_sectors
    e_lo, e_hi = config.energy_window_keV

    # --- Read raw singles (post-adder, no blur) ---
    f = uproot.open(str(raw_singles_path))
    for tree_name in ["Singles", "TimeBlurred", "Blurred", "spectrum"]:
        if tree_name in f:
            tree = f[tree_name]
            break
    else:
        raise ValueError(f"No known singles tree in {raw_singles_path}. "
                         f"Available: {list(f.keys())}")

    data = tree.arrays(library="np")
    n_raw = len(data["TotalEnergyDeposit"])
    stats.total_raw_singles = n_raw

    energy_keV_gt = data["TotalEnergyDeposit"] * 1000  # MeV → keV (GT)
    time_ns_gt = data["GlobalTime"]  # GT time (no blur)
    vids = data["PreStepUniqueVolumeID"]
    pos_x = data.get("PostPosition_X", data.get("PostPosition1_X"))
    pos_y = data.get("PostPosition_Y", data.get("PostPosition1_Y"))
    event_id_gt = data.get("EventID")  # GT primary id (for source bookkeeping)

    # --- Apply detector blurring in Python ---
    # Only the time is blurred here: the bunches form on the measured times, so
    # this must precede the sort. Energy and depth are measured after bunching,
    # because their width depends on whether the single was read out alone or in a
    # channel cluster.
    sigma_t = config.timing_resolution_ns / 2.3548  # FWHM → sigma
    time_ns = time_ns_gt + rng.normal(0, sigma_t, size=len(time_ns_gt))

    # Parse crystal IDs
    rsector, submodule, crystal = parse_opengate_volume_id(vids)
    crystal_id = gate_ids_to_crystal_id(rsector, submodule, crystal)
    sector = crystal_id // cpg

    # --- No pre-filter on energy ---
    # All deposits reach the bunching, so the multiplicity is counted on the full
    # set: a photon that interacted three times gives 3 singles even if the third
    # is sub-threshold, instead of passing for a clean 2-single event with
    # E1+E2 < 511 keV. min_energy_keV is applied later, on the written energies.
    stats.singles_after_prefilter = n_raw

    # --- Sort by blurred time (realistic grouping) ---
    order = np.argsort(time_ns)
    energy_keV_gt = energy_keV_gt[order]
    time_ns = time_ns[order]
    time_ns_gt = time_ns_gt[order]
    crystal_id = crystal_id[order]
    sector = sector[order]
    if pos_x is not None:
        pos_x = pos_x[order]
        pos_y = pos_y[order]
    if event_id_gt is not None:
        event_id_gt = event_id_gt[order]

    # --- Timing grouping ---
    # Find gaps > coincidence_window_ns to split into bunches
    dt = np.diff(time_ns)
    gap_idx = np.where(dt > config.coincidence_window_ns)[0] + 1
    bunch_starts = np.concatenate([[0], gap_idx])
    bunch_ends = np.concatenate([gap_idx, [len(time_ns)]])
    n_bunches = len(bunch_starts)
    stats.n_bunches = n_bunches

    has_pos = pos_x is not None

    # --- Readout class: computed once, used by both measurements ---------------
    # A single sharing its (sector, submodule) with another one of the same bunch
    # was read out in one channel cluster; energy and depth both take their width
    # from this array.
    in_cluster = _singles_in_cluster(
        crystal_id, sector, bunch_starts, bunch_ends, scanner_config,
    )

    # --- Energy: one measurement per single -----------------------------------
    # One draw per single, with the width its readout implies, from a dedicated
    # generator: the energies must not depend on how many numbers other decisions
    # have drawn.
    energy_rng = np.random.default_rng(config.seed + 999983)
    sigma_e = energy_blur_sigma_keV(energy_keV_gt, in_cluster, config)
    energy_keV = energy_keV_gt + sigma_e * energy_rng.standard_normal(len(energy_keV_gt))

    # --- DOI: one measurement per single --------------------------------------
    # Depth is measured once per single, like energy and time, and read back by
    # both the PET and the CX branch: the same hit has one depth in both
    # listmodes. Its width follows the same readout class (in_cluster).
    doi_true = compute_doi_mm(
        pos_x, pos_y, crystal_id, scanner_config,
    ) if has_pos else np.zeros(len(crystal_id), dtype=np.float64)
    # A depth outside the crystal before any noise: the positions were not
    # simulated with this ring, and every depth would be shifted.
    thickness = scanner_config.crystal_thickness_mm
    if np.any((doi_true < -0.01) | (doi_true > thickness + 0.01)):
        raise ConfigError(
            f"{raw_singles_path}: depths from {doi_true.min():.3f} to "
            f"{doi_true.max():.3f} mm, outside the crystal (0 to {thickness:g} mm): "
            f"scanner_radius_mm = {scanner_config.scanner_radius_mm:g} and "
            f"n_sectors = {scanner_config.n_sectors} are not those of the "
            f"simulated scanner")

    # Width zero without a position branch in the ROOT: there is no depth to
    # measure, so nothing is noised and nothing is marked — blurring a depth that
    # was never read would discard about half the bunches under "drop". The call
    # still happens, so an unknown policy is rejected either way.
    sigma_doi = np.where(
        in_cluster,
        config.doi_fwhm_cluster_mm / 2.3548,
        config.doi_fwhm_sc_mm / 2.3548,
    ) if has_pos else np.zeros(len(crystal_id), dtype=np.float64)
    # Dedicated generator: the depths must not depend on how many numbers the IC
    # merge has drawn, or the CX listmode would depend on ic_method.
    doi_rng = np.random.default_rng(config.seed + 611953)
    doi_single, doi_unmeasurable = _measure_doi(
        doi_true, sigma_doi, scanner_config.crystal_thickness_mm,
        config.doi_out_of_crystal, doi_rng,
    )

    # --- Pre-compute crystal positions for centroid method ---
    crystal_pos = None
    sector_cos = None
    sector_sin = None
    if config.ic_method == "centroid":
        crystal_pos = build_crystal_positions(scanner_config)  # (n_crystals, 3)
        sector_angles = np.arange(n_sectors) * scanner_config.sector_angle_rad
        sector_cos = np.cos(sector_angles)
        sector_sin = np.sin(sector_angles)

    # --- Classify bunches ---
    buf = _EventBuffer()
    use_direct_endpoints = config.ic_method == "centroid"

    # --- Compton accumulator ---
    cx_buf = _ComptonBuffer()
    compt_shoulder_keV = 2.0 / (2.0 + 511.0 / config.E_i_keV) * config.E_i_keV

    ctx = _ClassifyContext(
        config=config,
        scanner_config=scanner_config,
        rng=rng,
        stats=stats,
        buf=buf,
        cx_buf=cx_buf,
        pos_x=pos_x,
        pos_y=pos_y,
        time_ns_gt=time_ns_gt,
        has_pos=has_pos,
        n_sectors=n_sectors,
        cpg=cpg,
        e_lo=e_lo,
        e_hi=e_hi,
        compt_shoulder_keV=compt_shoulder_keV,
        use_direct_endpoints=use_direct_endpoints,
        doi_single=doi_single,
        crystal_pos=crystal_pos,
        sector_cos=sector_cos,
        sector_sin=sector_sin,
        event_id=event_id_gt,
        # One stream per CX path, apart from the PET rng: the PET listmode does
        # not depend on cx_legacy_strict, and the 2-single CX events do not
        # depend on the pass over larger bunches.
        cx_rng=np.random.default_rng(config.seed + 104729),
        cx_bunch_rng=np.random.default_rng(config.seed + 224737),
    )

    for bi in range(n_bunches):
        s, e = bunch_starts[bi], bunch_ends[bi]

        # A bunch holding a single whose depth fell outside the crystal is
        # discarded WHOLE, before any other branch: it must not feed a
        # multiplicity counter either, and dropping only the offending single
        # would turn an n=3 into a fake SC.
        if doi_unmeasurable[s:e].any():
            stats.n_discard_bunch_doi_oob += 1
            continue

        n = e - s

        # CX pairs of bunches with 3 or more singles, including more than 4,
        # which the PET classification discards. Skipped only with
        # cx_legacy_strict (see CoincidenceConfig).
        if not config.cx_legacy_strict and n >= 3:
            _emit_cx_from_bunch(s, e, crystal_id, sector, energy_keV, ctx)

        if n == 1:
            stats.n_discard_1single += 1
            continue

        if n > 4:
            stats.n_discard_gt4 += 1
            continue

        b_cid = crystal_id[s:e]
        b_sec = sector[s:e]
        b_energy = energy_keV[s:e]

        if n == 2:
            _process_n2(s, b_cid, b_sec, b_energy, ctx)
        elif n == 3:
            _process_n3(s, b_cid, b_sec, b_energy, ctx)
        elif n == 4:
            _process_n4(s, b_cid, b_sec, b_energy, ctx)

    # --- Build SC/IC output ---
    events = buf.to_arrays()
    cid1 = events["crystal_id_1"]
    cid2 = events["crystal_id_2"]

    # Read back the per-single depth. Both sides of a PET event are singles
    # (idx_1/idx_2), except the merged side of a centroid IC, whose depth is taken
    # from the written endpoint below.
    if has_pos and buf.px_1:
        idx_1 = np.array(buf.idx_1, dtype=np.int64)
        idx_2 = np.array(buf.idx_2, dtype=np.int64)
        # np.maximum keeps the -1 sentinels in range; those entries are
        # overwritten from the endpoint below and never read as they stand.
        doi_1 = doi_single[np.maximum(idx_1, 0)].astype(np.float32)
        doi_2 = doi_single[np.maximum(idx_2, 0)].astype(np.float32)

        # Direct 3D endpoints for centroid IC events.
        if use_direct_endpoints and buf.endpoint_1:
            events["endpoint_1_xyz"] = np.array(buf.endpoint_1, dtype=np.float32)
            events["endpoint_2_xyz"] = np.array(buf.endpoint_2, dtype=np.float32)

        # A centroid-IC endpoint carries its own depth (the energy-weighted mean
        # of the two measured depths, no new draw). Reading it back off the
        # endpoint keeps written position and written depth equal.
        for _key, _cid, _doi, _idx in (("endpoint_1_xyz", cid1, doi_1, idx_1),
                                       ("endpoint_2_xyz", cid2, doi_2, idx_2)):
            _ep = events.get(_key)
            if _ep is None:
                continue
            _direct = _idx < 0
            if _direct.any():
                _doi[_direct] = compute_doi_mm(
                    _ep[_direct, 0], _ep[_direct, 1], _cid[_direct],
                    scanner_config,
                ).astype(np.float32)

        events["doi_1_mm"] = doi_1.astype(np.float32)
        events["doi_2_mm"] = doi_2.astype(np.float32)

    # --- Build Compton output ---
    if cx_buf.cid_1:
        cx = cx_buf.to_dict()
        if has_pos and cx_buf.px_1:
            # The same per-single array that the PET branch reads. The
            # out-of-crystal policy has already acted on the single.
            cx["doi_1_mm"] = doi_single[
                np.asarray(cx_buf.idx_1, dtype=np.int64)].astype(np.float32)
            cx["doi_2_mm"] = doi_single[
                np.asarray(cx_buf.idx_2, dtype=np.int64)].astype(np.float32)
        if config.cx_truth_vertices:
            from metreco.common.io.truth_vertices import attach_truth_vertices

            raw_path = Path(raw_singles_path)
            hits_path = raw_path.with_name(
                raw_singles_stem(raw_path.name) + "_hits.root")
            if not hits_path.exists():
                raise FileNotFoundError(
                    f"advanced.cx_truth_vertices: sibling hits file not found: "
                    f"{hits_path} (derived from raw singles file {raw_path}); "
                    "simulate with save_hits: true")
            cx, n_drop = attach_truth_vertices(cx, hits_path)
            stats.n_discard_cx_no_truth_vertex = n_drop
            stats.n_cx -= n_drop
        events["compton"] = cx

    return events, stats
