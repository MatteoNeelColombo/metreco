"""Compton listmode from the true interactions of a simulation.

The input is a directory of GATE ``*_hits.root`` files, one per run: every
energy deposit of every photon, with its true position. The output is a Compton
listmode that a real detector could not measure exactly, in up to three versions
that add one limitation at a time, plus an optional table of the truth.

What an event is
----------------
The deposits of one photon trajectory (``EventID``, ``TrackID``) made by a
Compton or photoelectric process are summed crystal by crystal, which is what a
readout with one value per crystal reports. The trajectory is a candidate when

- it deposited energy in exactly two crystals,
- the two crystals belong to the same submodule of the same sector,
- the first deposit in the first crystal is a Compton scatter.

The first crystal is vertex 1 (the scatter) and the second is vertex 2: the
order is the true one. The position of a vertex is that of its first deposit,
its energy the sum of the deposits in the crystal.

The energy selection is applied last, separately for each output file, on the
energies written in that file (measured energies, which include the blur if one
is requested):

- E1 >= ``min_energy_keV`` and E2 >= ``min_energy_keV``,
- E1 below the Compton edge of a photon of ``e_source_keV``,
- E1 + E2 within ``e_source_keV * (1 -/+ photopeak_frac)``.

Variants
--------
``truth``
    True interaction positions.
``snap``
    Transverse and axial position replaced by the centre of the crystal, true
    depth.
``snap_doi``
    Like ``snap``, with a Gaussian blur of the depth of FWHM ``doi_fwhm_mm``,
    clipped to the crystal.

With ``energy_blur_keV`` > 0, each variant gets a second file with a Gaussian
error on E1 (E2 is not changed).

Output
------
``compton_<variant>_<tag>.h5`` (and ``..._eblur<sigma>_<tag>.h5``) holds

``listmode``
    float32, (N, 9): x1, y1, z1, E1, x2, y2, z2, E2, sector. mm and keV.
``companion_index``
    int64, (N,): row of the companion table that describes each event. The
    energy selection differs between files, so their rows differ too.

``companion_<tag>.npz`` (with ``companion=True``) has one row per candidate,
before the energy selection: ``src_xyz`` (true emission point, mm), ``arm_deg``
(scattering angle from the true energies minus the true geometric one),
``beta_geom_deg``, ``beta_energy_deg`` (both in degrees), ``event_id`` and
``run_id`` (position of the input file in the sorted list).

Reproducibility
---------------
Runs are processed in parallel and written in the order of their file names.
Every random draw uses a generator of its run: ``seed + run`` for the depth,
``seed + 1000000 + run`` for the energy. The output therefore does not depend
on the number of workers, and selecting one variant does not change another.
Memory use does not grow with the number of runs.

The files are written under temporary names and renamed one after the other once
all of them are complete. A failure before the renaming starts removes the
temporary files and leaves the files of an earlier call as they were. Each
rename is atomic, the set of renames is not: an interruption during the
renaming can leave files of this call next to files of the earlier one.
"""

from __future__ import annotations

import glob
import logging
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import uproot

from metreco.common.geometry.constants import DEFAULT_CONFIG, ScannerConfig
from metreco.common.geometry.scanner import build_crystal_positions
from metreco.common.io.coresi_listmode import CORESI_COLUMNS
from metreco.common.io.gate_ids import gate_ids_to_crystal_id, parse_opengate_volume_id
from metreco.errors import ConfigError, NoEventsError

logger = logging.getLogger(__name__)

M_E_KEV = 511.0
VARIANTS = ("truth", "snap", "snap_doi")
COLUMNS = list(CORESI_COLUMNS)
# columns of the companion table: dtype and width
COMPANION_COLUMNS = {
    "src_xyz": (np.float32, 3), "arm_deg": (np.float32, 1),
    "beta_geom_deg": (np.float32, 1), "beta_energy_deg": (np.float32, 1),
    "event_id": (np.int64, 1), "run_id": (np.int64, 1), "gate_truth": (np.bool_, 1),
}
HIT_BRANCHES = ["EventID", "TrackID", "GlobalTime", "ProcessDefinedStep",
                "PostPosition_X", "PostPosition_Y", "PostPosition_Z",
                "EventPosition_X", "EventPosition_Y", "EventPosition_Z",
                "TotalEnergyDeposit", "PreStepUniqueVolumeID"]


def compton_shoulder_keV(e_source_keV: float) -> float:
    """Maximum electron energy of a Compton scatter (backscatter edge)."""
    return 2.0 * e_source_keV ** 2 / (M_E_KEV + 2.0 * e_source_keV)


def _energy_gate(e1, e2, min_energy_keV, shoulder_keV, esum_lo, esum_hi):
    """Energy selection on the measured energies of one output file.

    It runs after any blur, on the numbers that are written: an event is judged
    by what was measured, whatever its true energies are.
    """
    return ((e1 >= min_energy_keV) & (e2 >= min_energy_keV)
            & (e1 < shoulder_keV) & (e1 + e2 >= esum_lo) & (e1 + e2 <= esum_hi))


def _load_hits(path):
    """The compt/phot hits of one file, sorted by trajectory then time."""
    with uproot.open(path) as f:
        d = f["Hits"].arrays(HIT_BRANCHES, library="np")
    proc = d["ProcessDefinedStep"]
    keep = (proc == "compt") | (proc == "phot")
    if not keep.any():
        return None
    eid = d["EventID"][keep].astype(np.int64)
    tid = d["TrackID"][keep].astype(np.int64)
    t = d["GlobalTime"][keep].astype(np.float64)
    h = dict(eid=eid, tid=tid, t=t, compt=(proc[keep] == "compt"))
    for c in "XYZ":
        h["p" + c.lower()] = d[f"PostPosition_{c}"][keep].astype(np.float64)
        h["s" + c.lower()] = d[f"EventPosition_{c}"][keep].astype(np.float64)
    h["edep"] = (d["TotalEnergyDeposit"][keep] * 1000.0).astype(np.float64)  # MeV -> keV
    h["rsec"], h["sub"], h["cry"] = parse_opengate_volume_id(d["PreStepUniqueVolumeID"][keep])
    del d
    # Sort by trajectory, then time (stable: ties keep file order).
    o = np.lexsort((t, tid, eid))
    h = {k: v[o] for k, v in h.items()}
    h["cid"] = gate_ids_to_crystal_id(h["rsec"], h["sub"], h["cry"]).astype(np.int64)
    return h


def _extract_run(path, cfg_kw) -> dict:
    """Candidate events of one hits file, before the energy selection.

    - crystals are grouped per trajectory in order of first appearance;
    - the energy of a crystal is the sum of its deposits in time order
      (`np.add.at` accumulates unbuffered, in index order);
    - events come out in trajectory order.
    """
    h = _load_hits(path)
    if h is None:
        return _empty()
    n = len(h["cid"])
    new_traj = np.concatenate(([True], (h["eid"][1:] != h["eid"][:-1])
                               | (h["tid"][1:] != h["tid"][:-1])))
    traj = np.cumsum(new_traj) - 1

    # (trajectory, crystal) groups; the head of a group is its earliest hit
    o = np.lexsort((np.arange(n), h["cid"], traj))
    head_sorted = np.concatenate(([True], (traj[o][1:] != traj[o][:-1])
                                  | (h["cid"][o][1:] != h["cid"][o][:-1])))
    grp = np.empty(n, dtype=np.int64)
    grp[o] = np.cumsum(head_sorted) - 1
    first = o[head_sorted]                      # earliest hit of each group
    g_traj = traj[first]

    esum = np.zeros(len(first))
    np.add.at(esum, grp, h["edep"])

    n_cry = np.bincount(g_traj, minlength=traj[-1] + 1)
    two = n_cry[g_traj] == 2
    gi = np.flatnonzero(two)                    # groups of two-crystal trajectories
    # within a trajectory the two groups are adjacent (sorted by traj); order
    # them by first appearance
    ga, gb = gi[0::2], gi[1::2]
    swap = first[gb] < first[ga]
    g1 = np.where(swap, gb, ga)
    g2 = np.where(swap, ga, gb)
    a, b = first[g1], first[g2]
    ok = h["compt"][a] & (h["rsec"][a] == h["rsec"][b]) & (h["sub"][a] == h["sub"][b])
    g1, g2, a, b = g1[ok], g2[ok], a[ok], b[ok]
    return {
        "cid_1": h["cid"][a], "cid_2": h["cid"][b],
        "e_1": esum[g1], "e_2": esum[g2],
        "rsector": h["rsec"][a].astype(np.int64),
        "x1": h["px"][a], "y1": h["py"][a], "z1": h["pz"][a],
        "x2": h["px"][b], "y2": h["py"][b], "z2": h["pz"][b],
        "src_x": h["sx"][a], "src_y": h["sy"][a], "src_z": h["sz"][a],
        "event_id": h["eid"][a],
    }


def _empty() -> dict:
    keys = ("cid_1", "cid_2", "e_1", "e_2", "rsector", "x1", "y1", "z1",
            "x2", "y2", "z2", "src_x", "src_y", "src_z", "event_id")
    ints = {"cid_1", "cid_2", "rsector", "event_id"}
    return {k: np.zeros(0, dtype=np.int64 if k in ints else np.float64) for k in keys}


def _snap_positions(cid, doi_mm, crystal_pos, config):
    """Crystal-centre position at the given depth, along the sector radial.

    Same projection as the PET endpoints (`coresi_listmode._endpoints_mm`), so
    a snapped Compton vertex and a PET endpoint mean the same thing.
    """
    sector = cid // config.crystals_per_sector
    ang = sector * config.sector_angle_rad
    pts = crystal_pos[cid].copy()
    pts[:, 0] += doi_mm * np.cos(ang)
    pts[:, 1] += doi_mm * np.sin(ang)
    return pts


def _true_doi(x, y, cid, config):
    """Depth of the true interaction point, measured from the crystal front face."""
    sector = cid // config.crystals_per_sector
    ang = sector * config.sector_angle_rad
    front_r = config.scanner_radius_mm - config.crystal_thickness_mm / 2.0
    return x * np.cos(ang) + y * np.sin(ang) - front_r


def _beta_from_energies(e1, e2):
    """Compton scattering angle (rad) from the two deposits, E_i = e1 + e2."""
    cos_beta = 1.0 - M_E_KEV * e1 / (e2 * (e1 + e2))
    return np.arccos(np.clip(cos_beta, -1.0, 1.0))


def _beta_geometric(src, v1, v2):
    """True scattering angle (rad): angle at V1 between the incoming and outgoing legs."""
    a = v1 - src
    b = v2 - v1
    cosb = np.einsum("ij,ij->i", a, b) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.arccos(np.clip(cosb, -1.0, 1.0))


def _process_run(job):
    """Everything that depends on one run alone, in the worker: extraction,
    energy blur, depth blur, snap, selections, companion columns. Returns only
    what goes to disk, already in its on-disk dtype.

    One generator per run and per source of noise: `seed + k` for the depth
    blur (vertex 1, then vertex 2), `seed + 1e6 + k` for the energy blur, so the
    numbers do not depend on how runs are distributed over the workers.
    """
    k, path, cfg_kw, o = job
    config = ScannerConfig(**cfg_kw)
    crystal_pos = build_crystal_positions(config)
    ev = _extract_run(path, cfg_kw)
    n = len(ev["e_1"])
    shoulder = compton_shoulder_keV(o["e_source_keV"])
    lo, hi = o["lo"], o["hi"]

    e1_meas = ev["e_1"]
    if o["energy_blur_keV"] > 0:
        e1_meas = ev["e_1"].copy()
        if n:
            rng = np.random.default_rng(o["seed"] + 1_000_000 + k)
            e1_meas += rng.normal(0.0, o["energy_blur_keV"], size=n)
    gate_truth = _energy_gate(ev["e_1"], ev["e_2"], o["min_energy_keV"], shoulder, lo, hi)
    gate_meas = (_energy_gate(e1_meas, ev["e_2"], o["min_energy_keV"], shoulder, lo, hi)
                 if o["energy_blur_keV"] > 0 else None)

    doi_1 = _true_doi(ev["x1"], ev["y1"], ev["cid_1"], config)
    doi_2 = _true_doi(ev["x2"], ev["y2"], ev["cid_2"], config)
    rng_doi = np.random.default_rng(o["seed"] + k)

    files = []
    for v in o["variants"]:
        if v == "truth":
            p1 = np.stack([ev["x1"], ev["y1"], ev["z1"]], axis=1)
            p2 = np.stack([ev["x2"], ev["y2"], ev["z2"]], axis=1)
        else:
            d1, d2 = doi_1.copy(), doi_2.copy()
            if v == "snap_doi":
                sigma = o["doi_fwhm_mm"] / 2.3548
                if n:
                    d1 += rng_doi.normal(0.0, sigma, size=n)
                    d2 += rng_doi.normal(0.0, sigma, size=n)
                thick = config.crystal_thickness_mm
                d1 = np.clip(d1, 0.0, thick)
                d2 = np.clip(d2, 0.0, thick)
            p1 = _snap_positions(ev["cid_1"], d1, crystal_pos, config)
            p2 = _snap_positions(ev["cid_2"], d2, crystal_pos, config)

        def rows(e1, keep):
            idx = np.flatnonzero(keep)
            arr = np.column_stack([p1[idx, 0], p1[idx, 1], p1[idx, 2], e1[idx],
                                   p2[idx, 0], p2[idx, 1], p2[idx, 2],
                                   ev["e_2"][idx], ev["rsector"][idx]]).astype(np.float32)
            return arr, idx
        files.append(rows(ev["e_1"], gate_truth))
        if o["energy_blur_keV"] > 0:
            files.append(rows(e1_meas, gate_meas))

    comp = None
    if o["companion"]:
        src = np.stack([ev["src_x"], ev["src_y"], ev["src_z"]], axis=1)
        v1 = np.stack([ev["x1"], ev["y1"], ev["z1"]], axis=1)
        v2 = np.stack([ev["x2"], ev["y2"], ev["z2"]], axis=1)
        beta_e = _beta_from_energies(ev["e_1"], ev["e_2"])
        beta_g = _beta_geometric(src, v1, v2)
        deg = 180.0 / np.pi
        comp = dict(src_xyz=src.astype(np.float32),
                    arm_deg=((beta_e - beta_g) * deg).astype(np.float32),
                    beta_geom_deg=(beta_g * deg).astype(np.float32),
                    beta_energy_deg=(beta_e * deg).astype(np.float32),
                    event_id=ev["event_id"].astype(np.int64))
    return dict(n=n, files=files, comp=comp, gate_truth=gate_truth,
                gate_meas=gate_meas)


class _Appender:
    """An HDF5 list mode (+ companion_index) grown one run at a time."""

    def __init__(self, path, tmp_path, attrs):
        self.path, self.tmp_path, self.n = path, tmp_path, 0
        self.f = h5py.File(tmp_path, "w")
        self.lm = self.f.create_dataset("listmode", shape=(0, 9), maxshape=(None, 9),
                                        dtype="float32", compression="gzip",
                                        chunks=(65536, 9))
        self.ci = self.f.create_dataset("companion_index", shape=(0,), maxshape=(None,),
                                        dtype="int64", compression="gzip", chunks=(65536,))
        self.f.attrs["columns"] = COLUMNS
        self.f.attrs["length_units"] = "mm"
        self.f.attrs["energy_units"] = "keV"
        for k, v in attrs.items():
            self.f.attrs[k] = v

    def append(self, arr, idx):
        m = len(arr)
        if m:
            self.lm.resize(self.n + m, axis=0); self.lm[self.n:] = arr
            self.ci.resize(self.n + m, axis=0); self.ci[self.n:] = idx
            self.n += m

    def close(self, extra_attrs):
        for k, v in extra_attrs.items():
            self.f.attrs[k] = v
        self.f.close()


def generate(
    hits_dir,
    out_dir,
    tag: str,
    variant=None,
    companion: bool = False,
    energy_blur_keV: float = 0.0,
    doi_fwhm_mm: float = 3.0,
    min_energy_keV: float = 50.0,
    e_source_keV: float = 511.0,
    photopeak_frac: float = 0.15,
    seed: int = 20260823,
    n_workers: int = 20,
    n_runs: int | None = None,
    n_sectors: int = DEFAULT_CONFIG.n_sectors,
    scanner_radius_mm: float = DEFAULT_CONFIG.scanner_radius_mm,
) -> dict:
    """Write the Compton listmodes of a simulation (see the module docstring).

    Parameters
    ----------
    hits_dir : path
        Directory with the ``*_hits.root`` files.
    out_dir : path
        Directory of the output files.
    tag : str
        Suffix of the file names.
    variant : str or sequence of str, optional
        Any of ``truth``, ``snap``, ``snap_doi``; default: all three.
    companion : bool
        Also write ``companion_<tag>.npz``.
    energy_blur_keV : float
        Standard deviation of the error on E1 of the additional files (0: none).
    doi_fwhm_mm : float
        Depth blur of ``snap_doi``.
    min_energy_keV, e_source_keV, photopeak_frac : float
        Energy selection.
    seed : int
        Base seed of the random generators.
    n_workers : int
        Number of worker processes.
    n_runs : int, optional
        Use only the first ``n_runs`` files (None or 0: all).
    n_sectors, scanner_radius_mm
        Scanner layout of the simulation.

    Returns
    -------
    dict
        ``listmodes``: {path: number of events} of the files written;
        ``companion``: path of the companion table, or None;
        ``n_runs``: input files used;
        ``n_candidates``: candidate events before the energy selection;
        ``n_gate_true``: candidates that pass it with the true energies;
        ``n_gate_measured``: candidates that pass it with the blurred E1, or
        None without blur.

    Raises
    ------
    ConfigError
        Unknown or repeated variant, or ``n_workers`` < 1.
    NoEventsError
        No input file, no candidate, or no event passes the energy selection
        with the true energies.
    """
    variants = [variant] if isinstance(variant, str) else list(variant or VARIANTS)
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown or len(set(variants)) != len(variants):
        raise ConfigError(f"variant must be distinct values among {', '.join(VARIANTS)}; "
                          f"got {', '.join(variants)}")
    if n_workers < 1:
        raise ConfigError(f"n_workers must be at least 1, not {n_workers}")
    hits_dir = str(hits_dir)
    cfg_kw = dict(n_sectors=n_sectors, scanner_radius_mm=scanner_radius_mm)

    runs = sorted(glob.glob(f"{hits_dir.rstrip('/')}/*_hits.root"))
    if not runs:
        raise NoEventsError(f"No *_hits.root in {hits_dir}")
    if n_runs:
        runs = runs[:n_runs]

    lo = e_source_keV * (1.0 - photopeak_frac)
    hi = e_source_keV * (1.0 + photopeak_frac)
    shoulder = compton_shoulder_keV(e_source_keV)
    logger.info("%d runs, %d workers", len(runs), n_workers)
    logger.info("selection: 2 crystals of one submodule, first one starting with compt, "
                "energy summed per crystal")
    logger.info("energies: E1,E2 >= %s keV, E1 < %.2f keV (Compton edge), E1+E2 in "
                "[%.2f, %.2f], applied per file on the measured energies",
                min_energy_keV, shoulder, lo, hi)
    logger.info("variants: %s%s", ", ".join(variants),
                f"  (+ energy blur {energy_blur_keV} keV)" if energy_blur_keV else "")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{tag}.tmp-", dir=out_dir))
    opts = dict(variants=variants, energy_blur_keV=energy_blur_keV,
                doi_fwhm_mm=doi_fwhm_mm, min_energy_keV=min_energy_keV,
                e_source_keV=e_source_keV, lo=lo, hi=hi, seed=seed,
                companion=True)
    base_attrs = {
        "generator": "metreco compton truth-listmode",
        "generator_version": 2,
        "hits_dir": hits_dir,
        "n_runs": len(runs),
        "cx_rule": ("2 crystals in one submodule, first starting with compt, "
                    "per-crystal energy sum (adder)"),
        "min_energy_keV": min_energy_keV,
        "e_source_keV": e_source_keV,
        "compton_shoulder_keV": shoulder,
        "esum_window_keV": [lo, hi],
        "seed": seed,
        "truth_vertices": True,
    }
    outs = []   # one appender per output file, in the order _process_run emits them
    comp_fh = {}
    try:
        def appender(name, attrs):
            outs.append(_Appender(out_dir / name, tmp / name, attrs))

        for v in variants:
            attrs = dict(base_attrs, variant=v, planar_snap=(v != "truth"))
            if v == "snap_doi":
                attrs["doi_blur_fwhm_mm"] = doi_fwhm_mm
                attrs["doi_blur_sigma_mm"] = doi_fwhm_mm / 2.3548
            appender(f"compton_{v}_{tag}.h5", dict(attrs, energy_blur_sigma_keV=0.0))
            if energy_blur_keV > 0:
                appender(f"compton_{v}_eblur{energy_blur_keV:g}_{tag}.h5",
                         dict(attrs, energy_blur_sigma_keV=energy_blur_keV,
                              energy_blur_note="gaussian on E1 only; E2 untouched; "
                                               "the full energy gate runs on the blurred E1"))

        # companion columns are staged on disk and packed into the .npz at the end
        for c in COMPANION_COLUMNS:
            comp_fh[c] = open(tmp / f"{c}.bin", "wb")

        jobs = [(k, r, cfg_kw, opts) for k, r in enumerate(runs)]
        n_tot = n_gate_t = n_gate_m = n_moved = 0
        n_per_run = []
        offset = 0
        window = 2 * n_workers
        # "spawn": forking a process that has threads (torch, numpy) can
        # deadlock, and the default start method differs between Pythons.
        ex = ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=multiprocessing.get_context("spawn"))
        try:
            # results are consumed in RUN ORDER (the output is a function of the
            # input alone), with at most `window` runs in flight
            pending = [ex.submit(_process_run, j) for j in jobs[:window]]
            nxt = window
            for k in range(len(jobs)):
                res = pending.pop(0).result()
                if nxt < len(jobs):
                    pending.append(ex.submit(_process_run, jobs[nxt]))
                    nxt += 1
                n = res["n"]
                for app, (arr, idx) in zip(outs, res["files"]):
                    app.append(arr, idx + offset)
                c = res["comp"]
                c["run_id"] = np.full(n, k, dtype=np.int64)
                c["gate_truth"] = res["gate_truth"]
                for col in COMPANION_COLUMNS:
                    comp_fh[col].write(np.ascontiguousarray(c[col]).tobytes())
                n_tot += n
                n_per_run.append(n)
                offset += n
                n_gate_t += int(res["gate_truth"].sum())
                if res["gate_meas"] is not None:
                    n_gate_m += int(res["gate_meas"].sum())
                    n_moved += int((res["gate_meas"] != res["gate_truth"]).sum())
        finally:
            ex.shutdown(cancel_futures=True)
        for fh in comp_fh.values():
            fh.close()

        n_per_run = np.array(n_per_run)
        logger.info("%s two-crystal candidates before the energy selection (%.0f +- %.0f "
                    "per run)", f"{n_tot:,}", n_per_run.mean(), n_per_run.std())
        if n_tot == 0:
            raise NoEventsError("no two-crystal CX candidate in the input")
        logger.info("selection on true E:     %s / %s (%.1f %%)", f"{n_gate_t:,}",
                    f"{n_tot:,}", 100 * n_gate_t / n_tot)
        if energy_blur_keV > 0:
            logger.info("selection on measured E: %s / %s (%.1f %%), %s events (%.2f %%) "
                        "cross it because of the blur", f"{n_gate_m:,}", f"{n_tot:,}",
                        100 * n_gate_m / n_tot, f"{n_moved:,}", 100 * n_moved / n_tot)
        if n_gate_t == 0:
            raise NoEventsError("no event survived the energy gate")

        for app in outs:
            app.close(dict(n_candidates=n_tot, n_after_energy_gate=app.n))

        comp = None
        if companion:
            comp = out_dir / f"companion_{tag}.npz"
            _write_companion(tmp, tmp / comp.name)

        for app in outs:
            os.replace(app.tmp_path, app.path)
            logger.info("wrote %s  (%s events)", app.path, f"{app.n:,}")
        if comp is not None:
            os.replace(tmp / comp.name, comp)
            logger.info("wrote %s  (%s rows)", comp, f"{n_tot:,}")
    finally:
        for app in outs:
            app.f.close()
        for fh in comp_fh.values():
            fh.close()
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "listmodes": {app.path: app.n for app in outs},
        "companion": comp,
        "n_runs": len(runs),
        "n_candidates": n_tot,
        "n_gate_true": n_gate_t,
        "n_gate_measured": n_gate_m if energy_blur_keV > 0 else None,
    }


def _write_companion(stage, path):
    """Pack the staged columns into the companion table.

    One row per candidate, i.e. before the energy selection, because the
    selection runs per output file. Everything here is truth.
    """
    def staged(col):
        dt, w = COMPANION_COLUMNS[col]
        m = np.memmap(stage / f"{col}.bin", dtype=dt, mode="r")
        return m.reshape(-1, w) if w > 1 else m

    np.savez_compressed(path, **{c: staged(c) for c in COMPANION_COLUMNS
                                 if c != "gate_truth"})
    # statistics of the selected events only: below the thresholds the angle
    # computed from the energies is meaningless
    arm = np.asarray(staged("arm_deg"))[np.asarray(staged("gate_truth"))].astype(np.float64)
    logger.info("arm_deg of the events selected on true E: median %+.3f deg, "
                "68 %% of |arm| below %.2f deg",
                np.median(arm), np.percentile(np.abs(arm), 68))
