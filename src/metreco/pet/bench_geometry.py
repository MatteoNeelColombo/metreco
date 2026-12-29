"""Geometry of a two-head rotating-plate bench: measure it and correct the events.

The bench
---------
Two detector heads face each other and do not move, or only one of them swings
around the other on an arm. The source sits on a plate that rotates between
acquisitions. Call "plate 30" the file acquired with the plate at 30 degrees.

Input convention
----------------
The crystal identifiers of each input listmode place the two heads on two
sectors of a virtual 12-sector ring, as if the heads had turned around a still
source by the plate angle, about the centre of the heads (the origin of the
model): the fixed head on sector plate/30, the moving head on sector
(plate + arm)/30, with arm = 180 when the heads face each other. Plate and arm
angles are multiples of 30 degrees. That mapping is exact only if the plate axis passes through the centre
of the heads, the sense of rotation is the assumed one and the arm turns about
that same centre. A real bench need not satisfy any of these, and the error is
easy to miss: a point source is elongated or doubled in the radial direction
while the image still looks plausible. Run this on every acquisition of such a
bench before reconstructing it.

Frames (2-D, in the transaxial plane; z is not changed)
-------------------------------------------------------
model
    The virtual ring of the input convention, around the origin.
head
    The model turned back by the plate angle: the fixed head on +x, the moving
    head at the arm angle. This is the bench as seen from the heads.
plate
    The head frame moved to the plate axis C and turned back by s * plate, so
    that a source fixed on the plate is fixed here. The image is reconstructed
    in this frame, centred on the plate axis. s = +1 if the source moves
    counter-clockwise in the head frame as the plate angle grows, else -1.

Method
------
``locate`` takes one listmode per file, named ``arm_A_plate_P.h5`` (or
``plate_P.h5``, arm 180). For each it finds the point closest to all the lines
of response (a robust least-squares fit), which for a compact source is its
position in the head frame. Over the plate angles these points lie on a circle:
its centre is the plate axis C, its radius the distance of the source from the
axis, and the direction in which the points run along it gives s. The source
must not sit on the plate axis, where the circle shrinks to a point; a few mm
are enough. C belongs to the bench, so it can be measured with one source and
used for another acquisition.

With files at arm angles other than 180 it also measures why their lines miss
the source found at 180 on the same plate, under two hypotheses: the arm angles
differ from the nominal ones (``arm_true``), or they are right and the arm turns
about a pivot away from the centre of the heads (``Ca``). The two explain the
lines equally well; which one to use follows from the mechanics of the bench.

``correct`` maps the endpoints of every event into the plate frame and writes
one listmode and the matching sensitivity image: all pairs of active crystals of
the two heads at each (arm, plate) position, with all pairs of depth bins
weighted by the attenuation in the crystal, moved by the same transform and
back-projected.

All the files of an acquisition must have the same duration: each position
enters the sensitivity with weight 1.
"""

from __future__ import annotations

import glob
import logging
import re
from pathlib import Path

import h5py
import numpy as np
import torch

from metreco.common.geometry.constants import ScannerConfig
from metreco.common.geometry.scanner import build_crystal_positions
from metreco.common.io.listmode_hdf5 import check_crystal_ids, write_listmode
from metreco.common.io.volume_io import save_volume
from metreco.errors import ConfigError, NoEventsError

# The projector modules are imported inside the functions that use them: they
# need the optional projection library.

logger = logging.getLogger(__name__)

STEP = 30  # plate and arm step of the 12-sector bench (deg)


def _scanner(n_doi_bins):
    """The virtual ring on which the input listmodes are defined.

    12 sectors, each 32 crystals across and 16 along the axis; front faces at
    101 mm from the origin (1 mm of light guide in front of the crystals).
    """
    return ScannerConfig(n_sectors=12, scanner_radius_mm=111.0, crystals_per_sector_trans=32,
                         crystals_per_sector_axial=16, crystals_per_sipm_trans=2,
                         crystals_per_sipm_axial=2, n_doi_bins=n_doi_bins)


def _rot(a):
    """2-D rotation matrix, counter-clockwise by `a` radians."""
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _parse(f):
    """(arm, plate) angles in degrees from the name of a per-file listmode."""
    arm = re.search(r"arm_?(\d+)", Path(f).name)
    plate = re.search(r"plate_?(\d+)", Path(f).name)
    if plate is None:
        raise ConfigError(f"{f}: the file name must contain the plate angle, "
                          "as in arm_180_plate_30.h5 or plate_30.h5")
    return (int(arm.group(1)) if arm else 180), int(plate.group(1))


def _files(d, arms=None):
    """The .h5 files of `d` sorted by (arm, plate), optionally only of some arms."""
    out = sorted(glob.glob(str(Path(d) / "*.h5")), key=_parse)
    return [f for f in out if arms is None or _parse(f)[0] in arms]


# the event datasets that locate reads; correct also carries the energies over
_ENDPOINT_KEYS = ("crystal_id_1", "crystal_id_2", "doi_1_mm", "doi_2_mm")
_ENERGY_KEYS = ("energy_1_keV", "energy_2_keV")


def _load(f, required=_ENDPOINT_KEYS):
    """The event datasets of a listmode as a dict of arrays.

    ``ConfigError`` unless those of ``required`` are there, one value per event.
    """
    try:
        with h5py.File(f, "r") as h:
            events = {k: v[:] for k, v in h["events"].items()}
    except (OSError, KeyError, AttributeError, TypeError, ValueError) as error:
        raise ConfigError(f"{f}: not a readable metreco PET listmode: {error}") from error
    missing = [k for k in required if k not in events]
    if missing:
        raise ConfigError(f"{f}: not a metreco PET listmode with DOI and energies, it has "
                          f"no {', '.join(missing)}")
    shapes = {events[k].shape for k in required}
    if len(shapes) != 1 or len(shapes.pop()) != 1:
        raise ConfigError(f"{f}: the event datasets must be lists of one value per event")
    check_crystal_ids(f, events["crystal_id_1"], events["crystal_id_2"],
                      _scanner(1).n_crystals)
    return events


def model_endpoints(D, plate, cfg):
    """Endpoints in the model frame, oriented so that the first one is on the fixed head."""
    from metreco.pet.projector.endpoints import build_endpoints_doi

    c1, c2 = D["crystal_id_1"].astype(np.int64), D["crystal_id_2"].astype(np.int64)
    a, b = build_endpoints_doi(c1, c2, D["doi_1_mm"], D["doi_2_mm"], cfg)
    sw = (c1 // cfg.crystals_per_sector) != (plate // STEP) % 12
    return (np.where(sw[:, None], b, a).astype(float), np.where(sw[:, None], a, b).astype(float), sw)


def to_head_frame(p, plate, arm, on_moving, Ca=np.zeros(2), sa=1, arm_true=None):
    """Model-frame points (N,3) -> head frame (fixed head on +x).

    arm_true maps a nominal arm angle to the angle the moving head really reached
    (deg); the head is turned by the difference about the arm pivot. Ca is the arm
    pivot (the moving head turns about it, not about the origin, away from 180 deg);
    sa = -1 puts the moving head at -arm instead of +arm."""
    xy = p[:, :2] @ _rot(-np.radians(plate)).T
    if arm_true and arm in arm_true and np.any(on_moving):
        xy[on_moving] = (xy[on_moving] - Ca) @ _rot(np.radians(arm_true[arm] - arm)).T + Ca
    if arm != 180 and np.any(on_moving):
        m = xy[on_moving]
        if sa == -1:
            m = m @ _rot(np.radians(-2 * arm)).T
        m = m + (np.eye(2) - _rot(np.radians(sa * arm - 180))) @ Ca
        xy[on_moving] = m
    return xy


def to_plate_frame(p, plate, arm, on_moving, C, s, Ca=np.zeros(2), sa=1, arm_true=None):
    q = p.copy()
    q[:, :2] = (to_head_frame(p, plate, arm, on_moving, Ca, sa, arm_true) - C) @ _rot(-s * np.radians(plate)).T
    return q


def closest_point(a, b, n_iter=10):
    """Robust (IRLS, ~L1) 2-D point closest to the lines a->b."""
    d = b - a
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    x = np.zeros(2)
    for _ in range(n_iter):
        w = 1.0 / np.maximum(np.abs(((x - a) * n).sum(1)), 0.3)
        A = (w[:, None, None] * n[:, :, None] * n[:, None, :]).sum(0)
        x = np.linalg.solve(A, (w[:, None] * n * (n * a).sum(1, keepdims=True)).sum(0))
    return x


def fit_circle(P):
    A = np.c_[P, np.ones(len(P))]
    D, E, F = np.linalg.lstsq(A, -(P ** 2).sum(1), rcond=None)[0]
    c = -0.5 * np.array([D, E])
    r = np.sqrt(c @ c - F)
    return c, r, np.linalg.norm(P - c, axis=1) - r


def locate(lm_dir, min_events: int = 2000, doi_bins: int = 10) -> dict:
    """Measure the plate axis, the sense of rotation and the arm geometry.

    Parameters
    ----------
    lm_dir : path
        Directory with one listmode per file, ``arm_A_plate_P.h5`` or
        ``plate_P.h5``.
    min_events : int
        Files with fewer events are reported but not used.
    doi_bins : int
        Depth bins of the scanner description (the events keep their own depth).

    Returns
    -------
    dict
        ``files``: list of dicts ``arm``, ``plate``, ``source_mm`` (x, y in the
        head frame), ``n_events``, ``used``;
        ``circles``: {arm: dict ``C`` (x, y), ``radius_mm``, ``rms_mm``,
        ``slope`` (d angle / d plate), ``s``} for the arms with at least 3
        usable files; the values of ``C`` and ``s`` to give to ``correct`` are
        those of arm 180;
        ``arm_true``: {nominal arm: angle reached, deg} for the other arms;
        ``Ca_x``: x of the arm pivot (mm) if the arm angles are exact, or None
        without files at other arms.

    Raises
    ------
    NoEventsError
        No listmode in ``lm_dir``, or none with ``min_events`` events.
    ConfigError
        A file name without a plate angle.
    """
    cfg = _scanner(doi_bins)
    fl = _files(lm_dir)
    if not fl:
        raise NoEventsError(f"no *.h5 listmode in {lm_dir}")
    rows = []
    for f in fl:
        arm, plate = _parse(f)
        D = _load(f)
        a, b, _ = model_endpoints(D, plate, cfg)
        n = len(a)
        if n == 0:
            logger.info("arm %3d plate %3d: no event", arm, plate)
            rows.append((arm, plate, np.full(2, np.nan), n))
            continue
        xa = to_head_frame(a, plate, arm, np.zeros(n, bool))
        xb = to_head_frame(b, plate, arm, np.ones(n, bool))
        x = closest_point(xa, xb)
        rows.append((arm, plate, x, n))
        logger.info("arm %3d plate %3d: source in head frame (%+7.2f, %+7.2f) mm  N=%d%s",
                    arm, plate, x[0], x[1], n,
                    "" if n >= min_events else "   (too few events: not used)")
    if not any(r[3] >= min_events for r in rows):
        raise NoEventsError(f"no file of {lm_dir} has {min_events} events")
    result = {
        "files": [dict(arm=r[0], plate=r[1], source_mm=r[2], n_events=r[3],
                       used=r[3] >= min_events) for r in rows],
        "circles": {}, "arm_true": {}, "Ca_x": None,
    }
    for arm in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == arm and r[3] >= min_events]
        if len(sel) < 3:
            logger.info("arm %d: fewer than 3 usable files, no circle", arm)
            continue
        P = np.array([r[2] for r in sel])
        ph = np.array([r[1] for r in sel])
        c, r, res = fit_circle(P)
        ang = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])[np.argsort(ph)])
        slope = np.polyfit(np.radians(np.sort(ph)), ang, 1)[0]
        s = 1 if slope > 0 else -1
        rms = np.sqrt((res ** 2).mean())
        result["circles"][arm] = dict(C=c, radius_mm=float(r), rms_mm=float(rms),
                                      slope=float(slope), s=s)
        logger.info("arm %d: plate axis C = (%+.2f, %+.2f) mm, source %.2f mm from it, "
                    "rms %.2f mm, d(angle)/d(plate) = %+.2f -> s = %+d",
                    arm, c[0], c[1], r, rms, slope, s)
    # Arms other than 180: the angle the moving head really reached, from the plates that also
    # have an arm-180 file (the source is where the arm-180 LORs put it).
    ref = {r[1]: r[2] for r in rows if r[0] == 180 and r[3] >= min_events}
    usable = []                                                     # (arm, plate, xa, xb) for the pivot fit
    for arm in sorted({r[0] for r in rows} - {180}):
        eps = []
        for f in _files(lm_dir, {arm}):
            plate = _parse(f)[1]
            if plate not in ref:
                continue
            a, b, _ = model_endpoints(_load(f), plate, cfg)
            if len(a) < min_events:
                continue
            xa = to_head_frame(a, plate, arm, np.zeros(len(a), bool))
            xb0 = to_head_frame(b, plate, arm, np.ones(len(b), bool))
            usable.append((arm, plate, xa, xb0))

            def off(e):
                xb = xb0 @ _rot(np.radians(e)).T
                d = xb - xa
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                t = ((ref[plate] - xa) * np.stack([-d[:, 1], d[:, 0]], 1)).sum(1)
                core = np.abs(t) < 6
                return np.median(t[core]) if core.sum() > 100 else np.nan
            es = np.arange(-8, 8.01, 0.25)
            v = np.array([off(e) for e in es])
            k = [i for i in range(len(es) - 1) if np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] <= 0]
            if k:
                i = k[np.argmin([abs(es[j]) for j in k])]
                e = es[i] - v[i] * (es[i + 1] - es[i]) / (v[i + 1] - v[i])
                eps.append(e)
                logger.info("arm %d plate %d: moving head really at %.2f deg (LOR median offset "
                            "%+.2f mm at nominal)", arm, plate, arm + e, off(0))
        if eps:
            result["arm_true"][arm] = float(arm + np.mean(eps))
            logger.info("arm %d: true angle %.2f deg (spread %.2f deg over %d plates)",
                        arm, arm + np.mean(eps), np.ptp(eps), len(eps))
    if result["arm_true"]:
        logger.info("to correct for this, give EITHER arm_true %s (arm angles off, pivot "
                    "at the origin)",
                    " ".join(f"{a}={v:.1f}" for a, v in result["arm_true"].items()))
    # The same LOR shifts, read the other way: arm angles exact, but the arms turn
    # about a pivot on the head axis, away from the centre of the heads.
    if usable:
        def med_off(cx):
            v = []
            for arm, plate, xa, xb in usable:
                th = np.radians(arm - 180)
                xb2 = xb + (np.eye(2) - _rot(th)) @ np.array([cx, 0.0])
                d = xb2 - xa
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                t = ((ref[plate] - xa) * np.stack([-d[:, 1], d[:, 0]], 1)).sum(1)
                core = np.abs(t) < 6
                v.append(np.median(t[core]) if core.sum() > 100 else 6.0)   # empty window: worst case
            return np.array(v)
        grid = np.arange(-30, 30.01, 0.25)
        cost = [np.sum(med_off(cx) ** 2) for cx in grid]
        cx = grid[int(np.argmin(cost))]
        result["Ca_x"] = float(cx)
        logger.info("arm pivot on the head axis: x = %+.2f mm (arm angles exact); per-file "
                    "LOR offsets %s mm", cx, " ".join(f"{v:+.2f}" for v in med_off(cx)))
        logger.info("OR give Ca %.2f 0 (equivalent for the LORs)", cx)
    return result


def correct(
    lm_dir,
    C,
    s: int,
    out_dir,
    sens_out,
    arms=(180,),
    arm_true=(),
    Ca=(0.0, 0.0),
    sa: int = 1,
    image_shape=(120, 120, 51),
    fov_mm=(120.0, 120.0, 51.0),
    fov_radius: float = 30.0,
    fov_half_height: float = 10.0,
    psf: float = 1.0,
    outer: int = 1,
    doi_bins: int = 10,
    fixed_depth: float | None = None,
    device: str = "cuda",
) -> dict:
    """Write the listmode and the sensitivity in the frame of the plate.

    The listmode carries explicit endpoints, which the reconstruction uses as
    they are.

    Parameters
    ----------
    lm_dir : path
        Directory with one listmode per file (as for ``locate``), each with the
        depths and the energies of the events.
    C : (float, float)
        Plate axis in the head frame (mm), from ``locate``.
    s : {1, -1}
        +1 if the source turns counter-clockwise in the head frame as the plate
        angle grows, -1 otherwise; from ``locate``.
    out_dir : path
        The listmode is written to ``out_dir/corrected.h5``. A reconstruction
        reads every .h5 of its listmode directory: keep nothing else there.
    sens_out : path
        Sensitivity image, outside ``out_dir``.
    arms : sequence of int
        Arm angles to use.
    arm_true : sequence of str
        ``"NOMINAL=TRUE"`` pairs, e.g. ``"150=151.0"``: the angle that the
        moving head really reached.
    Ca : (float, float)
        Pivot of the arm in the head frame (mm).
    sa : {1, -1}
        -1: the arm turns opposite to the sense of the input convention. This
        value has not been verified on data.
    image_shape, fov_mm
        Grid of the sensitivity; the same as the reconstruction.
    fov_radius, fov_half_height : float
        The sensitivity is zero outside this cylinder (mm; a half height of 0
        means no axial limit).
    psf : float
        Sigma of the image-space Gaussian PSF (mm), as in the reconstruction.
    outer : int
        Rings of SiPMs at the edge of each submodule that were switched off.
    doi_bins : int
        Depth bins, as in the reconstruction.
    fixed_depth : float, optional
        Ignore the measured depth and put every endpoint at this distance from
        the front face (mm), for events and sensitivity alike.
    device : str
        "cuda", "cpu" or "auto", for the sensitivity. The CPU needs the CPU
        build of the projector.

    Returns
    -------
    dict
        ``listmode`` and ``sensitivity`` (files written), ``n_events``,
        ``n_files``, ``positions`` (the (arm, plate) pairs),
        ``sensitivity_max``.

    Raises
    ------
    ConfigError
        ``s`` or ``sa`` not +1 or -1, or a malformed ``arm_true``.
    NoEventsError
        No file for ``arms``, or no event in them.
    DeviceError, BackendError
        The projector cannot work on ``device``. Nothing has been written.
    """
    if s not in (-1, 1) or sa not in (-1, 1):
        raise ConfigError(f"s must be 1 or -1, and so must sa (got s={s}, sa={sa})")
    try:
        arm_true = {int(k): float(v) for k, v in (kv.split("=") for kv in arm_true)}
    except ValueError:
        raise ConfigError(f"arm_true takes NOMINAL=TRUE pairs, got {list(arm_true)}") from None
    C, Ca = np.array(C, dtype=float), np.array(Ca, dtype=float)
    fl = _files(lm_dir, set(arms))
    if not fl:
        raise NoEventsError(f"no files for arms {list(arms)} in {lm_dir}")
    # every file is read, and so checked, before anything is written
    keys = _ENDPOINT_KEYS + _ENERGY_KEYS
    if not sum([len(_load(f, keys)["crystal_id_1"]) for f in fl]):
        raise NoEventsError(f"no event in the files of arms {list(arms)} in {lm_dir}")
    from metreco.pet.projector.projector import back_project, projector_device, projector_version
    from metreco.pet.system.sensitivity import is_outer_sipm_crystal, make_cylindrical_mask

    dev = projector_device(device)
    cfg = _scanner(doi_bins)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    acc = {k: [] for k in [*keys, "ep1", "ep2"]}
    combos = []
    for f in fl:
        arm, plate = _parse(f)
        D = _load(f)
        if fixed_depth is not None:                            # no DOI: every endpoint at one depth
            D["doi_1_mm"] = np.full_like(D["doi_1_mm"], fixed_depth)
            D["doi_2_mm"] = np.full_like(D["doi_2_mm"], fixed_depth)
        a, b, sw = model_endpoints(D, plate, cfg)
        pa = to_plate_frame(a, plate, arm, np.zeros(len(a), bool), C, s, Ca, sa, arm_true)
        pb = to_plate_frame(b, plate, arm, np.ones(len(b), bool), C, s, Ca, sa, arm_true)
        acc["ep1"].append(np.where(sw[:, None], pb, pa).astype(np.float32))   # original event order
        acc["ep2"].append(np.where(sw[:, None], pa, pb).astype(np.float32))
        for k in keys:
            acc[k].append(D[k])
        combos.append((arm, plate))
    cat = {k: np.concatenate(v) for k, v in acc.items()}
    lm = out / "corrected.h5"
    write_listmode(lm, cat["crystal_id_1"], cat["crystal_id_2"], cat["doi_1_mm"], cat["doi_2_mm"],
                   cat["energy_1_keV"], cat["energy_2_keV"], None, cat["ep1"], cat["ep2"], cfg)
    note = (f"bench geometry corrected by metreco.pet.bench_geometry: C={C.tolist()} s={s} arm_true={arm_true} "
            f"Ca={Ca.tolist()} sa={sa} arms={sorted(set(a for a, _ in combos))} from {lm_dir}"
            + (f"; DOI ignored, endpoints at {fixed_depth} mm" if fixed_depth is not None else ""))
    with h5py.File(lm, "a") as h:
        h.attrs["bench_geometry"] = note
    logger.info("listmode: %s events from %d files -> %s",
                f"{len(cat['crystal_id_1']):,}", len(combos), lm)

    # Sensitivity: every active crystal pair of each (arm, plate) head pair, every
    # DOI-bin pair with the attenuation weights of metreco's PET sensitivity, mapped
    # to the plate frame by the same transform as the events, back-projected.
    shape = tuple(image_shape)
    vox = np.array(fov_mm, np.float32) / np.array(shape)
    origin = torch.as_tensor((-(np.array(shape, np.float32) / 2) + 0.5) * vox, device=dev)
    voxsize = torch.as_tensor(vox, device=dev)
    psf_voxels = tuple(psf / v for v in vox) if psf > 0 else None
    front = build_crystal_positions(cfg)
    cpg = cfg.crystals_per_sector
    # attenuation of LYSO (Lu1.8Y0.2SiO5, 7.1 g/cm3) at 511 keV, 1/mm: XCOM total
    # with coherent scattering
    mu, n_doi = 0.0820, cfg.n_doi_bins
    edges, nodes = cfg.doi_bin_edges_mm, cfg.doi_bin_centers_mm
    fixed = fixed_depth is not None
    if fixed:                                                       # one depth, unit weight (as metreco without DOI)
        n_doi, nodes = 1, np.array([fixed_depth])
    sens = torch.zeros(shape, dtype=torch.float32, device=dev)
    for arm, plate in combos:
        s_fixed, s_moving = (plate // STEP) % 12, ((plate + arm) // STEP) % 12
        ca = np.arange(s_fixed * cpg, (s_fixed + 1) * cpg)
        cb = np.arange(s_moving * cpg, (s_moving + 1) * cpg)
        ca = ca[~is_outer_sipm_crystal(ca, cfg, outer)]
        cb = cb[~is_outer_sipm_crystal(cb, cfg, outer)]
        i1, i2 = np.repeat(ca, len(cb)), np.tile(cb, len(ca))
        th1, th2 = s_fixed * np.pi / 6, s_moving * np.pi / 6
        r1 = np.array([np.cos(th1), np.sin(th1), 0.0])
        r2 = np.array([np.cos(th2), np.sin(th2), 0.0])
        lor = front[i2] - front[i1]
        lor /= np.linalg.norm(lor, axis=1, keepdims=True)
        cos1 = np.clip(np.abs(lor @ -r1), 0.1, 1.0)
        cos2 = np.clip(np.abs(lor @ -r2), 0.1, 1.0)
        for d1 in range(n_doi):
            w1 = np.ones_like(cos1) if fixed else np.exp(-mu * edges[d1] / cos1) - np.exp(-mu * edges[d1 + 1] / cos1)
            xa = to_plate_frame(front[i1] + nodes[d1] * r1, plate, arm, np.zeros(len(i1), bool), C, s, Ca, sa, arm_true)
            xa_t = torch.as_tensor(xa, dtype=torch.float32, device=dev)
            for d2 in range(n_doi):
                w2 = np.ones_like(cos2) if fixed else np.exp(-mu * edges[d2] / cos2) - np.exp(-mu * edges[d2 + 1] / cos2)
                xb = to_plate_frame(front[i2] + nodes[d2] * r2, plate, arm, np.ones(len(i2), bool), C, s, Ca, sa, arm_true)
                sens += back_project(torch.as_tensor(w1 * w2, dtype=torch.float32, device=dev), xa_t,
                                     torch.as_tensor(xb, dtype=torch.float32, device=dev),
                                     shape, origin, voxsize, None, None, 10_000_000, psf_voxels)
        logger.info("sensitivity: arm %d plate %d (%s crystal pairs)", arm, plate, f"{len(i1):,}")
    sens = sens.cpu().numpy()
    sens *= make_cylindrical_mask(shape, tuple(vox), fov_radius)
    if fov_half_height > 0:
        z = (np.arange(shape[2]) + 0.5) * vox[2] - shape[2] * vox[2] / 2
        sens[:, :, np.abs(z) > fov_half_height] = 0.0
    so = Path(sens_out)
    so.parent.mkdir(parents=True, exist_ok=True)
    so = save_volume(so, sens.astype(np.float32),
                     attrs={"bench_geometry": note, "projector": projector_version(),
                            "psf_sigma_mm": psf,
                            "outer_sipm_layers": outer, "n_doi_bins": n_doi,
                            "fov_mm": list(fov_mm), "image_shape": list(shape)})
    logger.info("sensitivity -> %s  (max %.1f)", so, sens.max())
    return {"listmode": lm, "n_events": len(cat["crystal_id_1"]), "n_files": len(combos),
            "positions": combos, "sensitivity": so, "sensitivity_max": float(sens.max())}
