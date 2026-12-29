"""Ground-truth (first-photon) vertex lookup for CX events.

Each GATE hit carries its ``ProcessDefinedStep`` (``compt``, ``phot``, ``eIoni``,
``msc``, ...). The vertex that enters the Compton kinematics is the FIRST
interaction of the photon in a crystal, i.e. the hit with the earliest
``GlobalTime`` among those with process ``compt`` or ``phot``. It is not the
energy-weighted centroid, which averages over the track of the recoil electron
(``eIoni``/``msc``).

Used by the digitizer (:func:`metreco.common.io.coincidence_processor.
process_raw_singles` with ``CoincidenceConfig.cx_truth_vertices=True``) to attach
true interaction points to the CX stream. The CORESI writer then uses the
``truth_xyz_{1,2}`` columns verbatim instead of crystal-centre + DOI projection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import uproot

from metreco.common.io.gate_ids import (
    gate_ids_to_crystal_id,
    parse_opengate_volume_id,
)


def _first_photon_lookup(df: pd.DataFrame) -> dict[tuple[int, int], np.ndarray]:
    """df cols: ``eid, cid, proc, t, x, y, z``. Return ``{(eid, cid): [x, y, z]}``
    for the earliest-``t`` hit whose ``proc`` is a photon interaction
    (``'compt'``/``'phot'``) in each ``(eid, cid)`` group. Crystals with only
    electron hits (``eIoni``/``msc``/…) are absent from the returned dict."""
    ph = df[df["proc"].isin(("compt", "phot"))]
    if len(ph) == 0:
        return {}
    gi = ph.loc[ph.groupby(["eid", "cid"], sort=False)["t"].idxmin()]
    return {(int(r.eid), int(r.cid)): np.array([r.x, r.y, r.z], dtype=float)
            for r in gi.itertuples()}


def load_first_photon_lut(hits_path: str | Path) -> dict[tuple[int, int], np.ndarray]:
    """Build the ``(EventID, crystal_id) -> true (x, y, z) mm`` lookup from a GATE
    ``*_hits.root`` file (tree ``Hits``)."""
    with uproot.open(str(hits_path)) as f:
        hd = f["Hits"].arrays(
            ["EventID", "PostPosition_X", "PostPosition_Y", "PostPosition_Z",
             "ProcessDefinedStep", "GlobalTime", "PreStepUniqueVolumeID"],
            library="np",
        )
    rs, sm, cr = parse_opengate_volume_id(hd["PreStepUniqueVolumeID"])
    cid = gate_ids_to_crystal_id(rs, sm, cr)
    df = pd.DataFrame(dict(
        eid=hd["EventID"].astype(np.int64),
        cid=np.asarray(cid, dtype=np.int64),
        proc=hd["ProcessDefinedStep"].astype(str),
        t=hd["GlobalTime"],
        x=hd["PostPosition_X"],
        y=hd["PostPosition_Y"],
        z=hd["PostPosition_Z"],
    ))
    return _first_photon_lookup(df)


def attach_truth_vertices(
    cx: dict,
    hits_path: str | Path | None = None,
    lut: dict[tuple[int, int], np.ndarray] | None = None,
) -> tuple[dict, int]:
    """Attach ``truth_xyz_1``/``truth_xyz_2`` (N, 3) float32 columns to a CX events
    dict, looking up each ``(event_id, crystal_id_{1,2})`` in the first-photon LUT.

    Events whose V1 or V2 crystal has no photon vertex (electron-only deposits)
    are DROPPED; every per-event array in ``cx`` is trimmed consistently so
    downstream consumers stay aligned. Returns ``(cx, n_dropped)``.

    Pass either ``hits_path`` (LUT built from the file) or a prebuilt ``lut``.
    """
    if lut is None:
        if hits_path is None:
            raise ValueError("attach_truth_vertices needs hits_path or lut")
        lut = load_first_photon_lut(hits_path)

    eid = np.asarray(cx["event_id"], dtype=np.int64)
    if len(eid) and eid.min() < 0:
        raise ValueError(
            "CX events carry event_id=-1 (EventID branch missing in the raw-singles "
            "ROOT) — cannot pair with ground-truth hits."
        )
    cid1 = np.asarray(cx["crystal_id_1"], dtype=np.int64)
    cid2 = np.asarray(cx["crystal_id_2"], dtype=np.int64)
    n = len(eid)
    v1 = np.full((n, 3), np.nan, dtype=np.float32)
    v2 = np.full((n, 3), np.nan, dtype=np.float32)
    for j in range(n):
        a = lut.get((int(eid[j]), int(cid1[j])))
        if a is not None:
            v1[j] = a
        b = lut.get((int(eid[j]), int(cid2[j])))
        if b is not None:
            v2[j] = b

    ok = np.isfinite(v1).all(axis=1) & np.isfinite(v2).all(axis=1)
    n_drop = int((~ok).sum())
    if n_drop:
        for k in list(cx.keys()):
            cx[k] = cx[k][ok]
        v1 = v1[ok]
        v2 = v2[ok]
    cx["truth_xyz_1"] = v1
    cx["truth_xyz_2"] = v2
    return cx, n_drop
