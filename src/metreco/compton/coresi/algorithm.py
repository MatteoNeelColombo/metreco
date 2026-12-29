# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT

import copy
import hashlib
import json,h5py
import math
from logging import getLogger
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import metreco.compton.coresi.sensitivity as sensitivity_models
from metreco.common.io.volume_io import h5_path, save_volume, load_volume
from metreco.compton.coresi.single_layer_camera import SingleLayerCamera as Camera
from metreco.compton.coresi.Events import Events, energy_resolution_sigma
from metreco.compton.coresi.image import Image
from metreco.compton.coresi.system_matrix_model import SM_Model
from metreco.compton.coresi.tv import TV_dual_denoising
from metreco.errors import ConfigError, MetrecoError

logger = getLogger("CORESI")


def _background_shape(events, name: str, device):
    """Per-event weight ``a_i0`` of the additive background, or None for a_i0 = 1.

    The background enters as ``fp_i = Σ_j a_ij x_j + x_0 · a_i0``, so ``a_i0`` decides
    WHICH events the background is willing to explain.  It must not be in the range of
    the forward operator, or the split is degenerate: ``a_i0 = Σ_j a_ij u_j`` (the
    response to a uniform image) makes the likelihood invariant under
    ``(x, x_0) → (x + εu, x_0 − ε)`` and the split becomes pure initialisation noise.

    ``const``
        a_i0 = 1.  Flat in data space, simplest, most interpretable.  Caveat: it
        competes against the per-event nuisance factors inside ``fp_i`` (1/σ_arm from
        the kernel normalisation, 1/ρ², Klein-Nishina, attenuation), so a wide-kernel
        event looks background-like even when its cone passes through the source.  A
        constant background is therefore PARTLY a disguised σ_arm cut.
    ``kernel_peak``
        a_i0 = Σ_c k_c / sqrt(σ_θ,0² + σ_E² + σ_c²), the peak height of this event's own
        angular kernel at the FOV centre.  Carries the same width dependence as
        ``fp_i``, so the comparison becomes "how well does the cone explain the image"
        against "the best this event could ever do".
    ``mix_k_wide``
        a_i0 = weight of the widest Doppler mixture component.  Kept for falsification,
        not recommended: it is collinear with component K which the kernel already
        contains, and it bakes in the assumption that the tail is Doppler rather than
        mis-ordered interactions or multiplicity.
    """
    if name == "const":
        return None
    n = events.n_events
    s_sq = events.mix_s_sq.reshape(n, -1)                     # [N, K]
    k = events.mix_k.reshape(n, -1)                           # [N, K]
    if name == "kernel_peak":
        common = events.sigma_theta_sq_origin.reshape(n) + events.sigma_energy_sq.reshape(n)
        a0 = (k * torch.rsqrt(common[:, None] + s_sq)).sum(dim=1)
    elif name == "mix_k_wide":
        # select by value, not by a hardcoded last column: the per-component
        # polynomials in beta are fitted independently and can in principle cross.
        j = s_sq.argmax(dim=1, keepdim=True)
        a0 = k.gather(1, j).squeeze(1)
    else:
        raise ConfigError(f"background.shape={name!r} unknown "
                         f"(const | kernel_peak | mix_k_wide)")
    return a0.to(device).contiguous()


def _solve_background_fraction(fp, valid, a0, phi, n_bisect: int = 60):
    """Return the x_0 that makes the background carry a fraction ``phi`` of the counts.

    At the x_0 fixed point ``S_0 x_0 = Σ_i w_i`` with ``w_i = x_0 a_i0/(f_i + x_0 a_i0)``,
    so constraining ``Σ_i w_i = phi · N_valid`` is exactly constraining the background to
    ``phi·N`` counts, and ``S_0`` becomes the Lagrange multiplier instead of a quantity
    we would have to know.

    This is what makes the parameterisation usable at all.  The obvious alternative,
    ``S_0 = N`` from the identity ``Σ_j s_j x_j = N``, is WRONG twice over: that identity
    is homogeneous of degree zero under ``(s, x) → (c·s, x/c)`` so it holds at any
    normalisation and says nothing about units (and the sensitivity here IS renormalised
    to ‖s‖ = voldim); and at the fixed point ``f_i ∝ N``, making ``Σ_i 1/f_i`` intensive
    while ``N`` is extensive, so the estimated background would decay as 1/N.

    ``h(x_0) = Σ w_i − phi·N_valid`` increases monotonically from ``−phi·N_valid`` to
    ``(1−phi)·N_valid``, so the root is unique and bisection in log x_0 is safe.
    """
    f = fp[valid]
    a = a0[valid] if a0 is not None else None
    n_valid = f.numel()
    target = phi * n_valid
    med = f.median().clamp(min=1e-30)
    lo = torch.log(med * 1e-8)
    hi = torch.log(med * 1e8)
    # h is monotone, so the root is bracketed only if h(lo) < 0 < h(hi). Without
    # this check bisection converges silently to whichever endpoint is nearest
    # and the constraint Sum_i w_i = phi*N is simply not satisfied — reachable
    # because f_i spans ~13 decades in practice while the bracket is 16 wide
    # around the median.
    def _h(x_log):
        x = torch.exp(x_log)
        w = x / (f + x) if a is None else (x * a) / (f + x * a)
        return w.sum() - target
    if not (_h(lo) < 0 < _h(hi)):
        raise ConfigError(
            f"background fraction phi={phi} is not reachable within the bracket "
            f"[median(f)*1e-8, median(f)*1e8]: h(lo)={float(_h(lo)):.3e}, "
            f"h(hi)={float(_h(hi)):.3e}. Bisection would have returned a bracket "
            "endpoint and silently missed the constraint."
        )
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        x = torch.exp(mid)
        xa = x * a if a is not None else x
        h = (xa / (f + xa)).sum() - target
        lo = torch.where(h < 0, mid, lo)
        hi = torch.where(h < 0, hi, mid)
    return torch.exp(0.5 * (lo + hi))


def _optional(value, kind):
    return None if value is None else kind(value)


def _resolved_algo(algo: dict) -> dict:
    """The ``lm_algo`` settings that change the images or the run, with every
    default written out. A setting that nothing reads is left out or ``None``.
    Applying it twice gives the same result."""
    schedule = algo.get("OSEM_subset_schedule")
    if schedule is None:
        schedule = [[0, algo["OSEM_n_subsets"]]]
    cone = sensitivity_models._projector_settings(algo)
    out = {
        **{key: int(algo[key]) for key in ("last_iter", "save_every", "batch_size")},
        "first_iter": int(algo.get("first_iter", 0)),
        "OSEM_subset_schedule": sorted([int(a), int(b)] for a, b in schedule),
        "gamma": float(algo.get("gamma", 1.0)),
        "proj_impl": str(algo.get("proj_impl", "matmul")),
        **cone,
        "maximum_cone_thickness": (
            float(algo.get("maximum_cone_thickness", math.pi))
            if cone["cone_thickness"] != "par" else None),
        "use_sensitivity": bool(algo.get("use_sensitivity")),
        "sensitivity_file": (
            algo.get("sensitivity_file") if algo.get("use_sensitivity") else None),
    }

    kind = _penalty_kind(algo.get("penalty"))
    beta = float(algo.get("beta") or 0.0)
    if not beta > 0.0:
        kind = None
    rdp = kind == "rdp"
    out.update({
        "penalty": kind,
        "beta": beta if kind else 0.0,
        "penalty_precond": bool(algo.get("penalty_precond", True)) if kind else None,
        "penalty_gamma": float(algo.get("penalty_gamma", 2.0)) if rdp else None,
        "penalty_epsilon": float(algo.get("penalty_epsilon", 0.0)) if rdp else None,
        "penalty_relax": float(algo.get("penalty_relax", 0.0)),
    })

    tv = bool(algo.get("tv", False))
    out.update({
        "tv": tv,
        "alpha_tv": float(algo.get("alpha_tv", 0.0)) if tv else None,
        "n_tv_iter": int(algo.get("n_tv_iter", 50)) if tv else None,
    })

    bkg = algo.get("background") or {}
    if not bkg.get("enabled", False):
        out["background"] = {"enabled": False}
    else:
        mode = str(bkg.get("mode", "fraction"))
        ml = mode == "ml"
        out["background"] = {
            "enabled": True,
            "mode": mode,
            "shape": str(bkg.get("shape", "const")),
            "warmup_iters": int(bkg.get("warmup_iters", 10)),
            "fraction": None if ml else float(bkg.get("fraction", 0.05)),
            "S0": _optional(bkg.get("S0"), float) if ml else None,
            "gamma_scale": float(bkg.get("gamma_scale", 1.0)) if ml else None,
            "max_ratio": float(bkg.get("max_ratio", 2.0)) if ml else None,
        }
    return out


def _resolved_data(data: dict) -> dict:
    """The ``data`` settings with every default written out. A cut that is off
    is ``None`` or 0, however the configuration spells it."""
    E0 = data["E0"]
    return {
        "file_name": _optional(data.get("file_name"), str),
        "E0": [float(e) for e in E0] if isinstance(E0, (list, tuple)) else float(E0),
        "n_events": _optional(data.get("n_events"), int),
        "max_ARM_sigma": _optional(data.get("max_ARM_sigma"), float),
        "doppler_calib": _optional(data.get("doppler_calib"), str),
        "n_best": int(data["n_best"]) if data.get("n_best") else None,
        "n_subsample": int(data["n_subsample"]) if data.get("n_subsample") else None,
        "d_min": float(data.get("d_min") or 0.0),
        "E1_max": _optional(data.get("E1_max"), float),
        "E1_min": float(data["E1_min"]) if data.get("E1_min") else None,
        "ring_min": int(data.get("ring_min") or 0),
    }


def _resolved_record(record: dict) -> dict:
    """A run record, from a file or about to be written, with the settings resolved.

    The one place that says what two runs are compared on. Applying it twice
    gives the same result.
    """
    volume = record["volume"]
    return {
        **record,
        "lm_algo": _resolved_algo(record["lm_algo"]),
        "data": _resolved_data(record["data"]),
        "volume": {
            "volume_dimensions": [float(v) for v in volume["volume_dimensions"]],
            "n_voxels": [int(n) for n in volume["n_voxels"]],
            "volume_centre": [float(v) for v in volume.get("volume_centre", [0, 0, 0])],
            "mask_radius_mm": sensitivity_models._mask_radius_mm(volume),
        },
    }


def _record_differences(before: dict, now: dict) -> tuple[list, list]:
    """Compare two resolved records.

    Returns ``(differences, unknown)``: ``(key, before, now)`` for the keys that
    differ, and the keys of ``cameras`` and ``resolved_inputs`` that ``before``
    does not hold, which cannot be checked.
    """
    diffs, unknown = [], []
    for section in ("lm_algo", "data", "volume", "resolved_forward_model"):
        old, new = before.get(section) or {}, now[section]
        for key in sorted(set(old) | set(new)):
            b, n = old.get(key), new.get(key)
            if b == n:
                continue
            # an older record may name the file without the .h5 that is read
            if key == "sensitivity_file" and b and n and h5_path(b) == h5_path(n):
                continue
            if not (isinstance(b, dict) and isinstance(n, dict)):
                diffs.append((f"{section}.{key}", b, n))
                continue
            # Of a block that one side switches off, only the switch is named.
            off = b.get("enabled") is False or n.get("enabled") is False
            diffs.extend((f"{section}.{key}.{k}", b.get(k), n.get(k))
                         for k in (["enabled"] if off else sorted(set(b) | set(n)))
                         if b.get(k) != n.get(k))

    old, new = before.get("cameras"), now["cameras"]
    if old is None:
        unknown.append("cameras")
    elif len(old) != len(new):
        diffs.append(("cameras.number", len(old), len(new)))
    else:
        for name in new[0]:
            if any(name not in camera for camera in old):
                unknown.append(f"cameras.{name}")
                continue
            values = [c[name] for c in old], [c[name] for c in new]
            if not sensitivity_models.same_camera_value(name, *values):
                diffs.append((f"cameras.{name}", *values))

    old, new = before.get("resolved_inputs"), now["resolved_inputs"]
    if old is None:
        unknown.append("resolved_inputs")
        return diffs, unknown
    for key, n in new.items():
        if key not in old:
            unknown.append(f"resolved_inputs.{key}")
        elif old[key] != n:
            if isinstance(old[key], dict) and isinstance(n, dict):
                diffs.extend((f"resolved_inputs.{key}.{k}", old[key].get(k), n.get(k))
                             for k in sorted(set(old[key]) | set(n))
                             if old[key].get(k) != n.get(k))
            else:
                diffs.append((f"resolved_inputs.{key}", old[key], n))
    return diffs, unknown


def _as_n_subsets(difference: tuple) -> tuple:
    """A difference of the subset schedule, in the words of ``OSEM_n_subsets``."""
    def count(schedule):
        if isinstance(schedule, list) and len(schedule) == 1 and schedule[0][0] == 0:
            return schedule[0][1]
        return schedule

    _, before, now = difference
    return "lm_algo.OSEM_n_subsets", count(before), count(now)


def _listmode_digest(path) -> dict:
    """File name, number of rows and a digest of the first and last rows."""
    with h5py.File(path, "r") as f:
        table = f["listmode"]
        rows = table.shape[0]
        ends = table[:100].tobytes() + table[max(rows - 100, 0):].tobytes()
    return {"name": Path(path).name, "rows": int(rows),
            "sha256": hashlib.sha256(ends).hexdigest()}


# Linux caps a single path component at 255 bytes. `_run_tag` concatenates every
# resolved field, which with a penalty tag can exceed that, and the failure would
# come only after the events are loaded. Cap it, but ONLY when it overflows, so
# that a name that fits stays readable and unchanged.
_NAME_MAX = 255


def _cap_component(name: str, limit: int = _NAME_MAX) -> str:
    """`name` shortened to `limit` bytes, keeping it distinct from its siblings.

    The head is what a human reads (shape, algorithm, cuts), the tail is the
    sensitivity file — so drop from the middle and re-attach a digest of the
    WHOLE original, which keeps distinct runs distinct even when the visible
    parts coincide.
    """
    if len(name) <= limit:
        return name
    digest = hashlib.sha1(name.encode()).hexdigest()[:12]
    keep = limit - len(digest) - 4          # 4 = the "__" before and after
    head = keep * 2 // 3
    return f"{name[:head]}__{name[len(name) - (keep - head):]}__{digest}"



# --- Roughness priors -------------------------------------------------------
# Both priors share one structure (Fessler): 26 neighbours, isotropic 1/distance
# weights, and ZERO padding at the support boundary — outside the support there
# genuinely is no activity, so 0 is the true neighbour value (see the long note
# in `_grad_penalty`). They differ only in the potential:
#
#   quadratic   psi = (xj-xk)^2                       -> grad is a convolution
#   rdp         psi = (xj-xk)^2 / (xj+xk+g|xj-xk|+e)  -> grad is not; it needs
#                                                        the 26 shifts explicitly
#
# RDP (Nuyts 2002) penalises differences RELATIVE to the local magnitude, so it
# suppresses spikes and edge ringing without flattening a genuine edge the way
# the quadratic does. `gamma` sets the edge-preservation (0 -> no |d| term,
# large -> stronger preservation); `epsilon` only keeps 0/0 away where two
# neighbouring voxels are both exactly zero.
_NEIGHBOUR_OFFSETS = tuple(
    (a, b, c, 1.0 / ((a * a + b * b + c * c) ** 0.5))
    for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
    if not (a == 0 and b == 0 and c == 0)
)


def _penalty_kind(name) -> str | None:
    """Canonical penalty name, or None if this build does not implement it."""
    if not name:
        return None
    n = str(name).lower()
    if n in ("quadratic", "quad", "fessler"):
        return "quadratic"
    if n in ("rdp", "relative_difference", "nuyts"):
        return "rdp"
    return None


def _shift_zero_padded(x, a: int, b: int, c: int):
    """`x` translated by (a,b,c), vacated positions filled with 0."""
    out = torch.zeros_like(x)
    sx = slice(max(a, 0), x.shape[0] + min(a, 0))
    sy = slice(max(b, 0), x.shape[1] + min(b, 0))
    sz = slice(max(c, 0), x.shape[2] + min(c, 0))
    dx = slice(max(-a, 0), x.shape[0] + min(-a, 0))
    dy = slice(max(-b, 0), x.shape[1] + min(-b, 0))
    dz = slice(max(-c, 0), x.shape[2] + min(-c, 0))
    out[dx, dy, dz] = x[sx, sy, sz]
    return out


def _rdp_grad(x, gamma: float, epsilon: float):
    """dR/dx for R = 1/2 sum_j sum_{k in N_j} w_jk psi(x_j, x_k).

    Closed form, for d = xj - xk and D = xj + xk + gamma*|d| + epsilon:

        dR/dxj = sum_k w_jk * d * (xj + 3*xk + gamma*|d| + 2*epsilon) / D^2

    D is clamped away from zero: where two neighbours are both 0 the numerator
    is 0 as well, so the clamp returns 0 instead of NaN.
    """
    g = torch.zeros_like(x)
    for a, b, c, w in _NEIGHBOUR_OFFSETS:
        xk = _shift_zero_padded(x, a, b, c)
        d = x - xk
        ad = d.abs()
        den = (x + xk + gamma * ad + epsilon).clamp(min=1e-30)
        g = g + w * d * (x + 3.0 * xk + gamma * ad + 2.0 * epsilon) / (den * den)
    return g


class Algorithm(object):
    def __init__(
        self,
        config_algo: dict,
        config_volume: dict,
        cameras: list[Camera],
        data_config: dict,
        E_0: float,
        device: torch.device
    ):
        super(Algorithm, self).__init__()

        self.device = device
        self.config_algo = config_algo
        self.data_config = data_config
        
        self.m_e = torch.tensor(
            511, dtype=torch.float, device=self.device
        )  # electron mass in keV

        self.config_volume = config_volume
        # For the sensitivity provenance and the record of the run.
        self._cameras = cameras
        # lm_algo.sensitivity_file as written, where it names the file without .h5.
        self.sensitivity_name = None
        # Set by init_sensitivity, for the record of the run.
        self._constants = None
        self._sensitivity_sha256 = None

        sm_line_model = SM_Model(self.config_algo,
                                self.config_volume,
                                cameras,
                                E_0,
                                self.device)
        
        self.SM_line = sm_line_model.SM_line
        # For create_save_dir's folder-name tag: config_algo may hold the
        # deprecated 'model' string (optionally with 'use_attenuation', which
        # SM_Model already folded into the resolved triple) or 'forward_model'
        # directly -- either way there's no single raw key to read the actual
        # attenuation state from, so read the resolved values off SM_Model
        # instead of re-deriving them from the raw config dict.
        self._forward_model_tag = sm_line_model.model_tag
        self._first_hit_attenuation = sm_line_model.first_hit_attenuation
        # Kept whole (not just the two fields above) so sensitivity provenance
        # can read cos_power/rho_power/first_hit_attenuation/limit_arm
        # off the SAME instance the reconstruction/crystal_lattice sensitivity
        # actually use -- see sensitivity.py::build_sensitivity_provenance.
        self._sm_model = sm_line_model

    def run_OSEM(
        self,
        events: Events,
    ):
        # `par` builds its cone width from the voxel size and reads only the
        # single-Gaussian Doppler width: with a K-component calibration loaded it
        # would reconstruct with a kernel that was not asked for.
        if self.config_algo["cone_thickness"] == "par":
            _K = int(events.mix_s_sq.shape[1]) if events.mix_s_sq.dim() > 1 else 1
            if _K > 1:
                raise ConfigError(
                    f"cone_thickness: par cannot use the {_K}-component Doppler "
                    "mixture that was loaded — it builds its cone width from the "
                    "voxel size and reads only the single-Gaussian total. Either "
                    "set data.doppler_calib: single_gauss, or use cone_thickness: "
                    "arm, which is what the mixture was calibrated for."
                )
        if self.config_algo.get("sieve_sigma_mm") is not None:
            raise ConfigError(
                "lm_algo.sieve_sigma_mm is not supported: the kernel sieve is not "
                "implemented. Remove the key from the configuration.")

        schedule = self._parse_schedule()
        n_subsets = schedule[0][1]
        logger.info(f"Using events batch size: {self.config_algo['batch_size']} events")
        logger.info(f"OSEM with subset schedule: {schedule}")
        self.create_save_dir()
        logger.info("Starting Reconstruction")

        gamma = self.config_algo.get("gamma", 1.0)
        n_total = events.n_events
        logger.info(f"gamma = {gamma} ({'OSEM-equivalent' if gamma == 1.0 else 'damped'})")

        # Forward/back-projection reduction implementation:
        #   "matmul" (default): matrix-vector reductions, without the boolean-mask
        #              gather (and the GPU sync of its nonzero()) and without the
        #              full-size temporaries.
        #   "eager":   (sm*res).sum and sm[valid]/fp.
        # The two agree within float tolerance.
        proj_impl = self.config_algo.get("proj_impl", "matmul")
        logger.info(f"Projection reduction impl: {proj_impl}")

        # ---- Optional additive background: the randoms analogue of PET ----
        # fp_i = Σ_j a_ij x_j + x_0·a_i0.
        # The sensitivity is NOT touched: r_i only damps the ratio, it does not change
        # Σ_i a_ij, which is the correct semantics for Poisson list-mode ML.
        #
        # Why it attacks the rim: the update becomes x_j ← (x_j/s_j) Σ_i a_ij/(f_i + x_0),
        # identical to the current one with every event down-weighted by (1 − w_i),
        # w_i = x_0/(f_i + x_0). So the background IS a soft cut ranked by the forward
        # projection f_i, and x_0 only picks the operating point. It separates the
        # mis-pointed events best for a compact source, where f_i is about "does the
        # cone pass through the source"; expect less on extended sources.
        bkg_cfg = self.config_algo.get("background") or {}
        bkg_on = bool(bkg_cfg.get("enabled", False))
        if not bkg_on:
            bkg_cfg = {}  # nothing else of a switched-off block is read
        bkg_mode = str(bkg_cfg.get("mode", "fraction"))
        bkg_phi = float(bkg_cfg.get("fraction", 0.05))
        bkg_warmup = int(bkg_cfg.get("warmup_iters", 10))
        bkg_shape = None
        fp_src_buf = None
        x0 = torch.zeros((), device=self.device)
        S0 = torch.zeros((), device=self.device)
        if bkg_on:
            if bkg_mode not in ("fraction", "ml"):
                raise ConfigError(f"background.mode={bkg_mode!r} (fraction | ml)")
            if bkg_mode == "ml" and bkg_cfg.get("S0") is None:
                raise ConfigError(
                    "background.mode=ml needs an explicit S0 (the data-space measure "
                    "V = ∫a_0). It cannot be inferred from the renormalised sensitivity "
                    "— see _solve_background_fraction. Use mode=fraction, or compute V "
                    "from the crystal_lattice quadrature and pass it here.")
            fp_src_buf = torch.zeros(n_total, device=self.device)
            bkg_shape = _background_shape(events, str(bkg_cfg.get("shape", "const")),
                                          self.device)
            if bkg_mode == "ml":
                S0 = torch.tensor(float(bkg_cfg["S0"]), device=self.device)
            logger.info(
                f"Additive background ON: mode={bkg_mode}, "
                f"shape={bkg_cfg.get('shape', 'const')}, "
                f"{'fraction=' + str(bkg_phi) if bkg_mode == 'fraction' else 'S0=' + str(S0.item())}, "
                f"warmup={bkg_warmup} iters")
            logger.info("Background ON: the log-likelihood is NOT comparable with a run "
                        "without it (different model), nor across values of `fraction`.")

        tv_enabled = bool(self.config_algo.get("tv", False))
        alpha_tv = float(self.config_algo.get("alpha_tv", 0.0))
        n_tv_iter = int(self.config_algo.get("n_tv_iter", 50))
        sens_for_tv = None
        if tv_enabled:
            # The CORESI sensitivity sets outside-FOV voxels to 1.0 as a placeholder
            # to avoid div/0 in OSEM. That placeholder poisons Maxim's bound α<s_min/6.
            # Build a copy with outside-FOV values replaced by the in-FOV maximum so
            # the bound is governed by the genuine in-FOV minimum. Outside-FOV voxels
            # have f=0 so the prox returns 0 regardless of the placeholder value.
            init_mask = Image(self.config_volume, self.device, init="zeros").mask
            s_in = self.sensitivity_raw[init_mask]
            s_min_fov = float(s_in.min().item())
            s_max_fov = float(s_in.max().item())
            sens_for_tv = self.sensitivity_raw.clone()
            sens_for_tv[~init_mask] = s_max_fov
            logger.info(f"TV-MAP-EM (Maxim 2018): alpha={alpha_tv:.2e}, NTViter={n_tv_iter}, "
                        f"in-FOV s_min={s_min_fov:.2e}, alpha-bound={s_min_fov/6:.2e}")
            if alpha_tv >= s_min_fov / 6.0:
                logger.warning(f"alpha_tv={alpha_tv:.2e} >= s_min/6={s_min_fov/6:.2e} — "
                               f"convergence guarantee violated (Feng eq. 14). Reduce alpha_tv.")

        result = Image(self.config_volume, self.device, init="ones")
        next_result = Image(self.config_volume, self.device, init="zeros")

        # ---- Optional quadratic (Fessler) penalty -> penalized-likelihood BSREM ----
        # R(x) = 1/2 Σ_j Σ_{k∈N_j} w_jk (x_j − x_k)^2 ,  ∇R_j = Σ_k w_jk (x_j − x_k).
        # ∇R is a 3D convolution with the weighted-graph-Laplacian kernel L:
        #   L[centre] = Σ_k w_k ,  L[neighbour k] = −w_k .
        # 26-neighbourhood, isotropic distance weights (face 1, edge 1/√2, corner 1/√3).
        # BSREM update (per subset, M = n_subsets, Ahn-Fessler 2003):
        #   g_hat = (n_tot/n_s)·backproj − sens − (β/M)·∇R(x)
        #   x <- [ x + γ_n·(x/sens)·g_hat ]_+ ,   γ_n = γ/(1+relax·iter)
        # beta == 0 (default): pure OSEM.
        penalty_type = self.config_algo.get("penalty", None)
        beta = float(self.config_algo.get("beta", 0.0))
        penalty_on = bool(penalty_type) and beta > 0.0
        pen_gamma = float(self.config_algo.get("penalty_gamma", 2.0))
        pen_epsilon = float(self.config_algo.get("penalty_epsilon", 0.0))
        penalty_relax = float(self.config_algo.get("penalty_relax", 0.0))
        # penalty_precond: True (default) -> penalty step carries the EM preconditioner
        # x/sens (like the LL term). False -> penalty applied as a plain (non-preconditioned)
        # step, so DIM voxels (e.g. the boundary rim) are NOT shielded by x/sens.
        penalty_precond = bool(self.config_algo.get("penalty_precond", True))
        _pen_L = None
        _pen_kind = None
        if penalty_on:
            _pen_kind = _penalty_kind(penalty_type)
            if _pen_kind == "rdp":
                logger.info(f"Relative Difference Prior (Nuyts) ON: beta={beta:.3e}, "
                            f"gamma={pen_gamma:g}, epsilon={pen_epsilon:g}, "
                            f"26-neighbour, precond={penalty_precond}, relax={penalty_relax}")
            elif _pen_kind == "quadratic":
                # Fessler quadratic roughness: ∇R = conv3d(x, weighted-Laplacian)
                L = torch.zeros(3, 3, 3, device=self.device)
                wsum = 0.0
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        for c in (-1, 0, 1):
                            if a == 0 and b == 0 and c == 0:
                                continue
                            w = 1.0 / ((a * a + b * b + c * c) ** 0.5)
                            L[a + 1, b + 1, c + 1] = -w
                            wsum += w
                L[1, 1, 1] = wsum
                _pen_L = L.view(1, 1, 3, 3, 3)
                logger.info(f"Quadratic Fessler (roughness) penalty ON: beta={beta:.3e}, "
                            f"26-neighbour Σw={wsum:.4f}, precond={penalty_precond}, relax={penalty_relax}")
            else:
                logger.warning(f"penalty='{penalty_type}' unknown; disabling.")
                penalty_on = False

        def _grad_penalty(x):
            # `padding=1` is ZERO padding, deliberately.
            #
            # On a perfectly uniform image the interior gradient is 0 (Sigma w * x
            # minus Sigma w * x), but at a boundary the nine missing neighbours
            # contribute 0 instead of x, so grad R is +6.14 on a face and +13.4 at a
            # corner against Sigma w = 19.10 — i.e. 32 % and 70 %. Since
            # `g_hat -= (beta/M) * grad R`, that pushes boundary voxels DOWN even
            # when the image is flat. The FOV mask is cylindrical in x-y only, so the
            # axial end slices are inside it, and the effect reaches every voxel
            # adjacent to a masked-out one, not just the array edge.
            #
            # Outside the support there is no activity, so zero is the true
            # neighbour value and the prior smooths the object towards it.
            # Replicate padding would assert that the object continues beyond
            # its support.
            if _pen_kind == "rdp":
                return _rdp_grad(x, pen_gamma, pen_epsilon)
            return F.conv3d(x.view(1, 1, *x.shape), _pen_L, padding=1).view_as(x)  # roughness

        # Resume mode: if first_iter > 0, load iter.{first_iter-1}.h5 as initial image
        # instead of starting from ones. Triggered automatically by first_iter > 0.
        first_iter_cfg = self.config_algo["first_iter"]
        if first_iter_cfg > 0:
            prev_iter = first_iter_cfg - 1
            prev_file = self.save_reco_dir / f"iter.{prev_iter}.h5"
            if not prev_file.exists():
                raise FileNotFoundError(
                    f"Resume requested (first_iter={first_iter_cfg}) but "
                    f"{prev_file} not found. Set first_iter=0 to start fresh."
                )
            arr = load_volume(str(prev_file))
            if tuple(arr.shape) != tuple(result.values.shape):
                raise ConfigError(
                    f"Resume image shape {arr.shape} does not match volume {tuple(result.values.shape)}"
                )
            result.values = torch.from_numpy(arr).to(self.device)
            logger.info(f"Resuming from iteration {prev_iter} (loaded {prev_file})")

            # Restore the background amplitude too: without it a resumed run would
            # start x_0 from zero and repeat the warmup against a converged image,
            # with no background in those iterations.
            if bkg_on:
                with h5py.File(prev_file, "r") as _f:
                    # save_volume puts attrs on the DATASET, not the root group.
                    _dset = _f["volume"] if "volume" in _f else _f.get("image")
                    _a = dict(_dset.attrs) if _dset is not None else {}
                    _x0 = _a.get("background_x0")
                    _S0 = _a.get("background_S0")
                if _x0 is None:
                    logger.warning(
                        f"{prev_file} does not record the background state, so x_0 "
                        f"cannot be restored: the warmup will run again from zero and the "
                        f"first {bkg_warmup} iterations of this resume have no "
                        f"background. Re-run from first_iter=0 for a clean result."
                    )
                elif float(_x0) > 0.0:
                    x0 = torch.tensor(float(_x0), device=self.device)
                    S0 = torch.tensor(float(_S0 or 0.0), device=self.device)
                    bkg_warmup = 0  # the image is already formed; do not re-warm
                    logger.info(
                        f"Background state restored from {prev_file.name}: "
                        f"x_0={float(x0):.6e}, S_0={float(S0):.6e}; warmup skipped."
                    )

        all_indices = torch.arange(n_total, device=events.device)

        # Resume mode: load existing likelihood history so new entries are appended.
        ll_history_file = self.save_reco_dir / "osem_likelihood.npy"
        if first_iter_cfg > 0 and ll_history_file.exists():
            ll_history = list(np.load(ll_history_file))
            # Truncate to the iterations that are kept, so that the array index
            # stays the iteration index.
            if len(ll_history) > first_iter_cfg:
                logger.info(
                    f"Dropping {len(ll_history) - first_iter_cfg} likelihood "
                    f"entries at/after iteration {first_iter_cfg}: this resume "
                    "recomputes them."
                )
                ll_history = ll_history[:first_iter_cfg]
            logger.info(f"Loaded {len(ll_history)} prior likelihood entries from {ll_history_file}")
        else:
            ll_history = []
        start = time.time()

        for iter in range(self.config_algo["first_iter"], self.config_algo["last_iter"] + 1):
            iter_start = time.time()
            ll_sum = 0.0
            # GPU-side LL accumulator for the matmul path: avoids a CPU<->GPU sync
            # (.item() + boolean-gather nonzero) every batch, so the host can queue
            # batches ahead of the device. LL is a diagnostic only — the image is
            # unaffected; its value differs from the eager sum at ~float tolerance.
            ll_gpu = torch.zeros((), device=self.device)

            # x_0 is applied from the end of the warmup on. During the warmup the image
            # is still forming and the forward projection of the near-uniform initial
            # image is the closest thing in the model's range to "this event carries no
            # directional information" — exactly the hypothesis a_i0 encodes. The two
            # components are then maximally collinear, and whatever x_0 grabs early
            # persists through the feedback loop x_0↑ → image↓ → f_i↓ → x_0↑.
            bkg_active = bkg_on and iter >= self.config_algo["first_iter"] + bkg_warmup

            new_n_subsets = next(ns for (it, ns) in reversed(schedule) if iter >= it)
            if new_n_subsets != n_subsets:
                n_subsets = new_n_subsets
                logger.info(f"Iter {iter}: n_subsets → {n_subsets}")

            for subset_id in range(n_subsets):
                subset_indices = all_indices[subset_id::n_subsets]
                n_s = len(subset_indices)

                x_img = result.values

                for batch_start in range(0, n_s, self.config_algo["batch_size"]):
                    batch_end = min(batch_start + self.config_algo["batch_size"], n_s)
                    batch_indices = subset_indices[batch_start:batch_end]

                    batch_lines_tensor = self.SM_line(events, batch_indices)

                    if proj_impl == "matmul":
                        # GEMV reductions. sm2d is a view (no copy). Forward and
                        # backward each read the system matrix once; no boolean
                        # gather, no nonzero() sync, no full-size temporaries.
                        sm2d = batch_lines_tensor.reshape(batch_lines_tensor.shape[0], -1)
                        forward_proj = sm2d @ x_img.reshape(-1)

                        # Threshold at 1e-30 (not 0): a denormal fp (~1e-43, cone
                        # barely grazing the FOV) makes reciprocal() overflow to inf
                        # and 0*inf = NaN in the GEMV backprojection, poisoning the
                        # whole volume. Such events carry no usable weight — skip.
                        valid_mask = forward_proj > 1e-30
                        # `and` (not `&`): short-circuits so valid_mask.all() — which
                        # syncs — is only evaluated at iter 0, not every iteration.
                        if iter == 0 and not valid_mask.all():
                            n_invalid = (~valid_mask).sum().item()
                            logger.warning(f"Found {n_invalid} events with zero forward projection in batch, skipping them")

                        # inv_fp = 1/fp for valid events, 0 for invalid (so they
                        # contribute nothing to the backprojection, like [valid]).
                        # Additive background. NOTE the mask above is deliberately
                        # computed on the SOURCE projection: with x_0 > 0 every event
                        # would pass `> 1e-30` and the degenerate cones would silently
                        # start contributing log(x_0). (With x_0 > 0 nothing can
                        # overflow, so the mask is then about semantics, not
                        # safety.) When off, fp_tot ALIASES forward_proj — same ops on
                        # the same tensor, hence bit-identical.
                        if bkg_on:
                            fp_src_buf[batch_indices] = forward_proj
                        if bkg_active:
                            a0 = 1.0 if bkg_shape is None else bkg_shape[batch_indices]
                            fp_tot = forward_proj + x0 * a0
                        else:
                            fp_tot = forward_proj

                        inv_fp = torch.where(valid_mask, fp_tot.reciprocal(),
                                             torch.zeros_like(fp_tot))
                        next_result.values += (inv_fp @ sm2d).view_as(result.values)
                        # LL accumulated on-GPU (no .item(), no boolean gather) so the
                        # batch loop never blocks on the device. Masked sum over valid
                        # events; invalid (fp<=0) -> log(clamp) is selected out by where.
                        ll_gpu += torch.where(
                            valid_mask,
                            torch.log(fp_tot.clamp(min=1e-30)),
                            torch.zeros_like(fp_tot),
                        ).sum()
                    else:
                        forward_proj = (batch_lines_tensor * x_img).sum(dim=(1, 2, 3))

                        # Same denormal-fp guard as the matmul path (division by a
                        # denormal overflows to inf and poisons the accumulation).
                        valid_mask = forward_proj > 1e-30
                        if (iter == 0) & (not valid_mask.all()):
                            n_invalid = (~valid_mask).sum().item()
                            logger.warning(f"Found {n_invalid} events with zero forward projection in batch, skipping them")

                        # Additive background, same construction as the matmul path.
                        if bkg_on:
                            fp_src_buf[batch_indices] = forward_proj
                        if bkg_active:
                            a0 = 1.0 if bkg_shape is None else bkg_shape[batch_indices]
                            fp_tot = forward_proj + x0 * a0
                        else:
                            fp_tot = forward_proj

                        backprojection = (batch_lines_tensor[valid_mask] / fp_tot[valid_mask].view(-1, 1, 1, 1)).sum(dim=0)
                        next_result.values += backprojection
                        ll_sum += torch.log(fp_tot[valid_mask]).sum().item()

                g_hat = (n_total / n_s) * next_result.values - self.sensitivity_raw
                sens_step = self.sensitivity_raw
                if penalty_on and penalty_precond:
                    # penalty carries the EM preconditioner (standard BSREM); β/M so that
                    # over the M subsets of one iteration the full β·∇R is applied once.
                    g_hat = g_hat - (beta / n_subsets) * _grad_penalty(result.values)
                g_hat.masked_fill_(~result.mask, 0.0)
                gamma_eff = gamma / (1.0 + penalty_relax * iter) if penalty_relax > 0 else gamma
                # Positivity guard on the divisor. sens_step comes from a file and
                # can hold exact zeros (a voxel no synthetic pair ever reached); one
                # of them turns x/0 * 0 into NaN and the next iteration spreads it
                # over the whole volume through the projector. The adjacent
                # use_sensitivity=false branch exists only to avoid this division,
                # which is what made the hazard easy to miss.
                step = gamma_eff * (result.values / sens_step.clamp(min=1e-30)) * g_hat
                if penalty_on and not penalty_precond:
                    # non-preconditioned penalty term: a PLAIN step, so dim voxels (rim)
                    # are not shielded by x/sens. Masked to the FOV.
                    pen = (gamma_eff * beta / n_subsets) * _grad_penalty(result.values)
                    pen.masked_fill_(~result.mask, 0.0)
                    step = step - pen
                # Floor INSIDE the mask only: voxels outside the cylinder, whose step
                # is zeroed just above, stay exactly zero. A floor there would count
                # as charge outside the FOV for any metric that tests `> 0`.
                result.values = torch.where(
                    result.mask,
                    torch.clamp(result.values + step, min=1e-10),
                    result.values + step,
                )

                next_result.values.zero_()

            # ---- background amplitude, ONCE per iteration over all events ----
            # Not per subset: x_0 is a single scalar informed by every event, there is no
            # saving in updating it 40 times, and Σ 1/fp is heavy-tailed — dominated by
            # the smallest f_i, i.e. exactly the rare events this term exists for — which
            # a 40-way split scatters. Accumulating over all events also removes the
            # n_total/n_s rescaling entirely and makes x_0 independent of the subset
            # schedule.
            if bkg_on and iter >= self.config_algo["first_iter"] + bkg_warmup - 1:
                valid_bkg = fp_src_buf > 1e-30
                if bkg_mode == "fraction":
                    x0 = _solve_background_fraction(fp_src_buf, valid_bkg, bkg_shape, bkg_phi)
                    S0 = bkg_phi * valid_bkg.sum() / x0.clamp(min=1e-30)
                else:
                    a0v = 1.0 if bkg_shape is None else bkg_shape
                    fp_tot_all = fp_src_buf + x0 * a0v
                    num = torch.where(valid_bkg,
                                      (a0v if bkg_shape is not None else torch.ones_like(fp_src_buf))
                                      / fp_tot_all.clamp(min=1e-30),
                                      torch.zeros_like(fp_src_buf)).sum()
                    # recomputed, not inherited from the subset loop: BSREM wants ONE
                    # relaxation sequence across all coordinates, and x_0 — a scalar
                    # coupled to the whole volume — deserves at least as much damping.
                    g_it = gamma / (1.0 + penalty_relax * iter) if penalty_relax > 0 else gamma
                    gamma_bkg = g_it * float(bkg_cfg.get("gamma_scale", 1.0))
                    x0_new = x0 + gamma_bkg * (x0 / S0) * (num - S0)
                    # the multiplicative form has no bound on the step: right after the
                    # warmup it can move x_0 by orders of magnitude in one go.
                    r = float(bkg_cfg.get("max_ratio", 2.0))
                    x0_new = x0_new.clamp(min=x0 / r, max=x0 * r) if float(x0) > 0 else x0_new
                    # relative floor: with multiplicative dynamics an absolute floor is a
                    # trap — once x_0 reaches it, it can never climb back.
                    x0 = x0_new.clamp(min=1e-8 * fp_src_buf[valid_bkg].median())
                logger.info(f"  background: x_0 = {x0.item():.4e}, S_0 = {S0.item():.4e}, "
                            f"counts = {(S0 * x0).item():,.0f} "
                            f"({100 * (S0 * x0).item() / max(int(valid_bkg.sum()), 1):.2f} % of events)")

            # TV-Poisson dual denoising as proximal step (Maxim 2018, Feng 2021 eq. 11-13).
            # Applied once per OSEM iteration; together with the MLEM step above it
            # implements the globally-convergent EM-TV alternation.
            if tv_enabled:
                result.values = TV_dual_denoising(
                    result.values, sens_for_tv,
                    alpha=alpha_tv, NTViter=n_tv_iter,
                )
                result.values.masked_fill_(~result.mask, 0.0)

            x_est = result.values
            ll_lin = (self.sensitivity_raw * result.values).sum().item()
            ll = ll_sum + ll_gpu.item() - ll_lin
            if bkg_on:
                # the background contributes S_0·x_0 to the expected counts
                ll -= (S0 * x0).item()
            ll_history.append(ll)

            iter_elapsed = time.time() - iter_start
            logger.info(f"Iteration {iter} done in {iter_elapsed:.2f}s  LL={ll:.6e}")

            if not torch.isfinite(result.values).all():
                raise MetrecoError(
                    f"The image of iteration {iter} is not finite; it is not written. "
                    "Check the sensitivity file and the list mode.")

            if iter > self.config_algo["first_iter"]:
                self._start_writing()
                np.save(self.save_reco_dir / "osem_likelihood.npy", np.array(ll_history))

            if iter % self.config_algo["save_every"] == 0 or iter == self.config_algo["last_iter"]:
                vd = self.config_volume["volume_dimensions"]
                nv = self.config_volume["n_voxels"]
                voxel_size_mm = [vd[i] / nv[i] for i in range(3)]
                self._start_writing()
                save_volume(
                    str(self.save_reco_dir / f"iter.{iter}.h5"),
                    x_est.cpu().numpy(),
                    attrs={
                        "iteration": int(iter),
                        "algorithm": str(self.config_algo.get("algorithm", "osem")),
                        "voxel_size_mm": voxel_size_mm,
                        "volume_dimensions_mm": list(vd),
                        "volume_centre_mm": list(self.config_volume.get("volume_centre", [0, 0, 0])),
                        # Background state, so a resume can pick it up instead of
                        # restarting the warmup and re-deriving x_0 against an image
                        # that is already formed. Written also when the background
                        # is off (0.0).
                        "background_x0": float(x0),
                        "background_S0": float(S0) if bkg_on else 0.0,
                    },
                )

        elapsed = time.time() - start
        n_iterations = self.config_algo["last_iter"] - self.config_algo["first_iter"] + 1
        time_per_iter = elapsed / n_iterations if n_iterations > 0 else 0
        logger.info(f"Took {elapsed:.2f} seconds for the reconstruction ({n_iterations} iterations, {time_per_iter:.2f} s/iter)")

        ll_arr = np.array(ll_history)
        np.save(self.save_reco_dir / "osem_likelihood.npy", ll_arr)
        logger.info(f"Log-likelihood saved → osem_likelihood.npy  "
                    f"(first={ll_arr[0]:.4e}  last={ll_arr[-1]:.4e}  delta={ll_arr[-1]-ll_arr[0]:.4e})")
        logger.info(f"Reconstruction saved in {self.save_reco_dir}")

        return result


    def init_sensitivity(
        self,
        config_sens: dict | None = None,
        constants: dict | None = None,
        allow_mismatch: bool = False,
    ) -> None:
        """Load the sensitivity file named in ``lm_algo.sensitivity_file``.

        ``config_sens``/``constants`` (the ``sensitivity`` config block and
        are optional, but are needed for the provenance startup check: without
        them there is nothing to build an "expected" provenance from, so the
        check is skipped with a warning rather than silently assumed to pass.
        """
        self._constants = constants
        self._sensitivity_sha256 = None
        self.sensitivity = Image(self.config_volume, init="ones", device=self.device)
        if (self.config_algo["use_sensitivity"]):
            logger.info(f"Taking sensitivity from file {self.config_algo['sensitivity_file']}" )
            # If the file is CORESI-in-C++ raw binary (no shape header)
            sens_path = self.config_algo["sensitivity_file"]
            if sens_path.endswith((".raw", ".pt", ".pth", ".npy")):
                logger.warning(
                    f"Sensitivity file {sens_path} holds no provenance record: whether "
                    "it matches this reconstruction cannot be checked.")
            if sens_path.split(".")[-1] == "raw":
                self.sensitivity.values = torch.from_numpy(
                    np.fromfile(sens_path)
                ).reshape(self.sensitivity.values.shape).to(self.device)
            elif sens_path.endswith(".pth") or sens_path.endswith(".pt"):
                # torch-saved tensor
                self.sensitivity.values = torch.load(
                    sens_path, map_location=self.device, weights_only=True
                )
            else:
                # .h5 or .npy, read by metreco volume_io
                arr = load_volume(sens_path)
                self.sensitivity.values = torch.from_numpy(arr).to(self.device)
                self._check_sensitivity_provenance(
                    sens_path, config_sens, constants, allow_mismatch,
                )


        else:
            # No sensitivity model: use a UNIFORM sensitivity of 1 everywhere,
            # INCLUDING voxels outside the cylindrical mask. Image(init="ones")
            # zeros the out-of-mask voxels (image.py), which would make the OSEM
            # update divide by zero (result.values / sensitivity_raw) and spread
            # NaN/inf into the forward projection -> reconstruction collapses.
            # Filling ones everywhere mirrors the standard-sensitivity pipeline,
            # whose out-of-FOV placeholder is also 1.0 (see run_OSEM comment), so
            # "no sensitivity" means no spatial weighting, not div/0.
            logger.info("Sensitivity is disabled, setting it to ones everywhere "
                        "(incl. outside the cylindrical mask) to avoid div/0 in OSEM")
            self.sensitivity.values = torch.ones_like(self.sensitivity.values)

        self.sensitivity_raw = self.sensitivity.values.clone()
        if self.config_algo["use_sensitivity"]:
            self._sensitivity_sha256 = hashlib.sha256(
                self.sensitivity_raw.cpu().numpy().tobytes()).hexdigest()

    def _check_sensitivity_provenance(
        self,
        sens_path: str,
        config_sens: dict | None,
        constants: dict | None,
        allow_mismatch: bool,
    ) -> None:
        """Startup provenance gate: refuse to reconstruct with a
        sensitivity built for different physics/geometry than this run is
        about to use, unless ``allow_mismatch`` (``--allow-sens-mismatch``).

        Three cases cannot be checked, and each gives a warning: a file that is
        not HDF5 (warned by the caller), a missing ``config_sens`` or
        ``constants``, and a file without a ``provenance/`` group.
        """
        if sens_path.endswith((".raw", ".pt", ".pth", ".npy")):
            return
        if config_sens is None or constants is None:
            what = "'sensitivity' block" if config_sens is None else "constants"
            logger.warning(
                f"The configuration has no {what}, so the sensitivity file {sens_path} "
                "cannot be checked. Give the 'sensitivity' block it was computed with.")
            return
        loaded = sensitivity_models.read_sensitivity_provenance(sens_path)
        if loaded is None:
            logger.warning(
                f"Sensitivity file {sens_path} has no provenance record (built "
                "before this check existed, or by an external tool): whether it "
                "matches this reconstruction's physics/geometry CANNOT be "
                "verified. Proceeding without a check."
            )
            return
        expected = sensitivity_models.build_sensitivity_provenance(
            config_sens, self.data_config, self.config_volume, constants,
            self.data_config["E0"], sm_model=self._sm_model, cameras=self._cameras,
            algo_config=self.config_algo,
        )
        sensitivity_models.compare_sensitivity_provenance(
            expected, loaded, allow_mismatch=allow_mismatch,
        )

    def _parse_schedule(self):
        sched = self.config_algo.get("OSEM_subset_schedule", None)
        if sched is None:
            # Cover iter=0 as well so first_iter=0 (fresh start) doesn't trip
            # the `next(ns for (it,ns) ...)` lookup below.
            return [(0, self.config_algo["OSEM_n_subsets"])]
        return sorted([(e[0], e[1]) for e in sched], key=lambda x: x[0])

    def _sensitivity_path(self, sensitivity_model, volume_config, cameras, config_sens) -> Path:
        """The file ``compute_sensitivity`` writes: ``sensitivity.file_name``, or a
        name made from the settings, in ``sensitivity.save_dir``."""
        is_crystal_lattice = sensitivity_model == "crystal_lattice"
        shape_tag = "_".join(str(n) for n in volume_config["n_voxels"])
        if config_sens.get("file_name") is not None:
            sens_filename = Path(config_sens["file_name"])
        else:
            sh = config_sens.get("second_hit") or {}
            sh_tag = (
                f"_SH_{int(bool(sh.get('enabled', True)))}"
                if sh and sensitivity_model != "solid_angle_maxim" else ""
            )
            if is_crystal_lattice:
                # A tag is left out only when its setting cannot change the
                # result (no E1_max or calibration, d_min of 0).
                lattice_cfg = config_sens.get("lattice") or {}
                cuts = sensitivity_models.resolve_crystal_lattice_cuts(
                    config_sens, self.data_config
                )
                sub_E_tag = f"_subE{config_sens['sub_E']:g}"
                d_min_tag = f"_dmin{cuts['d_min']:g}" if cuts["d_min"] else ""
                e1_max_tag = f"_e1max{cuts['E1_max']:g}" if cuts["E1_max"] is not None else ""
                e1_min_tag = f"_e1min{cuts['lm_min_e1_keV']:g}" if cuts["lm_min_e1_keV"] > 0 else ""
                ring_min_tag = f"_ringmin{cuts['ring_min']}" if cuts["ring_min"] else ""
                doppler_calib = config_sens.get(
                    "doppler_calib", self.data_config.get("doppler_calib")
                )
                doppler_tag = f"_dop{Path(str(doppler_calib)).stem}" if doppler_calib else ""
                # A single-submodule detector is a different geometry; ring names unchanged.
                layout_tag = "_1sub" if cameras[0].n_submodules_per_side == 1 else ""
                sens_filename = Path(
                    "sens_crystal"
                    + layout_tag
                    + "_d" + str(lattice_cfg.get("n_depth", 10))
                    + "_s" + str(lattice_cfg.get("cry_stride", 1))
                    + sub_E_tag
                    + d_min_tag
                    + e1_max_tag
                    + e1_min_tag
                    + ring_min_tag
                    + doppler_tag
                    + "_shape_" + shape_tag
                    + sh_tag
                    + ".h5"
                )
            else:
                sens_filename = Path(
                    "sens_"
                    + str(sensitivity_model)
                    + "_shape_" + shape_tag
                    + "_subN_" + str(config_sens["sub_N"][0])+"_"+str(config_sens["sub_N"][1])+"_"+str(config_sens["sub_N"][2])
                + "_Attn_" + str(config_sens["include_attenuation"])
                + sh_tag
                + ".h5"
            )
        path = Path(config_sens["save_dir"]) / sens_filename
        return path if path.suffix == ".h5" else path.with_suffix(".h5")

    @staticmethod
    def _refuse_overwrite(path: Path, provenance: dict) -> None:
        """An existing sensitivity file is replaced only by one made in the same way."""
        if not path.exists():
            return
        try:
            loaded = sensitivity_models.read_sensitivity_provenance(path)
        except OSError:
            loaded, reason = None, "it cannot be read as HDF5"
        else:
            reason = "it holds no provenance record"
        if loaded is not None:
            differences = sensitivity_models.provenance_differences(provenance, loaded)
            if not differences:
                return
            reason = sensitivity_models.describe_difference(
                *differences[0], "the file", "this run", " has")
        raise ConfigError(
            f"Not overwriting the sensitivity file {path}: {reason}. Choose another "
            "name with sensitivity.file_name, or remove the file.")

    def compute_sensitivity(self,
        constants: dict,
        E_0: float,
        volume_config: dict,
        cameras: list[Camera],
        config_sens: dict,
        torch_device: torch.device,
    ) -> torch.Tensor:
        """Compute the sensitivity of ``config_sens``, write it with its provenance
        and return it."""
        sensitivity = Image(volume_config,torch_device, init="ones")
        x, y, z = SM_Model.create_mesh_axes(
            [
                sensitivity.corner.x + (sensitivity.voxel_size.x / 2),
                sensitivity.corner.x
                + sensitivity.dim_mm.x
                - (sensitivity.voxel_size.x / 2),
            ],
            sensitivity.dim_in_voxels.x,
            [
                sensitivity.corner.y + (sensitivity.voxel_size.y / 2),
                sensitivity.corner.y
                + sensitivity.dim_mm.y
                - (sensitivity.voxel_size.y / 2),
            ],
            sensitivity.dim_in_voxels.y,
            [
                sensitivity.corner.z + (sensitivity.voxel_size.z / 2),
                sensitivity.corner.z
                + sensitivity.dim_mm.z
                - (sensitivity.voxel_size.z / 2),
            ],
            sensitivity.dim_in_voxels.z,
        )

        # The model is `crystal_lattice` when the key is absent. Resolved through
        # the helper that `build_sensitivity_provenance` uses, so that the two
        # cannot differ.
        sensitivity_model = sensitivity_models.resolve_sensitivity_model(config_sens)

        if sensitivity_model not in ("crystal_lattice", "solid_angle", "solid_angle_maxim"):
            raise ConfigError(
                f"Sensitivity model {sensitivity_model} not recognized: use "
                "crystal_lattice, solid_angle or solid_angle_maxim")
        save_path = self._sensitivity_path(
            sensitivity_model, volume_config, cameras, config_sens)
        provenance = sensitivity_models.build_sensitivity_provenance(
            config_sens, self.data_config, volume_config, constants, E_0,
            sm_model=self._sm_model, cameras=cameras, algo_config=self.config_algo,
        )
        self._refuse_overwrite(save_path, provenance)

        if sensitivity_model == "solid_angle":
            second_hit_cfg = config_sens.get("second_hit")
            logger.info(
                f"Computing sensitivity with model: solid_angle | "
                f"attenuation={config_sens['include_attenuation']} | "
                f"klein_nishina=always | second_hit={second_hit_cfg}"
            )
            sensitivity.values = sensitivity_models.solid_angle(
                cameras,
                volume_config,
                E_0,
                torch_device,
                config_sens["sub_N"],
                config_sens["include_attenuation"],
                x, y, z,
                chunk_size=int(config_sens.get("chunk_size", 100_000)),
                second_hit_cfg=second_hit_cfg,
            )


        elif sensitivity_model == "solid_angle_maxim":
            # Maxim et al. 2016 eq. (17), as upstream CORESI: purely geometric,
            # no Klein-Nishina, no second hit. Kept as the reference the
            # crystal-lattice model is compared against.
            logger.info(
                f"Computing sensitivity with model: solid_angle_maxim | "
                f"attenuation={config_sens['include_attenuation']} | "
                f"cos_power={int(config_sens.get('cos_power', 1))}"
            )
            sensitivity.values = sensitivity_models.solid_angle(
                cameras,
                volume_config,
                E_0,
                torch_device,
                config_sens["sub_N"],
                config_sens["include_attenuation"],
                x, y, z,
                chunk_size=int(config_sens.get("chunk_size", 100_000)),
                klein_nishina_second_hit=False,
                cos_power=int(config_sens.get("cos_power", 1)),
            )

        elif sensitivity_model == "crystal_lattice":
            # The exact sum over pairs of crystal centres, not a quadrature over
            # a continuous detector. See sensitivity.py::crystal_lattice.
            second_hit_cfg = config_sens.get("second_hit")
            lattice_cfg = config_sens.get("lattice") or {}
            logger.info(
                f"Computing sensitivity with model: crystal_lattice | "
                f"n_depth={lattice_cfg.get('n_depth', 10)} | "
                f"cry_stride={lattice_cfg.get('cry_stride', 1)} | "
                f"klein_nishina=in-SM_line (not applied here) | "
                f"second_hit={second_hit_cfg}"
            )
            sensitivity.values = sensitivity_models.crystal_lattice(
                cameras,
                constants,
                E_0,
                torch_device,
                volume_config,
                self.SM_line,
                int(self.config_algo["batch_size"]),
                config_sens,
                self.data_config,
                second_hit_cfg=second_hit_cfg,
            )

        if not torch.isfinite(sensitivity.values).all():
            raise MetrecoError(
                f"The sensitivity is not finite; {save_path} is not written.")

        is_crystal_lattice = sensitivity_model == "crystal_lattice"
        logger.info(f"Sensitivity done, saving to {str(save_path)}")
        vd = volume_config["volume_dimensions"]
        nv = volume_config["n_voxels"]
        voxel_size_mm = [vd[i] / nv[i] for i in range(3)]
        attrs = {
            "source": "coresi",
            "sensitivity_model": sensitivity_model,
            "voxel_size_mm": voxel_size_mm,
            "volume_dimensions_mm": list(vd),
            "volume_centre_mm": list(volume_config.get("volume_centre", [0, 0, 0])),
        }
        if is_crystal_lattice:
            lattice_cfg = config_sens.get("lattice") or {}
            attrs["n_depth"] = int(lattice_cfg.get("n_depth", 10))
            attrs["cry_stride"] = int(lattice_cfg.get("cry_stride", 1))
        else:
            attrs["include_attenuation"] = int(config_sens["include_attenuation"])
            attrs["sub_N"] = list(config_sens["sub_N"])
        written_path = save_volume(str(save_path), sensitivity.values.cpu().numpy(), attrs=attrs)

        sensitivity_models.write_sensitivity_provenance(str(written_path), provenance)

        return sensitivity.values

    def _run_tag(self) -> str:
        """Directory name for this run.

        Every field but E1_min and ring_min is present at a fixed position with
        its resolved value, also when it equals a default, so that runs with
        different settings do not share a name. The name is a label, not the
        record: `run_config.yaml` inside the directory holds the full resolved
        config, and `create_save_dir` refuses to write into a directory whose
        recorded config differs from this run's.
        """
        v = self.config_volume
        a = self.config_algo
        d = self.data_config
        m = self._sm_model
        shape = "x".join(str(n) for n in v["n_voxels"])
        sched = "_".join(str(ns) for _, ns in self._parse_schedule())
        sens = self.sensitivity_name or a.get("sensitivity_file")
        sens_tag = Path(sens).stem if sens else ("sens" + str(int(a.get("use_sensitivity", 1) or 0)))
        pen = a.get("penalty") or "none"
        beta = float(a.get("beta", 0.0))
        pen_tag = f"{pen}{beta:g}" if beta > 0 else "nopen"
        if beta > 0 and _penalty_kind(pen) == "rdp":
            # gamma changes the prior, not just its strength: without it two runs
            # that differ only in edge preservation would share one directory.
            pen_tag += f"-g{float(a.get('penalty_gamma', 2.0)):g}"
        trunc = float(a.get("maximum_cone_thickness", 3.141592653589793))
        dop = a.get("doppler_calib") or d.get("doppler_calib") or "default"
        dop_tag = Path(str(dop)).stem
        bkg = a.get("background") or {}
        if bkg.get("enabled", False):
            mode = str(bkg.get("mode", "fraction"))
            amt = (f"{float(bkg.get('fraction', 0.05)):.3f}" if mode == "fraction"
                   else f"S0{float(bkg.get('S0', 0.0)):.2e}")
            bkg_tag = f"bkg-{mode}{amt}-{bkg.get('shape', 'const')}"
        else:
            bkg_tag = "nobkg"
        tv_tag = (f"tv{float(a.get('alpha_tv', 0.0)):.0e}" if a.get("tv", False) else "notv")
        return _cap_component("__".join((
            f"{shape}",
            # NOT last_iter: a resume extends it by construction, so putting it in
            # the name sends the resume looking in a directory that does not exist.
            # It changes nothing about the physics either — iteration N is iteration
            # N whether you stop at 20 or at 200.
            f"{a.get('algorithm', 'osem').lower()}"
            f"-ss{sched}-g{a.get('gamma', 1.0):g}",
            f"fm-c{m.cos_power}r{m.rho_power}{'a' if m.first_hit_attenuation else ''}"
            f"-{a['cone_thickness']}-trunc{trunc:.3g}",
            f"cut-arm{d['max_ARM_sigma'] or 0:.4g}"
            f"-dmin{d.get('d_min') or 0:g}-e1max{d.get('E1_max') or 0:g}"
            # Appended only when set: an absent E1_min and E1_min 0 select the
            # same events.
            + (f"-e1min{d['E1_min']:g}" if d.get("E1_min") else "")
            + (f"-ringmin{int(d['ring_min'])}" if d.get("ring_min") else ""),
            f"ev-{d.get('n_subsample') or d.get('n_events') or 0:.0e}",
            f"dop-{dop_tag}",
            f"ekern-{a.get('energy_kernel', 'beta')}",
            pen_tag, bkg_tag, tv_tag, sens_tag,
        )))

    def _resolved_run_config(self) -> dict:
        """What this run actually used, for the on-disk record and the collision check."""
        def plain(x):
            if isinstance(x, dict):
                return {k: plain(w) for k, w in x.items()}
            if isinstance(x, (list, tuple)):
                return [plain(w) for w in x]
            if isinstance(x, Path):
                return str(x)
            if isinstance(x, (str, int, float, bool)) or x is None:
                return x
            return repr(x)
        m = self._sm_model
        return _resolved_record(plain({
            "resolved_inputs": self._resolved_inputs(),
            "cameras": [sensitivity_models.camera_record(c) for c in self._cameras],
            "lm_algo": self.config_algo,
            "volume": self.config_volume,
            "data": self.data_config,
            "resolved_forward_model": {
                "cos_power": m.cos_power,
                "rho_power": m.rho_power,
                "first_hit_attenuation": m.first_hit_attenuation,
            },
        }))

    def _resolved_inputs(self) -> dict:
        """The values and file contents behind the paths of the configuration."""
        constants = self._constants
        resolutions = digest = None
        if constants is not None:
            spatial = constants["spatial_resolutions"]
            resolutions = {
                "sigma_planar_mm": spatial["sigma_planar"],
                "sigma_DOI_mm": spatial["sigma_DOI"],
                "sigma_E_keV": float(energy_resolution_sigma(constants, self.data_config["E0"])),
                "doppler_C_LSO": constants["doppler_broadening"]["C_LSO"],
            }
            digest = hashlib.sha256(
                json.dumps(constants, sort_keys=True, default=str).encode()).hexdigest()
        calibration = self.data_config.get("doppler_calib")
        if calibration and str(calibration).lower() != "single_gauss":
            calibration = hashlib.sha256(Path(calibration).read_bytes()).hexdigest()
        return {
            "listmode": _listmode_digest(self.data_config["file_name"]),
            "resolutions": resolutions,
            "constants_sha256": digest,
            "doppler_calib_sha256": calibration,
            "sensitivity_sha256": self._sensitivity_sha256,
        }

    def _read_record(self) -> dict:
        """The record of the run directory, with the settings resolved."""
        path = self.save_reco_dir / "run_config.yaml"
        try:
            record = yaml.safe_load(path.read_text(encoding="utf-8"))
            return _resolved_record(record)
        except (yaml.YAMLError, UnicodeDecodeError, KeyError, TypeError, ValueError,
                AttributeError) as error:
            raise ConfigError(
                f"{path} is not a complete run record. Change lm_algo.save_file, or "
                "delete that directory.") from error

    def _check_record(self, resume: bool) -> None:
        """Compare this run with the record of the run directory.

        A repeated run must match in everything, as it replaces the files. A
        resume may also change the iterations, and continues with a warning
        where an older record lacks ``cameras`` or ``resolved_inputs``.
        """
        before = self._read_record()
        now = self._record
        diffs, unknown = _record_differences(before, now)
        # The input files are compared by what they hold, where the record says it.
        inputs = before.get("resolved_inputs") or {}
        ignored = {key for key, digest in (
            ("data.file_name", "listmode"),
            ("data.doppler_calib", "doppler_calib_sha256"),
            ("lm_algo.sensitivity_file", "sensitivity_sha256")) if digest in inputs}
        if resume:
            ignored |= {"lm_algo.first_iter", "lm_algo.last_iter", "lm_algo.save_every"}
        diffs = [d for d in diffs if d[0] not in ignored]
        self._lacking = unknown
        if self.config_algo.get("OSEM_subset_schedule") is None:
            diffs = [_as_n_subsets(d) if d[0] == "lm_algo.OSEM_subset_schedule" else d
                     for d in diffs]

        missing = f"cannot be checked: {', '.join(unknown)}"
        advice = "Change lm_algo.save_file, or delete that directory."
        if diffs:
            keys = [d[0] for d in diffs]
            lines = [sensitivity_models.describe_difference(*d, "on disk", "this run")
                     for d in diffs]
            raise ConfigError(
                f"{self.save_reco_dir} holds a run with a DIFFERENT config:\n"
                + sensitivity_models.list_differences(lines, keys)
                + (f"\n  {missing}" if unknown else "") + f"\n{advice}")
        if unknown and resume:
            logger.warning(f"The record of {self.save_reco_dir} lacks keys, which {missing}")
        elif unknown:
            raise ConfigError(
                f"{self.save_reco_dir}: the record of this run lacks keys, which "
                f"{missing}\n{advice}")

    def create_save_dir(self) -> None:
        """Choose the run directory and check that this run may write into it.

        Nothing in it is changed here: see ``_start_writing``.
        """
        # LM filename without path, extension, and "_LM" suffix
        lm_file = Path(self.data_config["file_name"]).stem
        if lm_file.endswith("_LM"):
            lm_file = lm_file[:-3]

        name = self.config_algo.get("save_file")
        self.save_reco_dir = (Path(self.config_algo["save_dir"]) / lm_file
                              / (self._run_tag() if name is None else name))

        # first_iter > 0 extends the run that is there.
        is_resume = self.config_algo.get("first_iter", 0) > 0

        # The log files do not count: log_dir may be the run directory.
        found = (sorted(p.name for p in self.save_reco_dir.iterdir()
                        if not (p.name.startswith("coresi_") and p.suffix == ".log"))
                 if self.save_reco_dir.exists() else [])
        # Built once, before anything is changed: the files it reads may move.
        self._record = self._resolved_run_config()
        # What the run being resumed does not record, and so stays unrecorded.
        self._lacking = []
        if not found:
            if is_resume:
                raise FileNotFoundError(
                    f"Resume requested (first_iter={self.config_algo['first_iter']}) but "
                    f"{self.save_reco_dir} is empty or missing. Run with first_iter=0 first.")
        elif (self.save_reco_dir / "run_config.yaml").exists():
            self._check_record(is_resume)
        elif is_resume:
            self._lacking = ["cameras", "resolved_inputs"]
            logger.warning(
                f"{self.save_reco_dir} has no run_config.yaml: whether it holds the run "
                "being resumed cannot be checked.")
        else:
            raise ConfigError(
                f"{self.save_reco_dir} is not empty and has no run_config.yaml, so it is "
                f"not taken for an earlier run. It holds: {', '.join(found[:10])}"
                + (f" and {len(found) - 10} more" if len(found) > 10 else "")
                + ". Change lm_algo.save_file or lm_algo.save_dir, or empty it.")

        self.save_reco_dir.mkdir(parents=True, exist_ok=True)
        self._writing = False

    def _start_writing(self) -> None:
        """Before the first output file of a run: remove what an earlier run of
        this command wrote there (not when resuming), and write the record."""
        if self._writing:
            return
        if not self.config_algo.get("first_iter", 0) > 0:
            for file in [*self.save_reco_dir.glob("iter.*.h5"),
                         self.save_reco_dir / "osem_likelihood.npy",
                         self.save_reco_dir / "run_config.yaml"]:
                file.unlink(missing_ok=True)
        # The directory name is only a label; this is the record of what produced
        # the iterations, and what a later run is compared with.
        record = self._record
        if self.config_algo.get("first_iter", 0) > 0:
            # What the earlier iterations used is not known: do not claim it.
            record = copy.deepcopy(record)
            for key in self._lacking:
                section, _, name = key.partition(".")
                if not name:
                    del record[section]
                    continue
                for holder in (record[section] if section == "cameras"
                               else [record[section]]):
                    del holder[name]
        (self.save_reco_dir / "run_config.yaml").write_text(
            yaml.safe_dump(record, sort_keys=True, default_flow_style=False),
            encoding="utf-8")
        self._writing = True
