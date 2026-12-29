# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT

from logging import getLogger
from math import acos, pi, sqrt


import numpy as np
import torch
import yaml
import time

from metreco.compton.coresi.single_layer_camera import SingleLayerCamera as Camera
from metreco.compton.coresi.single_layer_camera import constants_path
from metreco.compton.listmode import read_listmode
from metreco.errors import ConfigError

logger = getLogger("CORESI")

def event_ring(V1: torch.Tensor, V2: torch.Tensor, Ox: torch.Tensor, Oy: torch.Tensor,
               pitch_mm: float) -> torch.Tensor:
    """Crystal-ring separation of each event: the Chebyshev distance of the two
    crystals, ``round(max(|d.Ox|, |d.Oy|) / pitch)`` with ``d = V2 - V1`` and
    ``Ox``/``Oy`` the in-plane axes of the event's own camera ([N, 3] each).

    Exact on list-modes whose transverse coordinates are crystal centres (snapped
    positions); on list-modes with true interaction points it is the
    nearest-lattice approximation. The depth difference does not enter.
    """
    d = V2 - V1
    transverse = torch.maximum((d * Ox).sum(dim=1).abs(), (d * Oy).sum(dim=1).abs())
    return torch.round(transverse / pitch_mm).long()


def energy_resolution_key(E0) -> str:
    """Key of ``energy_resolutions`` for a source energy: 511 and 511.0 are the same."""
    return f"energy_{int(E0)}" if float(E0).is_integer() else f"energy_{E0}"


def energy_resolution_sigma(constants: dict, E0) -> float:
    """``sigma_E`` in keV of the constants for the source energy ``E0``."""
    try:
        return constants["energy_resolutions"][energy_resolution_key(E0)]["sigma_E"]
    except KeyError:
        raise ConfigError(
            f"No energy resolution for E0 = {E0} keV in the constants file: set "
            "resolutions.sigma_E_keV in the configuration.") from None


class Events:
    """
    Memory-efficient and GPU-friendly list-mode dataset for Compton imaging.
    Loads the entire list-mode file once and stores all event fields in tensors.
    """
    def __init__(
            self,
            data_file_name: str,
            constants: dict,
            events_device: torch.device,
            cameras: list[Camera],
            data_n_events: int = None,
            data_E0: float = None,
            data_max_ARM_sigma: float = 0.0,
            data_doppler_calib: str = None,
            data_n_best: int = None,
            data_n_subsample: int = None,
            data_d_min: float = 0.0,
            data_E1_max: float = None,
            data_selection_eff: str = None,
            data_E1_min: float = None,
            data_ring_min: int = None):
        """
        data_file_name: HDF5 with a dataset ``listmode`` of columns
            [x1,y1,z1,e1, x2,y2,z2,e2, Rs] (mm, keV, camera index)
        data_E0: source energy in keV; None takes e1 + e2 of each event
        """
        start = time.time()
        logger.info(f"Processing {data_file_name}")
        self.device = events_device
        raw = torch.tensor(read_listmode(data_file_name), dtype=torch.float32)
        sector = raw[:, 8]
        wrong = ~((sector == sector.round()) & (sector >= 0) & (sector < len(cameras)))
        if wrong.any():
            raise ConfigError(
                f"{data_file_name}: column 9 is the camera of the event and must be an "
                f"integer from 0 to {len(cameras) - 1} ({len(cameras)} camera(s) in the "
                f"configuration), got {float(sector[wrong][0]):g}")

        # Preliminary per-event cuts, applied BEFORE honoring data_n_events so that
        # "n_events" counts events that PASSED these cuts (not raw file rows).
        #   d_min  : drop pairs with |V1 - V2| < d_min                (mm; 0/None = off)
        #   E1_max : drop events with E1 (scatter deposit, col 3) > E1_max  (keV; None = off)
        #   E1_min : drop events with E1 < E1_min                             (keV; None = off)
        #   ring_min: drop pairs whose crystals are < ring_min rings apart (event_ring; None/0 = off)
        keep = torch.ones(raw.shape[0], dtype=torch.bool)
        if data_d_min:
            dist = (raw[:, 0:3] - raw[:, 4:7]).norm(dim=1)
            keep &= dist >= data_d_min
        if data_E1_max is not None:
            keep &= raw[:, 3] <= data_E1_max
        if data_E1_min is not None:
            keep &= raw[:, 3] >= data_E1_min
        if data_ring_min:
            pitch = cameras[0].crystal_pitch_mm
            if pitch is None:
                raise ConfigError(
                    "data.ring_min counts crystal rings, so it needs crystal_pitch_mm in "
                    "the config's cameras.common_attributes block."
                )
            rs = raw[:, 8].long()
            ox = torch.tensor([[c.Ox.x, c.Ox.y, c.Ox.z] for c in cameras], dtype=raw.dtype)[rs]
            oy = torch.tensor([[c.Oy.x, c.Oy.y, c.Oy.z] for c in cameras], dtype=raw.dtype)[rs]
            keep &= event_ring(raw[:, 0:3], raw[:, 4:7], ox, oy, pitch) >= int(data_ring_min)
        if (data_d_min or (data_E1_max is not None) or (data_E1_min is not None)
                or data_ring_min):
            logger.info(
                f"Preliminary cuts (d_min={data_d_min} mm, ring_min={data_ring_min}, "
                f"E1_min={data_E1_min} keV, E1_max={data_E1_max} keV): "
                f"kept {int(keep.sum()):,}/{keep.shape[0]:,} events")
            raw = raw[keep]
        if data_n_events is not None:
            raw = raw[:data_n_events]

        raw = raw.to(self.device)
    
        self.V1 = raw[:, 0:3]         # [N,3] mm
        self.Ee = raw[:,3]
        self.V2 = raw[:, 4:7]         # [N,3] mm
        self.Eg = raw[:,7]
        Rs = raw[:,8].long() 

        axis = self.V1 - self.V2                       # [N,3]
        axis = axis / axis.norm(dim=1, keepdim=True)   # normalize
        self.axis = axis                                # [N,3]

        if data_E0 is None:
            self.E0 = self.Ee + self.Eg
        else:
            self.E0 = torch.full_like(self.Ee, data_E0)

        cosbeta = (1.0 - self.Ee * 511.0 / (self.E0 * (self.E0 - self.Ee))).clamp(-1.0, 1.0)
        self.beta = torch.acos(cosbeta)
        self.camera_Oz = self.get_camera_axis(Rs, cameras) 
        self.depth_z = self.compute_depth_z(Rs,cameras)

        delta_vec          = self.V2 - self.V1                              # [N, 3]
        self.delta_mag     = delta_vec.norm(dim=1)                          # [N]  = |delta|
        self.delta_dot_oz  = (delta_vec * self.camera_Oz).sum(dim=1)        # [N]  = camera_Oz · delta

        const_db = self.get_doppler_constants(constants)
        sigma_doppler = self.compute_sigma_doppler(self.E0, self.Ee, cosbeta, const_db)

        E_resolution = self.get_energy_resolutions(data_E0, constants)
        sigma_energy = self.compute_sigma_energy(self.E0, self.Ee, E_resolution)
        # Raw per-single energy sigma (keV), kept as a plain float for the exact
        # E-space kernel branch of SM_arm (lm_algo.energy_kernel: espace), which
        # needs sigma_E itself rather than the beta-propagated sigma_energy.
        self.sigma_E_keV = float(E_resolution)

        spatial_resolutions = self.get_spatial_resolutions(constants)
        # Wrap as 1-element tensors so modify_views()'s .view() call works
        self.parallel_res = torch.tensor([spatial_resolutions[0]], device=self.device, dtype=torch.float32)
        self.DOI_res = torch.tensor([spatial_resolutions[1]], device=self.device, dtype=torch.float32)

        # Kept separately for the kernel of SM_arm: sigma_β² from the energy
        # resolution and sigma_dop (Ribberfors, one value per event).
        self.sigma_energy_sq = sigma_energy * sigma_energy
        self.sigma_doppler = sigma_doppler

        # K-component Doppler mixture kernel, stored stacked as [N, K] (later
        # reshaped to [N, K, 1, 1, 1] like V1, so SM_arm indexes mix_s_sq[:, c]).
        # Without a calibration K = 1 with weight 1 and sigma = sigma_doppler,
        # i.e. a single Gaussian.
        sigma_doppler_sq = sigma_doppler * sigma_doppler
        self.mix_s_sq = sigma_doppler_sq.unsqueeze(1)              # [N, 1]
        self.mix_k = torch.ones_like(sigma_doppler).unsqueeze(1)   # [N, 1]

        # Per-event probability that the event survived an upstream selection whose
        # criterion is NOT observable in the listmode (a cut on the true angular
        # error in simulation, say). Such a cut is a property of the EVENT, not of the
        # voxel, so it does not belong in the cone kernel: it belongs in the
        # sensitivity, which must integrate only over events that could have been
        # kept. Left at 1 the sensitivity counts cones the data never contained.
        # Stored as a polynomial in beta [deg] of log(efficiency).
        self.selection_eff = torch.ones_like(self.beta)
        if data_selection_eff:
            import numpy as _np
            try:
                d = dict(_np.load(data_selection_eff))
                lo, hi = _np.asarray(d["beta_range_deg"]).ravel()[:2]
                d["c_logeff"], d["cut_deg"]
            except FileNotFoundError:
                raise
            except Exception as error:
                raise ConfigError(
                    f"{data_selection_eff}: not a selection efficiency file (.npz with "
                    f"beta_range_deg, c_logeff, cut_deg): {error}") from error
            bdeg = _np.clip(torch.rad2deg(self.beta).detach().cpu().numpy(), lo, hi)
            eff = _np.clip(_np.exp(_np.polyval(d["c_logeff"], bdeg)), 1e-6, 1.0)
            self.selection_eff = torch.from_numpy(
                _np.ascontiguousarray(eff, dtype=_np.float32)).to(self.device)
            logger.info(
                f"Selection efficiency applied (cut {float(_np.asarray(d['cut_deg']).ravel()[0])} deg): "
                f"mean {eff.mean():.4f}, range {eff.min():.4f}-{eff.max():.4f}")

        if data_doppler_calib:
            from metreco.compton.doppler_kernel import load_default_calibration
            calib = load_default_calibration(data_doppler_calib)
            if calib is None:
                logger.warning(f"Doppler mixture calib file not found: {data_doppler_calib}; "
                               f"falling back to single-Gauss kernel (identity mixture)")
            else:
                beta_deg_np = torch.rad2deg(self.beta).detach().cpu().numpy()
                dev = self.device
                params = calib.mixture_params(beta_deg_np)
                if len(params) == 4:            # 2-component scheme: (s1, s2, k1, k2)
                    s1, s2, k1, k2 = params
                    s_np = np.stack([s1, s2], axis=1)          # [N, 2]
                    k_np = np.stack([k1, k2], axis=1)
                else:                            # K-component scheme: (sigma[K,N], k[K,N])
                    s_np = np.asarray(params[0]).T              # [N, K]
                    k_np = np.asarray(params[1]).T
                # σ_c are already in radians: used as they are, no analytical scaling
                t_s = torch.from_numpy(np.ascontiguousarray(s_np, dtype=np.float32)).to(dev)
                self.mix_s_sq = t_s * t_s
                self.mix_k = torch.from_numpy(
                    np.ascontiguousarray(k_np, dtype=np.float32)).to(dev)
                logger.info(f"Doppler mixture kernel enabled with K={self.mix_k.shape[1]} "
                            f"components (E_source={calib.E_source_keV} keV, "
                            f"{calib.n_events:,} events, poly degree {calib.poly_degree})")

        # Per-event σ_θ evaluated at the world origin (voxel = origin). This
        # is the system_matrix SM_arm σ_θ formula but computed once at a single
        # representative voxel instead of per-voxel. Used for the ARM filter
        # below and for the shape of the additive background; the system matrix
        # computes σ_θ per voxel.
        sigma_par_sq_t = torch.tensor(float(spatial_resolutions[0])**2,
                                      dtype=torch.float32, device=self.device)
        sigma_doi_sq_t = torch.tensor(float(spatial_resolutions[1])**2,
                                      dtype=torch.float32, device=self.device)
        # At voxel = (0,0,0): (voxel − V1) = −V1
        neg_V1 = -self.V1
        rho_j_sq = (neg_V1 * neg_V1).sum(dim=1)  # |V1|²
        r1_s_mag = torch.sqrt(rho_j_sq)
        # cos_delta_j = axis · (voxel − V1) / |voxel − V1| where axis = (V1−V2)/|Δ|
        axis_vec = (self.V1 - self.V2) / self.delta_mag.unsqueeze(1)
        cos_delta_j = (axis_vec * neg_V1).sum(dim=1) / r1_s_mag
        cos_delta_j = cos_delta_j.clamp(-1.0, 1.0)
        # r1_s_dot_oz = r1_s · Oz with r1_s = V1 − voxel = V1 at origin;
        # per system_matrix convention r1_s_dot_oz = −(Oz · (voxel − V1)) = Oz · V1
        r1_s_dot_oz_origin = (self.camera_Oz * self.V1).sum(dim=1)

        delta_mag_sq = self.delta_mag * self.delta_mag
        delta_mag_cu = delta_mag_sq * self.delta_mag
        r1_s_mag_cu = rho_j_sq * r1_s_mag
        A_sm = self.delta_mag * r1_s_mag * cos_delta_j  # r1_s · delta
        sin_theta_sq = (1.0 - cos_delta_j * cos_delta_j).clamp(min=1e-10)
        f1 = rho_j_sq * (delta_mag_sq + A_sm)
        f2 = delta_mag_sq * (rho_j_sq + A_sm)
        denom1_sq = sin_theta_sq * delta_mag_cu * delta_mag_cu * r1_s_mag_cu * r1_s_mag_cu
        num_r1_sq = f1 * f1 * delta_mag_sq - 2.0 * A_sm * f1 * f2 + f2 * f2 * rho_j_sq
        dr1_sq = num_r1_sq / denom1_sq
        dr2_sq = 1.0 / delta_mag_sq
        
        num_r1_zp = self.delta_dot_oz * f1 - r1_s_dot_oz_origin * f2
        dr1_zp_sq = num_r1_zp * num_r1_zp / denom1_sq
        denom2_sq = sin_theta_sq * delta_mag_cu * delta_mag_cu * r1_s_mag * r1_s_mag
        num_r2_zp = r1_s_dot_oz_origin * delta_mag_sq - self.delta_dot_oz * A_sm
        dr2_zp_sq = num_r2_zp * num_r2_zp / denom2_sq

        sigma_theta_sq_origin = (
            sigma_par_sq_t * (dr1_sq + dr2_sq)
            + (sigma_doi_sq_t - sigma_par_sq_t) * (dr1_zp_sq + dr2_zp_sq)
        ).clamp_(min=0.0)
        # Stored: the geometric angular variance evaluated at the
        # origin is the only voxel-independent handle on how wide THIS event's cone
        # is, which the additive-background shapes need to avoid degenerating into a
        # disguised sigma_arm cut. See algorithm.py::_background_shape.
        self.sigma_theta_sq_origin = sigma_theta_sq_origin

        # The first-order sigma_theta above is a linearisation, calibrated only for
        # vertex separations dm >~ 2.5 mm and beta <~ 105 deg; outside that box it
        # UNDER-estimates the width by up to 45 %, so those events enter the
        # reconstruction with cones narrower than they deserve and are weighted as if
        # they were better measured than they are. d_min and E1_max exist to keep the
        # population inside it. Say how much of it is outside instead of leaving the
        # user to know: this is a warning, not a cut — the thresholds are a modelling
        # choice and the data may legitimately sit outside them.
        _DM_MIN_MM, _BETA_MAX_DEG = 2.5, 105.0
        try:
            _n = self.delta_mag.numel()
            if _n:
                _out_dm = int((self.delta_mag.reshape(-1) < _DM_MIN_MM).sum())
                _beta_deg = self.beta.reshape(-1) * (180.0 / pi)
                _out_beta = int((_beta_deg > _BETA_MAX_DEG).sum())
                if _out_dm or _out_beta:
                    logger.warning(
                        f"sigma_theta is a first-order formula calibrated for "
                        f"dm >= {_DM_MIN_MM} mm and beta <= {_BETA_MAX_DEG} deg; "
                        f"{100.0 * _out_dm / _n:.1f} % of events are below the dm "
                        f"threshold and {100.0 * _out_beta / _n:.1f} % above the beta "
                        f"one. There it under-estimates the cone width by up to 45 %. "
                        f"data.d_min and data.E1_max are the cuts that keep the "
                        f"population inside it."
                    )
        except Exception:  # diagnostics must never break a reconstruction
            logger.debug("sigma_theta validity check skipped", exc_info=True)

        # σ_arm filter: sigma_theta (geometry, per voxel-origin) and sigma_beta
        # (energy resolution) summed in quadrature. The Doppler term is deliberately
        # NOT part of the filter:
        #   - once the Doppler kernel is a mixture, its width is a property of the
        #     POPULATION at a given beta, not of the individual event, so cutting on it
        #     is a disguised beta cut carrying no per-event information;
        #   - for a heavy-tailed mixture the RMS is dominated by the widest component
        #     (with the packaged K=4 calibrations, degrees to more than 10 deg of
        #     RMS against a core below 0.5 deg), so the same threshold would mean
        #     something completely different.
        # The Doppler spread stays where it belongs: in the kernel, applied once.
        sigma_total_filter = torch.sqrt(self.sigma_energy_sq + sigma_theta_sq_origin)

        # Data-validity guard: events at the Compton edge (beta -> pi; Ee ->
        # 2*E0/3 at 511 keV) are singular — sigma_energy's sqrt argument reaches
        # zero (inf) or goes negative in float32 (NaN), and sigma_doppler divides
        # by sin(beta)=0 (inf). A single such event NaNs the whole OSEM volume.
        # Drop them explicitly, with a logged count.
        finite = torch.isfinite(sigma_total_filter)
        n_nonfinite = int((~finite).sum())
        if n_nonfinite:
            logger.warning(
                f"Dropping {n_nonfinite} events with non-finite sigma_arm "
                f"(Compton-edge singularity: beta ~ pi)")
            self._apply_mask(finite)
            sigma_total_filter = sigma_total_filter[finite]

        # Two mutually-exclusive event filter modes (n_best wins if both set).
        #   - n_best: keep the N events with the smallest σ_arm (fixed-statistics
        #     comparison across recons; cut threshold becomes data-dependent)
        #   - max_ARM_sigma: keep all events with σ_arm <= threshold (classic cut)
        if data_n_best is not None and data_n_best > 0:
            self.filter_events_top_n(sigma_total=sigma_total_filter, n_best=data_n_best)
        elif data_max_ARM_sigma != 0:
            self.filter_events(sigma_total=sigma_total_filter, max_ARM=data_max_ARM_sigma)

        # Optional post-filter statistics cap: keep the first N SURVIVING events
        # (original file order). Applied AFTER the σ_arm cut, so it trims the
        # population size WITHOUT reshaping the σ_arm distribution of the
        # selection — this isolates the pure statistics effect. Contrast with
        # n_best above, which keeps the sharpest N and thus tightens the
        # effective cut. A file-order prefix is representative only if the events
        # of the file are not ordered by source or position.
        if data_n_subsample is not None and data_n_subsample > 0:
            self.subsample_first_n(n_keep=data_n_subsample)

        self.n_events = len(self.V1)
        logger.info(f"Loaded {self.n_events:.2e} events from {data_file_name}")

        self.modify_views()

        total_bytes = 0
        for attr in dir(self):
            val = getattr(self, attr)
            if torch.is_tensor(val):
                total_bytes += val.element_size() * val.numel()
        logger.info(f"Memory usage: {total_bytes / 1024 / 1024:.2f} MB")
        logger.info(f"Took {time.time() - start:.2f} seconds to read and preprocess data")

    def get_camera_axis(self,
                        Rsector: torch.Tensor,
                        cameras: list[Camera]) -> torch.Tensor:
        """
        Returns the camera axis for each event.
        """
        camera_Oz_table = torch.tensor(
        [[cam.Oz.x, cam.Oz.y, cam.Oz.z] for cam in cameras],
        dtype=torch.float32,
        device=self.device
        )  # shape: [n_cameras, 3]

        return camera_Oz_table[Rsector] 
    
    def compute_depth_z(self,
                      Rsector: torch.Tensor,
                      cameras: list[Camera]) -> torch.Tensor:

        # Depth along the camera's inward normal. This function derives that
        # normal from centre/|centre|, while SM_arm's cos_theta_j — the OTHER
        # half of the same exp(-mu*depth_z / cos_theta_j) term — derives it from
        # Oz. The two agree only when Oz == -centre/|centre|, as in a ring; a
        # camera whose Oz is not radial would silently mix two different axes
        # inside one physical factor, and a camera at the world origin would
        # divide by zero here. centre/|centre| is kept as the axis here (on a
        # ring it differs from -Oz by one float32 ulp, which is enough to change
        # the numbers of a long reconstruction), and the agreement is checked
        # and the degenerate case refused.
        camera_center_table = torch.tensor(
        [[cam.centre.x, cam.centre.y, cam.centre.z] for cam in cameras],
        dtype=torch.float32,
        device=self.device
        )  # shape: [n_cameras, 3]
        norms = camera_center_table.norm(dim=1)
        if bool((norms == 0).any()):
            raise ConfigError(
                "A camera sits at the world origin, so centre/|centre| is not a "
                "direction: compute_depth_z cannot define a depth axis for it."
            )
        oz_table = torch.tensor(
            [[-cam.Oz.x, -cam.Oz.y, -cam.Oz.z] for cam in cameras],
            dtype=torch.float32, device=self.device,
        )
        disagreement = (camera_center_table / norms[:, None] - oz_table).abs().max()
        if float(disagreement) > 1e-4:
            raise ConfigError(
                f"Camera -Oz and centre/|centre| disagree by {float(disagreement):.3e}: "
                "compute_depth_z measures depth along the second and SM_arm's "
                "cos_theta_j along the first, so the attenuation factor "
                "exp(-mu*depth_z / cos_theta_j) would mix two different axes. "
                "Set Oz to the inward normal, or make the camera centre radial."
            )

        camera_centers = camera_center_table[Rsector] # shape: [N, 3]
        res = torch.sum( (camera_centers/camera_centers.norm(dim=1, keepdim=True)) *
                          (self.V1 - camera_centers), dim=1)  # shape: [N,]
        return res
   
    def get_doppler_constants(self, constants: dict = None) -> float:
        """C_LSO (sigma of the LSO Compton profile, the Doppler floor).

        Read from the passed ``constants`` dict, so that the config
        ``resolutions:`` block, which main.py applies to it, takes effect.
        Without the key there, read from the resolved constants file of the
        cameras.
        """
        try:
            return constants["doppler_broadening"]["C_LSO"]
        except (KeyError, TypeError):
            try:
                with open(constants_path(), "r", encoding="utf-8") as fh:
                    return yaml.safe_load(fh)["doppler_broadening"]["C_LSO"]
            except (IOError, KeyError) as e:
                raise ConfigError(
                    f"Failed to load constants for doppler broadening: {e}") from e
    
    def get_energy_resolutions(self, E0: float, constants: dict) -> float:
        """Returns the energy resolution sigma for each event."""
        return energy_resolution_sigma(constants, E0)

    def get_spatial_resolutions(self, constants: dict) -> dict:
        """Returns the spatial resolution sigmas."""
        try:
            return constants["spatial_resolutions"]["sigma_planar"], constants["spatial_resolutions"]["sigma_DOI"]
        except KeyError:
            raise ConfigError("Spatial resolutions not found in the constants file")

    def compute_sigma_doppler(self,
                      E0: float,
                      Edep : torch.Tensor,
                      cos_beta : torch.Tensor,
                      c_db: float)-> torch.Tensor:
        """Compute the Doppler broadening contribution to the scattering
        angle uncertainty (Ribberfors / Matscheko).

        Returns **σ** (standard deviation), consistent with sigma_energy.
        ``c_db`` must therefore be the σ of the material Compton profile
        (Δp_z / m_e c), not its FWHM. See constants.yaml for the LSO value.
        """
        A = E0 - Edep
        B = E0 / 511.0
        sin_theta = torch.sqrt(1.0 - cos_beta**2)
        delta_E_dop = (A / E0) * torch.sqrt(E0**2 + A**2 - 2 * E0 * A * cos_beta) * c_db

        return ((1.0 + B * (1.0 - cos_beta))**2 / (E0 * B * sin_theta)) * delta_E_dop

    def compute_sigma_energy(self,
                             E0: float,
                             Edep: torch.Tensor,
                             sigma_E:float) -> torch.Tensor:
        """Compute the total energy resolution sigma for each event."""
        frac = E0/511
        delta_E_res = E0/((E0-Edep)*torch.sqrt(2* E0 * Edep * frac - (Edep**2) * (1+ 2*frac)))
        return delta_E_res * sigma_E
    
    def _apply_mask(self, mask):
        """Apply a per-event boolean mask to all per-event tensors."""
        self.V1 = self.V1[mask].contiguous()
        self.V2 = self.V2[mask].contiguous()
        self.axis = self.axis[mask].contiguous()
        self.Ee = self.Ee[mask].contiguous()
        self.Eg = self.Eg[mask].contiguous()
        self.E0 = self.E0[mask].contiguous()
        self.beta = self.beta[mask].contiguous()
        self.camera_Oz = self.camera_Oz[mask].contiguous()
        self.depth_z = self.depth_z[mask].contiguous()
        self.delta_mag    = self.delta_mag[mask].contiguous()
        self.delta_dot_oz = self.delta_dot_oz[mask].contiguous()
        self.sigma_energy_sq = self.sigma_energy_sq[mask].contiguous()
        self.sigma_doppler = self.sigma_doppler[mask].contiguous()
        self.mix_s_sq = self.mix_s_sq[mask].contiguous()
        self.mix_k = self.mix_k[mask].contiguous()
        self.selection_eff = self.selection_eff[mask].contiguous()
        self.sigma_theta_sq_origin = self.sigma_theta_sq_origin[mask].contiguous()
        if len(self.V1) == 0:
            # An empty selection is a legitimate state, not a fatal error: a
            # sensitivity generator streams synthetic events in chunks and the
            # sigma_arm cut systematically empties the ones above beta ~ 92 deg.
            # The "no events at all" case is a usage error and is caught in main.run().
            logger.warning("All events were filtered out of this batch.")

    def filter_events(self, sigma_total, max_ARM: float):
        """Filter out events with ARM greater than max_ARM."""
        logger.info(f"Filtering out events with ARM > {max_ARM}  rad")
        self._apply_mask(sigma_total <= max_ARM)

    def filter_events_top_n(self, sigma_total, n_best: int):
        """Keep only the N events with the smallest σ_arm (top-N by precision).

        Equivalent to a per-dataset adaptive threshold: the cut value becomes
        whatever σ_arm corresponds to the N-th smallest event. Used for
        fixed-statistics comparisons across reconstructions (e.g. radial scans
        where the σ_arm distribution shifts with source position).
        """
        n_total = sigma_total.numel()
        if n_total == 0:
            return
        n_keep = min(int(n_best), n_total)
        # Indices of n_keep smallest (largest=False -> smallest)
        _, idx = torch.topk(sigma_total, n_keep, largest=False)
        idx, _ = torch.sort(idx)  # preserve original event ordering
        kept_max = sigma_total[idx].max().item()
        logger.info(f"Keeping top {n_keep:,} events by σ_arm (out of {n_total:,}); "
                    f"effective cut σ_arm <= {kept_max:.4f} rad")
        mask = torch.zeros(n_total, dtype=torch.bool, device=sigma_total.device)
        mask[idx] = True
        self._apply_mask(mask)

    def subsample_first_n(self, n_keep: int):
        """Keep the first ``n_keep`` surviving events in original file order.

        Applied AFTER the σ_arm filter to cap statistics while preserving the
        σ_arm distribution of the selection (unlike ``filter_events_top_n``,
        which keeps the sharpest events and so tightens the effective cut). The
        prefix has the composition of all survivors only if the file is not
        ordered by source or position.
        """
        n_total = len(self.V1)
        if n_keep >= n_total:
            logger.info(f"n_subsample={n_keep:,} >= surviving events "
                        f"({n_total:,}); keeping all")
            return
        logger.info(f"Subsampling to first {n_keep:,} surviving events "
                    f"(of {n_total:,} passing the σ_arm cut)")
        mask = torch.zeros(n_total, dtype=torch.bool, device=self.V1.device)
        mask[:n_keep] = True
        self._apply_mask(mask)

    def modify_views(self):
        self.V1 = self.V1.view(-1, 3, 1, 1, 1)       # [N, 3, 1, 1, 1]
        self.V2 = self.V2.view(-1, 3, 1, 1, 1)       # [N, 3, 1, 1, 1]
        self.axis = self.axis.view(-1, 3, 1, 1, 1)   # [N, 3, 1, 1, 1]
        self.Ee = self.Ee.view(-1, 1, 1, 1)          # [N, 1, 1, 1]
        self.Eg = self.Eg.view(-1, 1, 1, 1)          # [N, 1, 1, 1]
        self.E0 = self.E0.view(-1, 1, 1, 1)          # [N, 1, 1, 1]
        self.beta = self.beta.view(-1, 1, 1, 1)          # [N, 1, 1, 1]
        self.camera_Oz = self.camera_Oz.view(-1, 3, 1, 1, 1)   # [N, 3, 1, 1, 1]
        self.depth_z = self.depth_z.view(-1,1,1,1)  # [N,1,1,1]
        self.delta_mag    = self.delta_mag.view(-1, 1, 1, 1)
        self.delta_dot_oz = self.delta_dot_oz.view(-1, 1, 1, 1)
        self.sigma_energy_sq = self.sigma_energy_sq.view(-1,1,1,1)
        K = self.mix_k.shape[1]
        self.mix_s_sq = self.mix_s_sq.view(-1,K,1,1,1)
        self.mix_k = self.mix_k.view(-1,K,1,1,1)
        self.parallel_res = self.parallel_res.view(-1,1,1,1)
        self.DOI_res = self.DOI_res.view(-1,1,1,1)


    



