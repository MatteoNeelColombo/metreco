# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT

import os
from logging import getLogger
from math import pi

import numpy as np
import torch

from metreco.compton.coresi.single_layer_camera import SingleLayerCamera as Camera
from metreco.compton.coresi.Events import Events
from metreco.compton.coresi.image import Image
from metreco.errors import ConfigError

logger = getLogger("CORESI")
torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True

def _has_cpp_compiler() -> bool:
    """Whether ``torch.compile`` finds the C++ compiler that it needs (CPU and CUDA)."""
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler
    except ImportError:  # a torch that looks for it elsewhere: let it compile
        return True
    try:
        get_cpp_compiler()
    except Exception:
        return False
    return True


_NO_COMPILER_WARNING = (
    "No working C++ compiler found: the projector runs uncompiled, "
    "which is many times slower and gives the same results within rounding. To "
    "compile it, install g++ (for example `apt install g++` or `conda "
    "install -c conda-forge gxx`; on macOS `xcode-select --install`) "
    "or set CXX to a compiler.")


def _uncompiled_on_failure(compiled, uncompiled):
    """``compiled``, replaced by ``uncompiled`` for good once it cannot be built."""
    state = {"line": compiled}

    def line(*args):
        if state["line"] is compiled:
            try:
                return compiled(*args)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:
                if "out of memory" in str(error).lower():
                    raise
                reason = (str(error).strip().splitlines() or [""])[0]
                logger.warning(f"{_NO_COMPILER_WARNING} torch.compile failed with "
                               f"{type(error).__name__}: {reason}")
                logger.debug("torch.compile failed", exc_info=True)
                state["line"] = uncompiled
        return uncompiled(*args)

    line.__name__ = uncompiled.__name__
    return line


class SM_Model(object):
    # `lm_algo.model` (deprecated) names one of five combinations of the
    # forward-model weight; `lm_algo.forward_model` expresses the same thing as
    # three orthogonal flags. This is the mapping between the two.
    LEGACY_MODEL_TRIPLES = {
        "cos0rho0":     dict(cos_power=0, rho_power=0, first_hit_attenuation=False),
        "cos0rho2":     dict(cos_power=0, rho_power=2, first_hit_attenuation=False),
        "cos1rho2":     dict(cos_power=1, rho_power=2, first_hit_attenuation=False),
        "cos1rho3":     dict(cos_power=1, rho_power=3, first_hit_attenuation=False),
        "cos0rho2attn": dict(cos_power=0, rho_power=2, first_hit_attenuation=True),
    }
    # Names for which `use_attenuation` has no effect: they compute no incidence
    # angle, so they have no attenuation term to switch. The other three names
    # (cos1rho2, cos1rho3, cos0rho2attn) honour it.
    ATTENUATION_INERT_MODELS = frozenset({"cos0rho0", "cos0rho2"})

    def __init__(
        self,
        config_mlem: dict,
        config_volume: dict,
        cameras: list[Camera],
        E_0: float,
        device: torch.device,
    ):
        super(SM_Model, self).__init__()
        self.cone_thickness = config_mlem["cone_thickness"]
        # NIST cm²/g × g/cm³ = cm⁻¹; divide by 10 to get mm⁻¹, matching the
        # depth_z (mm) used in the SM_arm attenuation.
        # Wrap as a device-tensor so torch.compile on SM_arm doesn't trip on the
        # Python-scalar/CPU-tensor multiply with cuda depth_z in mu_total*(depth_z/cos).
        _mu = cameras[0].get_total_diff_xsection(E_0) * cameras[0].density / 10.0
        self.mu_total = torch.tensor(float(_mu), dtype=torch.float32, device=device)

        # ── Forward-model triple: cos_power, rho_power, first_hit_attenuation ──
        # `lm_algo.forward_model.{cos_power,rho_power,first_hit_attenuation}`
        # sets the weight. `model:` is a deprecated alias mapped onto
        # LEGACY_MODEL_TRIPLES above; supplying both `model` and `forward_model`
        # is an error.
        #
        # With `model:`, the attenuation also depends on `use_attenuation`
        # (default True when absent), honoured only for the names that compute
        # theta_j. `forward_model:` refuses that key:
        # `first_hit_attenuation` says the same thing directly.
        has_model = "model" in config_mlem
        has_forward_model = "forward_model" in config_mlem
        has_use_attenuation = "use_attenuation" in config_mlem

        if has_model and has_forward_model:
            raise ConfigError(
                "lm_algo: specify either the deprecated 'model' string or "
                "'forward_model' (cos_power/rho_power/first_hit_attenuation), "
                "not both."
            )

        if has_forward_model and has_use_attenuation:
            raise ConfigError(
                "lm_algo.use_attenuation is not accepted together with "
                "'forward_model': set forward_model.first_hit_attenuation "
                "directly instead. use_attenuation is honoured only alongside "
                "the deprecated 'model' string."
            )

        if has_model:
            name = config_mlem["model"]
            if name not in self.LEGACY_MODEL_TRIPLES:
                raise ConfigError(
                    f"Model {name} is not supported, either use "
                    + ", ".join(self.LEGACY_MODEL_TRIPLES))
            forward_model = dict(self.LEGACY_MODEL_TRIPLES[name])
            # With the deprecated alias, an absent use_attenuation means True.
            use_attenuation = bool(config_mlem.get("use_attenuation", True))
            if name in self.ATTENUATION_INERT_MODELS:
                if has_use_attenuation:
                    logger.info(
                        f"lm_algo.use_attenuation={config_mlem['use_attenuation']!r} "
                        f"has NO EFFECT for lm_algo.model={name!r}: this model "
                        f"never computes theta_j, so there is no attenuation "
                        f"term to toggle."
                    )
                # forward_model['first_hit_attenuation'] stays at the table's
                # value (False for both cos0rho0 and cos0rho2) regardless.
            else:
                forward_model["first_hit_attenuation"] = use_attenuation
            logger.info(
                f"lm_algo.model={name!r} is deprecated; mapped to "
                f"forward_model={forward_model} (use_attenuation="
                + (repr(config_mlem["use_attenuation"]) if has_use_attenuation
                   else "absent, which means True") + ")"
            )
        elif has_forward_model:
            forward_model = config_mlem["forward_model"]
        else:
            # Default: cos0 WITH first-hit crystal self-attenuation
            # (`cos0rho2attn`), the first-principles weight derived in the
            # comment below. `cos1rho2` with attenuation counts the crystal
            # obliquity twice (once via cos(theta_j), once via the path length
            # depth/cos(theta_j) of the attenuation).
            logger.info(
                "lm_algo.forward_model absent (and no deprecated 'model' "
                "key): defaulting to cos_power=0, rho_power=2, "
                "first_hit_attenuation=True (cos0rho2attn, the derived "
                "model -- see system_matrix_model.py)."
            )
            forward_model = dict(cos_power=0, rho_power=2, first_hit_attenuation=True)

        self.cos_power = int(forward_model["cos_power"])
        self.rho_power = int(forward_model["rho_power"])
        self.first_hit_attenuation = bool(forward_model["first_hit_attenuation"])
        # No floor is applied to 1/rho: 1/rho^2 does not make the boundary
        # voxels over-attractive. Averaged over vertices around the whole ring,
        # the geometric weight at r >= 76 mm is only 1.80x the one of a central
        # source, and in the FOV corners it is 0.93x the ring average. Counts
        # that pile up at the boundary come from events that the angular model
        # cannot explain; see the additive background in algorithm.py.
        #
        # Derivation of the default, cos0 WITH crystal self-attenuation. For a
        # detector element at depth `depth` seen under angle theta_j from the
        # crystal normal, the first-interaction rate is (projected area) h_x h_y
        # cos(theta)/rho^2 x (survival) exp(-mu_tot*depth/cos(theta)) x
        # (interaction in the element) mu_c*h_z/cos(theta). The two cos CANCEL:
        # 1/rho^2 * exp(...) remains. So `cos_power=1` together with
        # `first_hit_attenuation=True` counts the obliquity twice, and
        # `cos_power=0` with attenuation off ignores it entirely.
        # `cos_power=1` with `first_hit_attenuation=True` remains expressible —
        # no constraint is enforced between the three flags — this comment is
        # the whole warning.

        # Derived, NOT a config key: theta_j (the crystal-normal incidence
        # angle) is only needed to weight by cos(theta_j)^cos_power or to
        # compute the attenuation path length; skip computing it (fairly
        # expensive) whenever neither applies.
        self.compute_theta_j = self.cos_power > 0 or self.first_hit_attenuation
        self.do_nothing = self.cos_power == 0 and self.rho_power == 0

        logger.info(
            f"SM_arm forward model: cos_power={self.cos_power}, "
            f"rho_power={self.rho_power}, "
            f"first_hit_attenuation={self.first_hit_attenuation}"
        )
        # Human-readable tag for save-dir naming (algorithm.py::create_save_dir);
        # not used for anything numerical.
        self.model_tag = (
            f"c{self.cos_power}r{self.rho_power}"
            + ("attn" if self.first_hit_attenuation else "")
        )

        cos_power = self.cos_power
        rho_power = self.rho_power

        def model(*args):
            # Called either as model(cos_theta_j, inv_rho_j) when compute_theta_j
            # is True, or as model(inv_rho_j) otherwise (see SM_arm/
            # SM_parallel_thickness below). Keep the order and grouping of the
            # multiplications: in float32 another grouping changes the last bits
            # of the result.
            if cos_power:
                cos_theta_j = args[0]
                result = torch.abs(cos_theta_j)
                for _ in range(cos_power - 1):
                    result = result * torch.abs(cos_theta_j)
                inv_rho_j = args[-1]
                for _ in range(rho_power):
                    result = result * inv_rho_j
                return result
            if rho_power:
                inv_rho_j = args[-1]
                result = inv_rho_j
                for _ in range(rho_power - 1):
                    result = result * inv_rho_j
                return result
            # cos_power == rho_power == 0: only reachable when do_nothing is
            # False, i.e. first_hit_attenuation alone forced compute_theta_j —
            # the attenuation term carries the whole weight here.
            return torch.ones_like(args[-1])

        self.model = model
        self.cameras = cameras
        self.device = device
        
        self.m_e = torch.tensor(
            511, dtype=torch.float, device=self.device
        )  # electron mass in EV

        self.inv_sqrt_2pi = torch.tensor(
            1.0 / np.sqrt(2.0 * np.pi),
            dtype=torch.float,
            device=self.device
        )
        self.inv_sqrt_2 = torch.tensor(
            1.0 / np.sqrt(2.0),
            dtype=torch.float,
            device=self.device
        )
        self.E_0 = E_0

        self.config_volume = config_volume
        self.line = Image(self.config_volume, device=self.device)

        # Constant-cone-width override (set in the "arm" branch below); None keeps
        # the per-event/per-voxel σ_arm kernel.
        self.fixed_arm_inv_sig = None

        if self.cone_thickness == "par":
            # `par` builds its cone width from the voxel size, so it uses neither the
            # per-event sigma_arm nor the K-component Doppler mixture, and it has no
            # angular acceptance band to truncate. Refuse the keys rather than
            # ignore them: a setting that is accepted and not applied misleads.
            if config_mlem.get("maximum_cone_thickness") is not None:
                raise ConfigError(
                    "lm_algo.maximum_cone_thickness has no meaning with "
                    "cone_thickness: par — that model's width comes from the voxel "
                    "size (width_factor / n_sigma) and it has no angular band to "
                    "truncate. Drop the key, or use cone_thickness: arm."
                )
            for _k in ("voxel_integration", "arm_sigma_scale"):
                if config_mlem.get(_k) is not None:
                    raise ConfigError(
                        f"lm_algo.{_k} is read only by cone_thickness: arm; with "
                        "par it would be accepted and never applied. Drop the key, "
                        "or use cone_thickness: arm."
                    )
            logger.warning(
                "cone_thickness: par uses a FIXED cone width from the voxel size "
                "(width_factor=%s, n_sigma=%s). The per-event sigma_arm and any "
                "Doppler mixture calibration are NOT used by this model.",
                config_mlem.get("width_factor"), config_mlem.get("n_sigma"),
            )
            self.sigma_beta = (
                self.line.voxel_size.norm2() * config_mlem["width_factor"] / 2
            )
            # Skip the Gaussian above n_sigma * Gaussian std
            self.limit_sigma = self.sigma_beta * config_mlem["n_sigma"]
            self.SM_line = self.SM_parallel_thickness
        elif self.cone_thickness == "arm":
            # Cone truncation, in rad, applied as a hard band |Δ| <= limit_arm around
            # beta. DEFAULT pi = NO truncation: the angular bounds are clamped to
            # [0, pi] below, so limit_arm >= pi makes the band the whole sphere.
            # A fixed truncation is unrelated to the kernel width: with the packaged
            # 511 keV K=4 calibration the widest component has sigma 18-38 deg, so
            # a 0.5 rad band discards 0.6-7.9 % of the kernel mass (beta-dependent)
            # and what it clips piles up on the FOV boundary.
            self.limit_arm = float(config_mlem.get("maximum_cone_thickness", pi))
            # >= pi: the mask is all-true, so building it is pure waste — a [batch,nx,ny,nz]
            # bool plus its float() copy (~330 MB and ~1.3 GB at batch 2000 on 81x81x25).
            # Dropping a multiply by exactly 1.0 is bit-identical.
            self.truncate_cone = self.limit_arm < pi

            # Voxel-volume integration of the ARM kernel. The exact matrix element
            # integrates the kernel over the voxel; the centre-point value under-
            # resolves any component narrower than the voxel footprint (the K4 core
            # sigma_1 ~ 0.2 deg is a 0.3-0.5 mm shell at 100 mm lever, 1/4 of a 2 mm
            # voxel), leaving the system matrix near-degenerate at grid-Nyquist modes
            # that ML then amplifies (alternating-voxel comb and on-axis rings on a
            # uniform cylinder simulated with exact vertex positions).
            # Parameter-free by geometry: |grad_x delta| = 1/rho exactly, and the
            # projection of a cube of side s on ANY direction has variance s^2/12, so
            # the voxel footprint in delta is a box of width s/rho; each Gaussian is
            # averaged over it analytically, G(D) -> [Phi((D+h)/sig)-Phi((D-h)/sig)]/2h
            # with h = s/(2 rho). Default False: the kernel is sampled at the voxel
            # centre.
            self.voxel_integration = bool(config_mlem.get("voxel_integration", False))
            if self.voxel_integration:
                vs = self.line.voxel_size
                s_eff = float(vs.x * vs.y * vs.z) ** (1.0 / 3.0)
                if max(vs.x, vs.y, vs.z) / min(vs.x, vs.y, vs.z) > 1.05:
                    logger.warning(
                        f"voxel_integration assumes ~cubic voxels; got "
                        f"({vs.x:.3f}, {vs.y:.3f}, {vs.z:.3f}) mm, using s_eff={s_eff:.3f}"
                    )
                self.half_voxel_side = torch.tensor(
                    0.5 * s_eff, dtype=torch.float, device=self.device
                )
                logger.info(
                    f"SM_arm: voxel-volume integration ON (erf box, s_eff={s_eff:.3f} mm)"
                )
            logger.info(
                f"SM_arm: cone truncation "
                + (f"|Delta| <= {self.limit_arm:.4f} rad "
                   f"({self.limit_arm * 180.0 / pi:.1f} deg)" if self.truncate_cone
                   else f"OFF (limit_arm = {self.limit_arm:.4f} rad >= pi)")
            )
            self.arm_sigma_scale_sq = float(config_mlem.get("arm_sigma_scale", 1.0)) ** 2
            # Diagnostic: optional constant cone width. When
            # `fixed_arm_sigma_deg > 0` the SM_arm kernel uses a single σ_arm for
            # every event/voxel, bypassing σ_θ² (per-voxel), σ_E² (per-event) and
            # the Doppler mixture. Because reco AND the crystal_lattice sensitivity
            # share this SM_line, the conical resolution becomes flat and matched
            # by construction. Default 0 -> None -> the normal kernel.
            #
            # `energy_kernel`. The energy noise is Gaussian in E, not in beta: the
            # "beta" branch (default) uses the residual |arccos(cos_delta_j) - beta|
            # with a per-event width
            # sigma_beta = |dbeta/dE|(E1_meas)*sigma_E, which linearises beta(E) at the
            # MEASURED energy. Where beta(E) curves (E1 >~ 200 keV, beta >~ 65 deg) that
            # is wrong twice: the mapped Gaussian is skewed, and the width is evaluated
            # at the wrong energy (errors-in-variables correlated with the noise sign).
            # The "espace" branch evaluates the residual EXACTLY in energy at the voxel,
            #   dE_j = E1_meas - E1(theta_j),  E1(theta) = E0 - E0/(1 + a*(1 - cos)),
            # and maps the angular widths (Doppler mixture + sigma_theta) with the LOCAL
            # Jacobian g_j = dE1/dbeta(theta_j) = E0*a*sin(theta)/D^2, D = 1+a*(1-cos):
            #   var_c(j) = sigma_E^2 + g_j^2 * (sigma_theta_j^2 + sigma_c^2).
            # First-order identical to "beta" where beta(E) is straight.
            # "espace" is experimental: on a uniform cylinder its bias at the true
            # activity was 4-8 times larger than with "beta", because the per-voxel
            # 1/sigma normalisation adds a smooth spatial factor and the Doppler
            # calibrations are fitted as angular densities.
            self.energy_kernel = str(config_mlem.get("energy_kernel", "beta"))
            if self.energy_kernel not in ("beta", "espace"):
                raise ConfigError(
                    f"energy_kernel {self.energy_kernel} not supported (beta|espace)")
            if self.energy_kernel == "espace" and self.voxel_integration:
                raise ConfigError("energy_kernel: espace not supported with voxel_integration")
            if self.energy_kernel == "espace":
                logger.info("SM_arm: EXACT E-space energy kernel (energy_kernel: espace)")

            fixed_deg = float(config_mlem.get("fixed_arm_sigma_deg", 0.0))
            if fixed_deg > 0.0:
                fixed_rad = fixed_deg * pi / 180.0
                self.fixed_arm_inv_sig = torch.tensor(
                    1.0 / fixed_rad, dtype=torch.float32, device=device
                )
                logger.info(
                    f"SM_arm: FIXED cone width sigma_arm = {fixed_deg}deg "
                    f"({fixed_rad:.5f} rad) -- bypassing sigma_theta/sigma_E/Doppler "
                    f"(diagnostic)"
                )
            device_type = torch.device(self.device).type
            if device_type == "cpu" and not _has_cpp_compiler():
                logger.warning(_NO_COMPILER_WARNING)
                self.SM_line = self.SM_arm
            else:
                self.SM_line = torch.compile(self.SM_arm, mode="max-autotune")
                # whether a GPU needs the compiler shows only when the kernel is built
                if device_type == "cuda" and not _has_cpp_compiler():
                    self.SM_line = _uncompiled_on_failure(self.SM_line, self.SM_arm)

        logger.info(f"Using algorithm {self.SM_line.__name__}")

        x, y, z = SM_Model.create_mesh_axes(
            [
                self.line.corner.x + (self.line.voxel_size.x / 2),
                self.line.corner.x
                + self.line.dim_mm.x
                - (self.line.voxel_size.x / 2),
            ],
            self.line.dim_in_voxels.x,
            [
                self.line.corner.y + (self.line.voxel_size.y / 2),
                self.line.corner.y
                + self.line.dim_mm.y
                - (self.line.voxel_size.y / 2),
            ],
            self.line.dim_in_voxels.y,
            [
                self.line.corner.z + (self.line.voxel_size.z / 2),
                self.line.corner.z
                + self.line.dim_mm.z
                - (self.line.voxel_size.z / 2),
            ],
            self.line.dim_in_voxels.z,
        )

        # Voxel-centre coordinates of the volume
        self.xx, self.yy, self.zz = np.meshgrid(x, y, z, sparse=True, indexing="ij")
        self.xx = torch.from_numpy(self.xx).to(dtype=torch.float32, device=self.device)
        self.yy = torch.from_numpy(self.yy).to(dtype=torch.float32, device=self.device)
        self.zz = torch.from_numpy(self.zz).to(dtype=torch.float32, device=self.device)

    def SM_arm(
        self, events: Events, indices: torch.Tensor
    ) -> torch.Tensor:

        beta             = events.beta[indices]               # [batch, 1, 1, 1]
        E0               = events.E0[indices]                 # [batch, 1, 1, 1]
        # Doppler-mixture + energy contributions, per event (rad²)
        sigma_energy_sq  = events.sigma_energy_sq[indices]    # [batch, 1, 1, 1]
        # K-component Doppler mixture: [batch, K, 1, 1, 1], indexed [:, c] like V1[:, 0].
        # K = 1 (no calibration) is a single Gaussian.
        mix_s_sq         = events.mix_s_sq[indices]
        mix_k            = events.mix_k[indices]
        # parallel_res / DOI_res are scalar per-detector resolutions stored as
        # 1-element tensors of shape [1, 1, 1, 1]; broadcast directly (no [indices]
        # indexing — that would be out-of-bounds for any batch_index >= 1).
        sigma_par        = events.parallel_res                # [1, 1, 1, 1]
        sigma_doi        = events.DOI_res                     # [1, 1, 1, 1]

        V1        = events.V1[indices]        # [batch, 3, 1, 1, 1]
        axis      = events.axis[indices]      # [batch, 3, 1, 1, 1]
        camera_Oz = events.camera_Oz[indices] # [batch, 3, 1, 1, 1]
        depth_z   = events.depth_z[indices]   # [batch, 1, 1, 1]

        dx = self.xx - V1[:,0]  # [batch, nx, 1, 1]
        dy = self.yy - V1[:,1]  # [batch, 1, ny, 1]
        dz = self.zz - V1[:,2]  # [batch, 1, 1, nz]

        rho_j_sq = torch.addcmul(torch.addcmul(dx * dx, dy, dy), dz, dz)
        inv_rho_j = torch.rsqrt(rho_j_sq) 

        delta_mag    = events.delta_mag[indices]        # [B,1,1,1]  = |delta| = |V2-V1|
        delta_dot_oz = events.delta_dot_oz[indices]     # [B,1,1,1]  = camera_Oz · delta

        cos_delta_j = torch.addcmul(
            torch.addcmul(axis[:,0] * dx, axis[:,1], dy),
            axis[:,2], dz
        ) * inv_rho_j
        cos_delta_j.clamp_(-1.0, 1.0)  # In-place clamp

        # ── sigma_theta: geometric angular uncertainty in detector LOCAL FRAME ──
        # First-order error propagation:
        #   r1_s = V1 - voxel = -(dx,dy,dz),  delta = V2 - V1,  |delta| = delta_mag
        #   sigma_par → detector plane x',y';  sigma_doi → DOI axis z' (camera_Oz)

        # z' (DOI) component of r1_s
        r1_s_dot_oz = -(camera_Oz[:,0] * dx + camera_Oz[:,1] * dy + camera_Oz[:,2] * dz)  # [B,nx,ny,nz]

        r1_s_mag     = rho_j_sq * inv_rho_j                  # |r1_s|
        delta_mag_sq = delta_mag * delta_mag                  # |delta|²
        delta_mag_cu = delta_mag_sq * delta_mag               # |delta|³
        r1_s_mag_cu  = rho_j_sq * r1_s_mag                   # |r1_s|³
        A            = delta_mag * r1_s_mag * cos_delta_j     # r1_s · delta
        sin_theta    = torch.sqrt((1.0 - cos_delta_j * cos_delta_j).clamp(min=1e-10))

        # |∇_{V1}θ|²  (V1 appears in both r1_s and delta → compound derivative)
        f1         = rho_j_sq * (delta_mag_sq + A)
        f2         = delta_mag_sq * (rho_j_sq + A)
        denom1_sq  = sin_theta * sin_theta * delta_mag_cu * delta_mag_cu * r1_s_mag_cu * r1_s_mag_cu
        num_r1_sq  = f1 * f1 * delta_mag_sq - 2.0 * A * f1 * f2 + f2 * f2 * rho_j_sq
        dr1_sq     = num_r1_sq / denom1_sq

        # |∇_{V2}θ|² = 1/|delta|²  (exact, voxel-independent)
        dr2_sq = 1.0 / delta_mag_sq

        # z' projections of both gradients
        num_r1_zp  = delta_dot_oz * f1 - r1_s_dot_oz * f2
        dr1_zp_sq  = num_r1_zp * num_r1_zp / denom1_sq
        denom2_sq  = sin_theta * sin_theta * delta_mag_cu * delta_mag_cu * r1_s_mag * r1_s_mag
        num_r2_zp  = r1_s_dot_oz * delta_mag_sq - delta_dot_oz * A
        dr2_zp_sq  = num_r2_zp * num_r2_zp / denom2_sq

        # sigma_par² for x',y' (= total - z'), sigma_doi² for z'.
        # Clamp ≥ 0: mathematically σ²≥0 (it's a squared-norm expansion), but on
        # voxels on the cone axis (cos_delta_j = ±1) the numerator `num_r1_sq`
        # suffers catastrophic cancellation in float32 and can go slightly
        # negative, producing NaN downstream via rsqrt(σ²<0).
        sigma_theta_sq = (
            sigma_par * sigma_par * (dr1_sq + dr2_sq)
            + (sigma_doi * sigma_doi - sigma_par * sigma_par) * (dr1_zp_sq + dr2_zp_sq)
        ).clamp_(min=0.0)

        # Build the mask from bounds on the cosine.
        # Clamp the ANGULAR bounds to [0, pi] BEFORE cos (not the cosine to [-1,1]):
        # arccos(cos_delta_j) lives in [0, pi] where cos is monotone. If beta-T<0 or
        # beta+T>pi, cos(beta±T).clamp(-1,1) is not monotone and the band would
        # wrongly exclude near-axis / far-side voxels that carry real Gaussian mass.
        # Clamping the angle first is exact for all beta/limit_arm, and costs only
        # operations on the small per-event [batch,1,1,1] beta tensor.
        # With limit_arm >= pi the band covers everything: skip it (see __init__).
        if self.truncate_cone:
            cos_lo = torch.cos((beta + self.limit_arm).clamp(max=pi))   # [batch,1,1,1] far-side bound
            cos_hi = torch.cos((beta - self.limit_arm).clamp(min=0.0))  # [batch,1,1,1] near-side bound
            inner_mask = (cos_delta_j >= cos_lo) & (cos_delta_j <= cos_hi)
        else:
            inner_mask = None

        delta_angle    = torch.abs(torch.arccos(cos_delta_j) - beta)
        if self.voxel_integration:
            # Box half-width of the voxel footprint in delta: h = s/(2 rho), from
            # |grad delta| = 1/rho (exact) and the direction-independent s^2/12
            # variance of a cube's projection. Each Gaussian component is averaged
            # analytically over [delta-h, delta+h]; for h << sigma the erf
            # difference reduces to the point value, so this only changes voxels
            # where the kernel is unresolved by the grid. For the voxel containing
            # V1 (rho -> 0) h diverges and the average correctly tends to 0.
            # Box average over width 2h: (1/2h) [Phi(+) - Phi(-)] with
            # Phi(x) = (1 + erf(x/sqrt(2)))/2, hence (erf(+) - erf(-)) / (4h).
            half_w   = self.half_voxel_side * inv_rho_j
            box_norm = torch.reciprocal(4.0 * half_w)
        else:
            dangle_sq = delta_angle * delta_angle
        if self.fixed_arm_inv_sig is not None:
            # Diagnostic: single constant cone width for every event/voxel.
            # Bypasses σ_θ² (per-voxel), σ_E² (per-event) and the Doppler mixture,
            # so the conical resolution is flat and identical in reco and sens.
            inv_s       = self.fixed_arm_inv_sig
            if self.voxel_integration:
                a           = inv_s * self.inv_sqrt_2
                line_values = (torch.erf((delta_angle + half_w) * a)
                               - torch.erf((delta_angle - half_w) * a)) * box_norm
            else:
                line_values = self.inv_sqrt_2pi * inv_s * torch.exp(-0.5 * dangle_sq * inv_s * inv_s)
        elif self.energy_kernel == "espace":
            # Exact E-space energy kernel (see __init__): residual in ENERGY at the
            # voxel angle, angular widths mapped by the local Jacobian g_j. Density
            # in keV; the per-event Jacobian of the observable cancels between the
            # reconstruction and the crystal_lattice sensitivity, which use the
            # same SM_line.
            Ee = events.Ee[indices]                          # [batch,1,1,1]
            alpha = E0 * torch.reciprocal(self.m_e)
            Dj = 1.0 + alpha * (1.0 - cos_delta_j)           # [batch,nx,ny,nz]
            E1_vox = E0 * (1.0 - torch.reciprocal(Dj))
            g_j = E0 * alpha * sin_theta * torch.reciprocal(Dj * Dj)   # keV/rad
            dE = Ee - E1_vox
            dE_sq = dE * dE
            g_sq = g_j * g_j
            # arm_sigma_scale multiplies the WHOLE kernel width, as in the beta
            # branch below, so that it means the same with both energy kernels.
            sigE_sq = float(events.sigma_E_keV) ** 2 * self.arm_sigma_scale_sq
            common_sq_E = sigE_sq + g_sq * sigma_theta_sq * self.arm_sigma_scale_sq
            line_values = None
            for c in range(mix_s_sq.shape[1]):
                inv_sig = torch.rsqrt(common_sq_E + g_sq * mix_s_sq[:, c] * self.arm_sigma_scale_sq)
                term = mix_k[:, c] * inv_sig * torch.exp(-0.5 * dE_sq * inv_sig * inv_sig)
                line_values = term if line_values is None else line_values + term
            line_values = self.inv_sqrt_2pi * line_values
        else:
            # σ² shared between ALL Doppler components: σ_θ² (voxel) + σ_β² (event).
            # This is what makes the mixture cheap AND exact: the voxel-dependent
            # part is computed once, and Gaussian ⊛ Gaussian = Gaussian, so each
            # component's total width is just common_sq + mix_s_c².
            # arm_sigma_scale_sq scales the overall ARM kernel width (1.0 = unchanged)
            common_sq      = (sigma_theta_sq + sigma_energy_sq) * self.arm_sigma_scale_sq
            # Unrolled at trace time (K is a static shape), so torch.compile sees a
            # straight-line sum of K terms, not a data-dependent loop.
            line_values    = None
            for c in range(mix_s_sq.shape[1]):
                inv_sig    = torch.rsqrt(common_sq + mix_s_sq[:, c] * self.arm_sigma_scale_sq)
                if self.voxel_integration:
                    a      = inv_sig * self.inv_sqrt_2
                    term   = mix_k[:, c] * (torch.erf((delta_angle + half_w) * a)
                                            - torch.erf((delta_angle - half_w) * a))
                else:
                    term   = mix_k[:, c] * inv_sig * torch.exp(-0.5 * dangle_sq * inv_sig * inv_sig)
                line_values = term if line_values is None else line_values + term
            line_values    = (line_values * box_norm if self.voxel_integration
                              else self.inv_sqrt_2pi * line_values)

        KN = torch.reciprocal(torch.addcmul(
            torch.ones_like(E0),
            E0 * torch.reciprocal(self.m_e),
            1.0 - cos_delta_j
        ))
        KN_sq = KN * KN
        KN = torch.addcmul(
            KN * (KN_sq + 1.0),
            KN_sq,
            cos_delta_j * cos_delta_j - 1.0
        )
        if self.compute_theta_j:
            cos_theta_j = -r1_s_dot_oz * inv_rho_j  # derived from r1_s_dot_oz, no extra dot product
            if self.first_hit_attenuation:
                attn = torch.exp(-self.mu_total * (depth_z / cos_theta_j.clamp(min=1e-6)))
                line_values *= self.model(cos_theta_j, inv_rho_j) * attn
            else:
                line_values *= self.model(cos_theta_j, inv_rho_j)
        elif not self.do_nothing:
            line_values *= self.model(inv_rho_j)

        if inner_mask is None:
            return line_values * KN
        return line_values * KN * inner_mask.float()

    def SM_parallel_thickness(
        self, events: Events, indices: torch.Tensor
    ) -> torch.Tensor:
        """Cone kernel of fixed spatial width (``cone_thickness: par``): a
        Gaussian in the distance of the voxel from the cone surface, cut at
        ``n_sigma`` widths."""

        beta = events.beta[indices]              # [batch, 1, 1, 1]
        E0 = events.E0[indices]                  # [batch, 1, 1, 1]
        V1 = events.V1[indices]  # [batch, 3, 1, 1, 1]
        axis = events.axis[indices]  # [batch, 3, 1, 1, 1]
        camera_Oz = events.camera_Oz[indices]  # [batch, 3, 1, 1, 1]
        depth_z = events.depth_z[indices]      # [batch, 1, 1, 1] — first-hit depth, mm

        dx = self.xx - V1[:,0]  # [batch, nx, 1, 1]
        dy = self.yy - V1[:,1]  # [batch, 1, ny, 1]
        dz = self.zz - V1[:,2]  # [batch, 1, 1, nz]

        rho_j_sq = torch.addcmul(torch.addcmul(dx * dx, dy, dy), dz, dz)
        inv_rho_j = torch.rsqrt(rho_j_sq) 

        cos_delta_j = torch.addcmul(
            torch.addcmul(axis[:,0] * dx, axis[:,1], dy), 
            axis[:,2], dz
        ) * inv_rho_j
        cos_delta_j.clamp_(-1.0, 1.0)  # In-place clamp

        line_values = torch.sqrt(rho_j_sq) * torch.abs(torch.sin(beta - torch.acos(cos_delta_j) ))
        inner_mask = line_values <= self.limit_sigma
  
        # Apply the Gaussian
        line_values = torch.exp(
            -(line_values * line_values) * 0.5 / (self.sigma_beta*self.sigma_beta)
        )

        KN = torch.reciprocal(torch.addcmul(
            torch.ones_like(E0),
            E0 * torch.reciprocal(self.m_e),
            1.0 - cos_delta_j
        ))
        KN_sq = KN * KN
        KN = torch.addcmul(
            KN * (KN_sq + 1.0),
            KN_sq,
            cos_delta_j * cos_delta_j - 1.0
        )

        if self.compute_theta_j:
            cos_theta_j = torch.addcmul(
                torch.addcmul(camera_Oz[:,0] * dx, camera_Oz[:,1], dy),
                camera_Oz[:,2], dz
            ) * inv_rho_j
            if self.first_hit_attenuation:
                # Same factor and the same clamp as SM_arm above.
                attn = torch.exp(-self.mu_total * (depth_z / cos_theta_j.clamp(min=1e-6)))
                line_values *= self.model(cos_theta_j, inv_rho_j) * attn
            else:
                line_values *= self.model(cos_theta_j, inv_rho_j)
        elif not self.do_nothing:
            line_values *= self.model(inv_rho_j)

        return line_values * KN * inner_mask.float()

    @staticmethod
    def create_mesh_axes(
        x_range: tuple,
        x_steps: int,
        y_range: tuple,
        y_steps: int,
        z_range: tuple,
        z_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Sample points along each volume dimension. use voxel size to center
        # the points on the voxels
        return (
            torch.linspace(*x_range, x_steps),
            torch.linspace(*y_range, y_steps),
            torch.linspace(*z_range, z_steps),
        )
