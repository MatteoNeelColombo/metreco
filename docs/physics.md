# Physics and models

Keys named here are described in [configuration](configuration.md).

## Scanner

Twelve heads in a ring. Each head has 2 x 2 submodules of 16 x 16 LYSO:Ce crystals of
1.53 x 1.53 x 20 mm on a 1.6 mm pitch (12288 crystals). The head centres are at 110 mm from
the axis, the entrance faces at 100 mm. The crystals are read with depth of interaction (DOI).

## Digitizer

`metreco extract` turns true singles into events.

1. Each single gets a Gaussian time error (`timing_resolution_ns`, FWHM).
2. Singles are sorted in time and split into bunches where two consecutive ones are more than
   `coincidence_window_ns` apart. A bunch may therefore be longer than the window.
3. Energy and depth of each single get a Gaussian error. A single that shares its head and
   submodule with another single of the bunch is in a cluster and uses
   `cluster_energy_sigma_keV` and `doi_fwhm_cluster_mm`; otherwise `sc_blur_law` and
   `doi_fwhm_sc_mm`.
4. Positions are the centre of the crystal face plus the measured depth along the head
   normal.

| `sc_blur_law` | Sigma at energy E |
|---|---|
| `fixed` | constant, `sc_energy_sigma_keV`, or the reference sigma if that is 0 |
| `inverse_square` | reference sigma * sqrt(511 / E) |
| `gate_inverse_square` | reference sigma * sqrt(E / 511) |

The reference sigma is `energy_resolution` * 511 / 2.3548.

| Singles in the bunch | Event |
|---|---|
| 2 in different heads | Single-crystal (SC) coincidence: head gap at least `min_sector_gap`, both energies in the photopeak window. |
| 2 in the same submodule | Compton (CX) candidate: the sum of the energies in the photopeak window. |
| 3, split 1 + 2 | Coincidence with inter-crystal (IC) scatter on one side. |
| 4, split 2 + 2 | Double IC coincidence. |

CX candidates are also searched in bunches of three or more singles; `cx_legacy_strict` leaves
these out, which biases the sensitivity towards the edge of the field of view. An IC pair is
reduced to one point (`ic_method`): the first interaction, chosen correctly with probability
`ic_accuracy` (`probabilistic`), or the energy-weighted centroid (`centroid`).

A CX event has the scatter vertex V1 and the absorption vertex V2, ordered correctly with
probability `cx_vertex_order_accuracy`. Both energies must exceed `min_energy_keV`, E1 must be
below the Compton edge 2 E^2 / (511 + 2 E), and pairs closer than 3.0 mm are not written.

## PET reconstruction

List-mode OSEM, or BSREM (two OSEM iterations, then relaxation 1/sqrt(iteration)), with the
Joseph projector of parallelproj. `multiray` averages several rays per line of response;
`psf_sigma_mm` is a Gaussian blur in image space, applied in forward and back projection.
`randoms_path` adds a randoms term to the forward projection.

The relative difference prior sums over the 26 neighbours, weighted by 1/distance:

$$R(x) = \sum_i \sum_{j \in N_i} w_{ij} \frac{(x_i - x_j)^2}{x_i + x_j + \gamma |x_i - x_j| + \delta}$$

The penalty applied is $\beta R / 2$. A beta taken from software that uses $\beta R$ (for
example STIR or SIRF) must be doubled. Voxels outside the mask count as neighbours of value 0.
With `prior_beta: 0`, beta is `prior_strength` times the mean sensitivity divided by the mean
prior gradient; the latter is averaged over the whole grid, so beta depends on the empty margin
around the mask.

With `multiray`, ray k joins grid point k of one crystal to grid point k of the other, each in
the frame of its own module: for opposite modules the rays cross in the transaxial plane at
mid-line, where only their axial offsets remain.

The randoms are added to the forward projection as given, while a sensitivity with all depth
bins and no DOI blur is weighted by the interaction probability of both crystals.

On a GPU two runs of the same reconstruction, PET or Compton, need not be bit-identical: in our
tests they differed by less than 1e-4, relative, in the voxels above 1/1000 of the peak.

### Sensitivity

Back projection of every crystal pair allowed by the sector gap (and by `outer_sipm_layers`,
`--sector-pair`). With DOI, every pair of depth bins is included, each end weighted by the
probability of interacting in its bin,

$$w = e^{-\mu z_{lo}/\cos\theta} - e^{-\mu z_{hi}/\cos\theta}$$

with $\mu$ = 0.0820 mm$^{-1}$ (LYSO at 511 keV), $\theta$ the angle to the crystal axis and
$\cos\theta$ limited to at least 0.1. `sens_doi_blur_fwhm_mm` folds the DOI resolution into
these weights, with the policies `drop` and `clip`; `truncate` of the extraction has no
counterpart.

### Projector version

The PET projector uses parallelproj-core 3. It differs from parallelproj 1.x in two places: it
does not sample a ray in the half voxel outside the image grid, and when a line of response ends
inside the grid it does not take the plane just before the lower end. metreco does not
compensate for this.

Voxels in the outermost layer of the grid can differ by up to 100 %. In a reconstruction,
low-intensity voxels inside the image change too when the FOV mask reaches the grid edge,
because OSEM starts from ones on the whole mask. To avoid that (checked on a small test case),
leave at least one voxel plus the radius of the PSF kernel (4 sigma) between the mask
(`fov_radius_mm`, `fov_half_height_mm`) and the edge of the grid (`fov_mm` / 2). The default
configuration (mask radius 80 mm, half grid 80 mm) does not have this margin. Recompute
sensitivity images made with parallelproj 1.x.

### Limits

No attenuation or scatter correction for the object. No correction for crystal efficiencies.

## Compton reconstruction

List-mode OSEM (derived from CORESI). For each event the measured energies give the
scattering angle

$$\cos\beta = 1 - \frac{m_e E_1}{E_0 (E_0 - E_1)}$$

and the source lies near a cone of half-angle $\beta$ around the axis V1 - V2.

### Kernel

For voxel $j$, at angle $\delta_j$ from the axis seen from V1, the system matrix element of
event $i$ is a sum of Gaussians in angle:

$$\sum_{c=1}^{K} \frac{k_c(\beta)}{\sqrt{2\pi}\, s_{c}} \exp\left(-\frac{(\delta_j - \beta)^2}{2 s_c^2}\right),
\qquad s_c^2 = a^2 \left(\sigma_{\theta,ij}^2 + \sigma_{\beta,i}^2 + \sigma_c(\beta)^2\right)$$

($a$ = `arm_sigma_scale`), multiplied by

* $\cos^{n}\theta_j / \rho_j^{m}$, with $\theta_j$ the angle to the camera normal and
  $\rho_j$ the distance from V1 (`forward_model`, default $n = 0$, $m = 2$);
* the Klein-Nishina factor $P (P^2 + 1) + P^2 (\cos^2\delta_j - 1)$, with
  $P = 1 / (1 + (E_0/m_e)(1 - \cos\delta_j))$;
* $e^{-\mu(E_0)\, d / \cos\theta_j}$ for the depth $d$ of V1 (`first_hit_attenuation`).

The default $1/\rho^2$ with attenuation follows from the projected area of a volume element
($\cos\theta/\rho^2$) times the interaction length ($1/\cos\theta$).

### Angular resolution

Energy term, with $f = E_0 / 511$ keV:

$$\sigma_\beta = \frac{E_0}{(E_0 - E_1)\sqrt{2 E_0 E_1 f - E_1^2 (1 + 2f)}}\, \sigma_E$$

Position term, first-order propagation of the vertex errors to the angle $\delta_j$, computed
for every event and voxel:

$$\sigma_\theta^2 = \sigma_{par}^2 \left(|\nabla_{V_1}\delta|^2 + |\nabla_{V_2}\delta|^2\right)
+ (\sigma_{DOI}^2 - \sigma_{par}^2)\left[(\partial_{V_1}\delta \cdot n)^2 + (\partial_{V_2}\delta \cdot n)^2\right]$$

with $n$ the camera normal (direction of depth). Defaults of `constants.yaml`:
$\sigma_{par}$ = 0.462 mm, $\sigma_{DOI}$ = 1.231 mm (2.9 mm FWHM). The extraction template blurs the depth
with 3.0 mm FWHM, a sigma of 1.274 mm (`resolutions.sigma_DOI_mm` sets the reconstruction
value). For the energy, `constants.yaml` has 10 keV at 511 keV, while the extraction template
applies 12 keV to cluster singles (`resolutions.sigma_E_keV` sets the reconstruction value).
The position formula is accurate for vertex distances of at least 2.5 mm and
$\beta$ up to 105 degrees; outside this range it can underestimate the width by up to 45%.

Doppler term: a mixture of K = 4 Gaussians from a calibration. $\log\sigma_c$ and $\log k_c$
are cubic polynomials in $\beta$ (degrees), the weights $k_c$ are normalised to 1, and $\beta$
is limited to the range of the calibration (with a warning).

The cut `max_ARM_sigma` uses $\sqrt{\sigma_\beta^2 + \sigma_\theta^2}$ at the origin of the coordinates; it does
not include the Doppler term.

Other choices:

| Setting | Model |
|---|---|
| `doppler_calib: single_gauss` | One Gaussian for Doppler broadening (Ribberfors), width set by `doppler_C_LSO`. |
| `energy_kernel: espace` | Residual and width expressed in energy. |
| `cone_thickness: par` | Gaussian in distance from the cone, sigma = `width_factor` x voxel diagonal / 2, cut at `n_sigma` sigmas. Needs `doppler_calib: single_gauss`. |

### Penalty and background

Each subset update applies `beta` divided by the number of subsets, while the data term is
scaled to all events: the effect of `beta` depends on `OSEM_n_subsets`. `penalty_relax` damps
the whole update, also without a penalty.

The `ml` estimate of the background starts practically at zero and grows by at most `max_ratio`
in each iteration, so it can stay negligible in a run of ordinary length: use `fraction`.

### Doppler calibrations

One calibration is valid for one source energy. Without `data.doppler_calib`, the one within
1.5 keV of `E0` is used; the 511 keV file with `e250` is used only when named by its path.
`d_min`, `E1_max` are the event cuts used in the fit; the reconstruction warns when the config
differs. For 364.49, 661.7, 909.15 and 1274.5 keV also set `resolutions.sigma_E_keV`
([configuration](configuration.md#resolutions)).

| File | E0 (keV) | d_min (mm) | E1_max (keV) | beta (degrees) |
|---|---|---|---|---|
| `doppler_mixture_k4_pipeline511_12mod.npz` (default at 511) | 511 | not recorded | not recorded | 25.0 - 115.0 |
| `doppler_mixture_k4_364_12mod_dmin10_e148.npz` | 364.49 | 10 | 147.95 | 39.0 - 87.6 |
| `doppler_mixture_k4_511_12mod_dmin10_e250.npz` | 511 | 10 | 250 | 26.9 - 87.6 |
| `doppler_mixture_k4_662_12mod_dmin10_e366.npz` | 661.7 | 10 | 366.34 | 20.5 - 87.6 |
| `doppler_mixture_k4_909_12mod_dmin10_e573.npz` | 909.15 | 10 | 573.01 | 14.7 - 87.6 |
| `doppler_mixture_k4_1274_12mod_dmin10_e898.npz` | 1274.5 | 10 | 898.43 | 10.4 - 87.6 |

For another energy make one with
[`metreco compton fit-doppler`](pipeline.md#doppler-calibration-for-a-new-source-energy). The fit
uses the true positions, because the reconstruction adds the position errors itself, and computes
the scattering angle with E1 + E2 of each event, not with `E0`.

### Sensitivity

| `sensitivity_model` | Model |
|---|---|
| `crystal_lattice` (default) | Sum of the reconstruction kernel over all vertex pairs of one submodule (crystal centres times `n_depth` depths) and over scattering angles in steps of `sub_E`, with the cuts `d_min`, `E1_min`, `E1_max` and `ring_min` of the data. The angular cut is separate: set `sensitivity.lm_max_arm_sigma` to the value of `data.max_ARM_sigma`. Deposits below `lm_min_e1_keV` are not counted: set it to the threshold of the extraction. Pairs are weighted by the second interaction (by default $\mu(E_2)/d^2$). The other submodules and heads follow by symmetry. |
| `solid_angle` | Analytic integral over the camera volume with Klein-Nishina second hit. |
| `solid_angle_maxim` | Geometric model of Maxim et al., Phys. Med. Biol. 61 (2016) 243, eq. 17. |

### Limits

* The sensitivity is rescaled to arbitrary units, so image values are not an activity.
* `crystal_lattice` supports only 12 heads of 2 x 2 submodules, or a single submodule. The
  [`scanner` block](configuration.md#scanner) refuses overlapping heads.
* No background (randoms, object scatter) is modelled unless `lm_algo.background` is enabled.
* Events whose angular width is not finite (at the Compton edge) are dropped.
