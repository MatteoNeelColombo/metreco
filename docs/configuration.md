# Configuration

Every step of the pipeline reads one YAML file. Lengths are in mm, energies in keV. Relative
paths are relative to the directory where the command is run.

| File | Command |
|---|---|
| [Simulation](#simulation) | `metreco simulate -c sim.yaml` |
| [Extraction](#extraction) | `metreco extract -c extraction.yaml` |
| [PET](#pet) | `metreco pet sensitivity`, `metreco pet reconstruct` |
| [Sinogram](#sinogram) | `metreco pet sinogram` |
| [Compton](#compton) | `metreco compton sensitivity`, `metreco compton reconstruct` |

Commented examples are in [`examples/`](../examples/). Command-line options override the config
file. Unknown keys and wrong values stop the command with a message; in a Compton config an
unknown key only gives a warning.

## Simulation

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `name` | str | - | required | Name of the simulation. Output goes to `data/raw/sim/{name}/`. |
| `source_type` | str | - | required | Source model, see below. |
| `source_kwargs` | map | - | `{}` | Parameters of the source model. |
| `n_runs` | int | - | 1 | Number of independent runs, one raw file each. |
| `activity_bq` | float | Bq | 1000000 | Activity of each source. For `nema` and `nema_topi`: total background activity. |
| `duration_s` | float | s | 1.0 | Duration of one run. |
| `n_threads` | int | - | 1 | GATE threads per run. |
| `n_parallel` | int | - | 1 | Runs executed at the same time. |
| `physics_list` | str | - | null | Geant4 physics list. null means `G4EmStandardPhysics_option4`. |
| `n_sectors` | int | - | 12 | Number of detector heads in the ring. |
| `scanner_radius_mm` | float | mm | 110.0 | Distance from the axis to the centre of a head. |
| `save_hits` | bool | - | false | Also write `*_hits.root` (needed for truth vertices). |
| `seed` | int | - | null | Random seed; the run number is added to it. null draws one, written to `{name}_{NN}_seed.txt`. |

Accepted and ignored: `energy_resolution`, `energy_window_keV`, `timing_resolution_ns`,
`coincidence_window_ns`, `doi_resolution_fwhm_mm`, `multiples_policy`, `save_raw_singles`.

Options: `--run-id`, `--n-parallel`, `--n-runs`, `--skip-existing`, `--overwrite`.

### Sources

`activity_bq` is per source unless stated. Positions are `[x, y, z]`.

| `source_type` | Emits | `source_kwargs` (default) |
|---|---|---|
| `point` | 511 keV pairs, back to back | `position_mm` (`[0,0,0]`). |
| `line` | 511 keV pairs, back to back | `positions_mm` (required list) |
| `cylinder` | 511 keV pairs, back to back | `radius_mm` (25), `half_height_mm` (20), `position_mm` |
| `nema` | 511 keV pairs, back to back | `bg_radius_mm` (80), `bg_half_height_mm` (24), `sphere_diameters_mm` (`[9,12,15,20,25,33]`), `sphere_orbit_radius_mm` (51), `sphere_ratio` (4), `lung_diameter_mm` (0), `lung_half_height_mm` (0: the full height; no other value than that of the background). No attenuating medium. |
| `nema_topi` | 511 keV pairs, back to back | `body_radius_mm` (15), `section_half_height_mm` (10), `cold_insert_diameter_mm` (8), `cold_insert_orbit_radius_mm` (7), `cold_ratio` (4), `rod_diameters_mm` (`[1,2,3,4,5]`), `rod_orbit_radius_mm` (8). No attenuating medium. |
| `sphere_line` | 511 keV pairs, back to back | `positions_mm`, `diameter_mm` (4) |
| `point_gamma` | single photons of `energy_keV` | `position_mm`, `energy_keV` (909). |
| `gamma_line` | single photons of `energy_keV` | `positions_mm`, `energy_keV` (661.7) |
| `sphere_na22` | Na-22 decay in a PMMA sphere (positron and 1274.5 keV photon) | `position_mm`, `core_radius_mm` (1), `capsule_thickness_mm` (2) |
| `sphere_na22_line` | as `sphere_na22` | `positions_mm`, `core_radius_mm`, `capsule_thickness_mm` |
| `sphere_zr89` | Zr-89 decay in a PMMA sphere (909 keV photon, positron in 23% of the decays) | `position_mm`, `core_radius_mm` (0.5), `capsule_thickness_mm` (2) |
| `sphere_zr89_line` | as `sphere_zr89` | `positions_mm`, `core_radius_mm`, `capsule_thickness_mm` |

## Extraction

All keys are required, except those in `advanced`. `metreco extract --write-template
extraction.yaml` writes a complete file with the values in the "Default" column. Fractions are
between 0 and 1: 0.12 means 12 %.

### Top level

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `name` | str | - | required | Name of the extraction. |
| `outputs` | list | - | `[pet, cx]` | What to write: PET coincidences, Compton (CX) events, or both. |
| `io` | map | - | required | Section below. |
| `scanner` | map | - | required | Section below. |
| `noise` | map | - | required | Section below. |
| `event` | map | - | required | Section below. |
| `policy` | map | - | required | Section below. |
| `advanced` | map | - | `{}` | Section below. Required, may be empty. |

### io

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `raw_dir` | path | - | required | Directory of raw `*.root` files (`*_hits.root` are skipped). |
| `pet_out` | path | - | required with `pet` | Output directory of the PET listmodes. |
| `cx_out` | path | - | required with `cx` | Output directory of the Compton listmodes. |

### scanner

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `n_sectors` | int | - | 12 | Number of detector heads (also called sectors). |
| `scanner_radius_mm` | float | mm | 110.0 | Distance from the axis to the centre of a head. |

### noise

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `energy_resolution` | float | fraction | 0.12 | Energy resolution, FWHM / E at 511 keV. |
| `sc_blur_law` | str | - | `fixed` | Energy dependence of the sigma of an isolated single: `fixed`, `inverse_square`, `gate_inverse_square`. See [physics](physics.md#digitizer). |
| `sc_energy_sigma_keV` | float | keV | 0 | Sigma of an isolated single, used only by `sc_blur_law: fixed`. 0: derived from `energy_resolution` (26.04 keV at 0.12). |
| `cluster_energy_sigma_keV` | float | keV | 12.0 | Sigma of a single that shares its submodule with another one of the same bunch. 0: no noise. |
| `timing_resolution_ns` | float | ns | 0.2 | Time resolution of a single, FWHM. |
| `doi_fwhm_sc_mm` | float | mm | 3.0 | DOI resolution of an isolated single, FWHM. |
| `doi_fwhm_cluster_mm` | float | mm | 3.0 | DOI resolution of a single in a cluster, FWHM. |
| `seed` | int | - | 42 | Random seed; the file index (sorted order) is added to it. |

### event

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `coincidence_window_ns` | float | ns | 1.5 | Singles closer than this in time belong to the same bunch. |
| `min_energy_keV` | float | keV | 50 | Minimum energy of a single used in an event. |
| `E_i_keV` | float | keV | 511 | Energy of the source photon. |
| `photopeak_halfwidth` | float | fraction | 0.15 | Energy window: `E_i_keV` times (1 -/+ this value). |
| `min_sector_gap` | int | sectors | 2 | Minimum circular distance between the heads of a PET coincidence. |
| `only_two_crystals_in_submodule` | bool | - | true | A CX event requires exactly two singles in its submodule. |

### policy

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `doi_out_of_crystal` | str | - | `drop` | Measured depth outside the crystal: `drop` (discard the bunch), `clip`, `truncate`. |
| `cx_vertex_order_accuracy` | float | fraction | 1.0 | Probability that the scatter vertex of a CX event is correctly identified. |
| `ic_method` | str | - | `probabilistic` | Inter-crystal scatter: `probabilistic`, `centroid`, `sc_only` (discard). |
| `ic_accuracy` | float | fraction | 0.65 | For `probabilistic`: probability of choosing the first interaction correctly. |
| `include_double_ic` | bool | - | true | Keep coincidences with inter-crystal scatter on both sides. |

### advanced

Optional keys.

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `cx_legacy_strict` | bool | - | false | Accept a CX event only if the bunch holds exactly two singles in the whole detector. |
| `cx_truth_vertices` | bool | - | false | Use the simulated true CX vertices instead of crystal positions. Needs `*_hits.root` (`save_hits`). |

The cuts on Compton events (`d_min`, `E1_max`) are in the [Compton config](#data).

Option: `--n-workers`.

## PET

### Data and volume

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `listmode_dir` | path | - | `""` | Directory of listmode `*.h5` files; all are read. Required by `reconstruct`. |
| `n_files` | int | - | 0 | Number of files to use; 0 means all. |
| `fov_mm` | [x,y,z] | mm | [160, 160, 52] | Size of the image. |
| `image_shape` | [nx,ny,nz] | voxels | [81, 81, 27] | Number of voxels. |
| `fov_radius_mm` | float | mm | 80.0 | Radius of the cylindrical mask. Leave a [margin](physics.md#projector-version) to the edge of the image. |
| `fov_half_height_mm` | float | mm | 0.0 | Axial half-height of the mask; 0 means no axial mask. |
| `output_dir` | path | - | required by `reconstruct` | [Output directory](pipeline.md#output-directory-of-a-reconstruction). |
| `save_every` | int | iterations | 1 | Save every n-th iteration; the last one is always saved. |
| `init_image_path` | path | - | `""` | Starting image; empty means uniform. |

### Algorithm

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `algorithm` | str | - | `osem` | `osem` or `bsrem`. |
| `n_iterations` | int | - | 3 | Number of iterations. |
| `n_subsets` | int | - | 12 | Ordered subsets. |
| `prior` | str | - | `""` | `relative_difference` or empty. Used by BSREM only. |
| `prior_strength` | float | - | 0.005 | Relative strength used to choose beta when `prior_beta` is 0. |
| `prior_beta` | float | - | 0.0 | Beta of the prior ([convention](physics.md#pet-reconstruction)). Set it to compare different grids. |
| `prior_gamma` | float | - | 2.0 | Edge preservation of the prior. |
| `prior_delta` | float | image units | 1e-5 | Stabiliser of the prior denominator. |

### Depth of interaction

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `use_doi` | bool | - | true | Use the measured depth of each event. |
| `n_doi_bins` | int | - | 5 | Depth bins of the sensitivity. |
| `interaction_depth_mm` | float | mm | 10.0 | Depth used when `use_doi` or `sens_all_doi_bins` is false. |
| `sens_all_doi_bins` | bool | - | true | Compute the sensitivity over all pairs of depth bins. false: a single depth. |
| `sens_doi_blur_fwhm_mm` | float | mm | 0.0 | DOI resolution folded into the sensitivity; 0 means off. |
| `sens_doi_blur_policy` | str | - | `drop` | `drop` or `clip`, like `policy.doi_out_of_crystal` of the extraction. |

### Geometry

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `n_sectors` | int | - | 12 | Number of detector heads (also called sectors). |
| `scanner_radius_mm` | float | mm | 110.0 | Distance from the axis to the centre of a head. |
| `crystals_per_sector_trans` | int | - | 32 | Crystals across a head. |
| `crystals_per_sector_axial` | int | - | 32 | Crystals along the axis in a head. |
| `crystals_per_sipm_trans` | int | - | 2 | Crystals read by one SiPM, across. |
| `crystals_per_sipm_axial` | int | - | 2 | Crystals read by one SiPM, axially. |
| `outer_sipm_layers` | int | SiPM rings | 0 | Rings of SiPMs at the edge of each submodule that are switched off. |
| `min_sector_gap` | int | sectors | 2 | Minimum circular distance between heads. `n_sectors // 2` keeps opposite heads only. |
| `max_sector_gap` | int | sectors | 0 | Maximum distance; 0 means no limit. Restricts the sensitivity only. |

### Physics, projector, computing

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `sensitivity_path` | path | - | required | Sensitivity image (`.h5` or `.npy`), or `uniform`. |
| `randoms_path` | path | - | `""` | File of `metreco pet randoms`, made for the same listmodes. |
| `psf_sigma_mm` | float | mm | 0.0 | Gaussian image-space resolution model; 0 means off. |
| `multiray` | bool | - | false | Trace several rays per line of response. |
| `multiray_n_per_side` | int | - | 2 | Rays per crystal side. |
| `multiray_spacing_mm` | float | mm | 0.0 | Spacing of the rays; 0 means crystal size / `multiray_n_per_side`. |
| `device` | str | - | `cuda` | `auto`, `cuda` or `cpu`, according to the [installed package](../README.md#installation). |
| `chunk_size` | int | events | 10000000 | Events per projector call; lower it if the GPU runs out of memory. |
| `n_splits` | int | - | 1 | No effect. |

### Extra keys

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `source_type` | str | - | - | Simulated source. `metreco pet reconstruct` then writes `ground_truth.h5`. Supported: `point`, `line`, `cylinder`, `nema`, `nema_topi`, `sphere_line`. |
| `source_kwargs` | map | - | - | As in the [simulation](#sources); an unknown one is an error. |
| `variants` | map | - | - | Named sets of keys that replace the top-level ones; select one with `--variant`. |

```yaml
n_subsets: 12
variants:
  bsrem:
    algorithm: bsrem
    prior: relative_difference
    output_dir: recons/bsrem
```

Options are listed in [pipeline](pipeline.md#3-pet).

## Sinogram

`metreco pet sinogram -c sinogram.yaml` histograms a listmode into `(r, phi, z, dz)`. The
scanner keys must describe the scanner of the listmode. Options are listed in
[pipeline](pipeline.md#sinogram).

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `listmode_path` | path | - | `""` | Input listmode file. |
| `output_path` | path | - | `""` | Output HDF5 file. |
| `n_r` | int | bins | 100 | Radial bins. |
| `r_min_mm` | float | mm | -40.0 | Lower radial edge. |
| `r_max_mm` | float | mm | 40.0 | Upper radial edge. |
| `n_phi` | int | bins | 64 | Angular bins over [0, pi). |
| `n_z` | int | bins | 16 | Axial midpoint bins. |
| `z_min_mm` | float | mm | -12.8 | Lower axial edge. |
| `z_max_mm` | float | mm | 12.8 | Upper axial edge. |
| `n_dz` | int | bins | 32 | Bins of the axial difference z2 - z1. |
| `dz_min_mm` | float | mm | -25.6 | Lower edge of dz. |
| `dz_max_mm` | float | mm | 25.6 | Upper edge of dz. |
| `use_doi` | bool | - | true | Use the measured depth. |
| `interaction_depth_mm` | float | mm | 10.0 | Depth used when `use_doi` is false. |
| `n_sectors` | int | - | 12 | Number of detector heads (also called sectors). |
| `scanner_radius_mm` | float | mm | 110.0 | Distance from the axis to the centre of a head. |
| `crystals_per_sector_trans` | int | - | 32 | Crystals across a head. |
| `crystals_per_sector_axial` | int | - | 32 | Crystals along the axis in a head. |
| `crystal_thickness_mm` | float | mm | 20.0 | Crystal length. |
| `crystal_pitch_trans_mm` | float | mm | 1.6 | Crystal pitch across. |
| `crystal_pitch_axial_mm` | float | mm | 1.6 | Crystal pitch along the axis. |

## Compton

### Top level

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `log_dir` | path | - | required | Directory of the log files. |
| `data` | map | - | required | Events. |
| `scanner` | map | - | - | Ring geometry. Give `scanner` or `cameras`, not both. |
| `cameras` | map | - | - | Explicit camera geometry. |
| `volume` | map | - | required | Image grid. |
| `sensitivity` | map | - | required by `compton sensitivity` | Sensitivity model. `reconstruct` uses it to check the sensitivity file. |
| `lm_algo` | map | - | required | Reconstruction. |
| `resolutions` | map | - | - | Overrides of the resolutions in `constants.yaml`. |

### data

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `file_name` | path | - | required | Compton listmode. |
| `data_type` | str | - | - | Not used. |
| `E0` | float | keV | required | Energy of the source photon. |
| `n_events` | int | events | required (or null) | Number of events used, after the `d_min`, `E1` and `ring_min` cuts; null means all. |
| `d_min` | float | mm | null | Minimum distance between the two vertices; null means off. Use at least 3 with listmodes of `metreco extract`. |
| `E1_max` | float | keV | null | Maximum energy of the scatter deposit. |
| `E1_min` | float | keV | null | Minimum energy of the scatter deposit. |
| `ring_min` | int | crystals | null | Minimum transverse distance between the two crystals. Needs `crystal_pitch_mm`. |
| `max_ARM_sigma` | float | rad | required by `reconstruct` | Discard events with a larger [angular uncertainty](physics.md#angular-resolution). 0 means no cut. |
| `n_best` | int | events | null | Keep the n events with the smallest uncertainty; replaces `max_ARM_sigma`. |
| `n_subsample` | int | events | null | Take the first n events after the cuts. |
| `doppler_calib` | str | - | by `E0` | Path of a Doppler calibration, or `single_gauss`. Absent: the [packaged one](physics.md#doppler-calibrations) for `E0`. |

### resolutions

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `sigma_E_keV` | float | keV | from `constants.yaml` | Energy sigma of a single. Required if `E0` has no entry there. |
| `sigma_DOI_mm` | float | mm | 1.231 | DOI sigma (2.9 mm FWHM). |
| `sigma_planar_mm` | float | mm | 0.462 | Transverse position sigma (pitch / sqrt(12)). |
| `doppler_C_LSO` | float | - | 0.02294 | Width of the electron momentum profile, used with `single_gauss`. |

`constants.yaml` is read from the directory of the config file if present, otherwise the
packaged one. It has the energy sigma for `E0` = 511, 600, 700, 800, 900, 909 and 1000 keV; for
any other `E0` set `resolutions.sigma_E_keV`.

### constants.yaml

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `energy_resolutions.energy_{E}.sigma_E` | float | keV | Energy sigma of a single at source energy E. |
| `spatial_resolutions.sigma_planar` | float | mm | Transverse position sigma. |
| `spatial_resolutions.sigma_DOI` | float | mm | DOI sigma. |
| `doppler_broadening.C_LSO` | float | - | Width of the electron momentum profile. |
| `materials.{name}` | map | - | Density (g/cm3) and NIST cross sections of each material. |

### scanner

Ring of identical heads like those of the MET prototype. `scanner: {}` is the MET ring. With
`n_sectors` other than 12 use a `solid_angle` sensitivity model.

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `n_sectors` | int | - | 12 | Number of heads. |
| `scanner_radius_mm` | float | mm | 110.0 | Distance from the axis to the centre of a head. |
| `crystal_length_mm` | float | mm | 20.0 | Crystal length. The entrance face is at radius minus half of it. |

### cameras

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `n_cameras` | int | - | required | Number of cameras. |
| `common_attributes` | map | - | required | Properties shared by all cameras (next table). |
| `position_N` (`position_0`, `position_1`, ...) | map | mm | required | One block per camera: `center` (entrance face), `Ox`, `Oy`, `Oz` (unit vectors; `Oz` points inwards). For a sensitivity the cameras must be evenly spaced around z; `crystal_lattice` also needs `position_0` on the +x axis. |

`common_attributes`:

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `material` | str | - | required | `LSO` or `LYSO`. |
| `size` | [x,y,z] | mm | required | Size of a head. |
| `frame_origin` | [x,y,z] | mm | required | Origin of the camera frame. |
| `crystal_pitch_mm` | float | mm | - | Needed by `crystal_lattice` and `ring_min`. |
| `n_crystals_per_submodule` | int | - | - | Crystals per submodule side. Needed by `crystal_lattice`. |
| `n_submodules_per_side` | int | - | 2 | Submodules per head side. |

### volume

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `volume_dimensions` | [x,y,z] | mm | required | Size of the image. |
| `n_voxels` | [nx,ny,nz] | voxels | required | Number of voxels. |
| `volume_centre` | [x,y,z] | mm | required | Centre of the image. For a sensitivity: x = y = 0 and equal voxel size in x and y; `crystal_lattice` also needs z = 0 and `n_voxels` equal in x and y. |
| `mask_radius_mm` | float | mm | null | Radius of the cylindrical mask; null means the inscribed circle minus half a voxel. |

### sensitivity

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `sensitivity_model` | str | - | `crystal_lattice` | `crystal_lattice`, `solid_angle`, `solid_angle_maxim`. |
| `save_dir` | path | - | required | Output directory. |
| `file_name` | str | - | required (or null) | Output file name; null means automatic. |
| `sub_E` | float | degrees | required for `crystal_lattice` | Step of the scattering angle. |
| `d_min` | float | mm | `data.d_min` | Cuts of the `crystal_lattice` sensitivity. |
| `E1_max` | float | keV | `data.E1_max` | |
| `ring_min` | int | crystals | `data.ring_min` | |
| `lm_min_e1_keV` | float | keV | `data.E1_min`, else 0 | Lower limit of the scatter deposit; `event.min_energy_keV` of the extraction. |
| `lm_max_arm_sigma` | float | rad | 0.0 | Set it to the value of `data.max_ARM_sigma`; 0 means no cut. |
| `doppler_calib` | str | - | `data.doppler_calib` | Doppler calibration. |
| `selection_eff` | path | - | null | `.npz` with a selection efficiency for `crystal_lattice`: `beta_range_deg` (two values), `c_logeff` (polynomial of the logarithm of the efficiency in the angle in degrees, highest power first), `cut_deg` (only logged). |
| `lattice` | map | - | see below | `crystal_lattice` sampling. |
| `second_hit` | map | - | see below | Weight of the second interaction. |
| `sub_N` | [3 int] | - | required (`solid_angle*`) | Sub-elements of a camera. |
| `include_attenuation` | bool | - | required (`solid_angle*`) | Include attenuation in the camera. |
| `cos_power` | int | - | 1 | `solid_angle_maxim` only. |
| `chunk_size` | int | - | 100000 | `solid_angle*` only: elements per batch. |

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `lattice.n_depth` | int | - | 10 | Depth points per crystal. |
| `lattice.cry_stride` | int | crystals | 1 | Use every n-th crystal. |
| `lattice.angles_per_chunk` | int | - | 6 | Angles per GPU batch. |
| `second_hit.enabled` | bool | - | true | Weight vertex pairs by the second interaction. |
| `second_hit.solid_angle_power` | float | - | 2 | Power of the inverse vertex distance. |
| `second_hit.path_attenuation` | bool | - | false | Attenuation along the path between the vertices. |
| `second_hit.photoelectric` | bool | - | false | Weight by the photoelectric cross section only. |

```yaml
sensitivity:
  sensitivity_model: crystal_lattice
  save_dir: sensitivity
  file_name: null
  sub_E: 2
  lattice: {n_depth: 10, cry_stride: 1, angles_per_chunk: 6}
  second_hit: {enabled: true, solid_angle_power: 2}
```

### lm_algo

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `first_iter` | int | - | required | First iteration. Above 0: resume from the image of the previous one. |
| `last_iter` | int | - | required | Last iteration, **included**: 0 to 20 is 21 iterations. Not below `first_iter`. |
| `save_every` | int | iterations | required | Save every n-th iteration. |
| `OSEM_n_subsets` | int | - | required | Ordered subsets (unless `OSEM_subset_schedule` is given). |
| `OSEM_subset_schedule` | list | - | - | `[[iteration, n_subsets], ...]`, with an entry at or before `first_iter`. |
| `batch_size` | int | events | required | Events per GPU batch. |
| `cone_thickness` | str | - | required | `arm` (Gaussian in angle) or `par` (fixed width in mm). |
| `use_sensitivity` | bool | - | required | Divide by the sensitivity. |
| `sensitivity_file` | path | - | required with `use_sensitivity` | `.h5`, `.npy`, `.pt` or `.raw`. |
| `save_dir` | path | - | required | Output directory. |
| `save_file` | str | - | null | Name of the run sub-directory; null means automatic. |
| `algorithm` | str | - | `osem` | `osem`, or `mlem` (1 subset). |
| `doppler_calib` | str | - | - | Label in the name of the run directory. The calibration is `data.doppler_calib`. |
| `gamma` | float | - | 1.0 | Damping of the OSEM step. |
| `forward_model` | map | - | 0, 2, true | `cos_power`, `rho_power`, `first_hit_attenuation` ([kernel](physics.md#kernel)). Give all three. |
| `model` | str | - | - | Deprecated preset: `cos0rho0`, `cos0rho2`, `cos1rho2`, `cos1rho3`, `cos0rho2attn`. Not together with `forward_model`. |
| `use_attenuation` | bool | - | true | Attenuation factor of `model`. |
| `maximum_cone_thickness` | float | rad | pi | Truncation of the cone (`arm` only). |
| `voxel_integration` | bool | - | false | Integrate the kernel over the voxel. |
| `arm_sigma_scale` | float | - | 1.0 | Scale factor of the angular sigma. |
| `energy_kernel` | str | - | `beta` | `beta` (residual in angle) or `espace` (residual in energy). |
| `fixed_arm_sigma_deg` | float | degrees | 0 | Above 0: one fixed angular sigma for all events. |
| `width_factor` | float | - | required (`par`) | Cone sigma = `width_factor` x voxel diagonal / 2. `par` also needs `data.doppler_calib: single_gauss`. |
| `n_sigma` | float | - | required (`par`) | Cut of the cone in sigmas. |
| `proj_impl` | str | - | `matmul` | Projector implementation: `matmul` or `eager`. |
| `penalty` | str | - | null | `quadratic` (`quad`, `fessler`) or `rdp` (`relative_difference`, `nuyts`); null means off. |
| `beta` | float | - | 0 | Strength of the [penalty](physics.md#penalty-and-background). |
| `penalty_gamma` | float | - | 2 | Edge preservation of `rdp`. |
| `penalty_epsilon` | float | - | 0 | Stabiliser of `rdp`. |
| `penalty_precond` | bool | - | true | Preconditioned penalty step. |
| `penalty_relax` | float | - | 0 | Relaxation: the step of iteration n is `gamma` / (1 + `penalty_relax` n). |
| `sieve_sigma_mm` | - | - | - | Not supported. |
| `tv` | bool | - | false | Total variation step. Needs `alpha_tv` above 0. |
| `alpha_tv` | float | - | 0.0 | Strength of the TV step. |
| `n_tv_iter` | int | - | 50 | Iterations of the TV step. |
| `background` | map | - | disabled | Additive background (next table). |

`background`:

| Key | Type | Unit | Default | Meaning |
|---|---|---|---|---|
| `enabled` | bool | - | false | Add a background term to the forward model. |
| `mode` | str | - | `fraction` | `fraction` (fixed share) or `ml` (estimated). [Use `fraction`](physics.md#penalty-and-background). |
| `fraction` | float | - | 0.05 | Background share in `fraction` mode. |
| `warmup_iters` | int | - | 10 | Iterations before the term is estimated. |
| `shape` | str | - | `const` | `const`, `kernel_peak`, `mix_k_wide`. |
| `S0` | float | - | required for `ml` | Scale of the background sensitivity. |
| `gamma_scale` | float | - | 1.0 | Scale of the update step. |
| `max_ratio` | float | - | 2.0 | Upper bound of the update ratio. |

Options are listed in [pipeline](pipeline.md#4-compton).
