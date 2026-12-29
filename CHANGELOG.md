# Changelog

## 1.0.0 (unreleased)

First public release. The notes below compare it with the earlier private code of the MET
project. If you have not used that code, you can skip them and start from the
[README](README.md).

### Results that change

* **PET projector: parallelproj-core 3** instead of parallelproj 1.10. It treats the edge of the
  image grid and the lower end of a line of response differently; see
  [Projector version](docs/physics.md#projector-version) for the size of the effect and the
  margin to leave around the FOV mask. On a measured Na-22 point source (20 OSEM iterations,
  1 mm voxels) the two versions give the same FWHM (within 0.01 %), peak and total. Compute
  sensitivities made with parallelproj 1.x again.
* **Sinograms:** the radial coordinate `r` and the axial difference `dz` had the wrong sign
  where the transaxial angle `phi` equals pi. This concerns 163 840 crystal pairs (0.22 %),
  each in one of its two orders; with measured depths it happens only when the two depths are
  equal. Reconstructions are not concerned.
* **PET sensitivity:** when the depth of interaction is used (`use_doi`), the sensitivity now
  covers all pairs of depth bins by default (`--no-all-doi-bins` gives one depth).
* The attenuation coefficient of LYSO at 511 keV is 0.0820 per mm (older versions used 0.087).

### Commands

| Before | Now |
|---|---|
| `simulate.py`, `met-sim` | `metreco simulate` |
| `process_coincidences.py` | `metreco extract` |
| `compute_sensitivity.py`, `compute_randoms.py`, `reconstruct.py`, `build_sinogram.py` | `metreco pet sensitivity`, `randoms`, `reconstruct`, `sinogram` |
| `bench_geometry.py` | `metreco pet bench-geometry` |
| `coresi --sensitivity`, `coresi` | `metreco compton sensitivity`, `reconstruct` |
| `merge_compton_listmode.py` | `metreco compton merge` |
| `gen_compton_listmode.py`, `fit_doppler_mixture.py` | `metreco compton truth-listmode`, `fit-doppler` |
| `mip.py` | `metreco mip` |

The `--simulation` and `--display` options of `coresi` are gone (use `metreco mip` to look at an
image).

### Stricter than before: simulation and extraction

* `simulate` no longer overwrites: if raw singles or hits of a selected run exist, it stops;
  give `--skip-existing` or `--overwrite`. A ring whose heads overlap is refused.
* `extract` refuses an output directory that holds listmodes it will not write, and replaces
  the earlier listmodes of a raw file only when the new ones are complete.
* `extract` stops if the depths of a raw file fall outside the crystal: `scanner` must be the
  simulated ring.
* Extraction values are range-checked; fractions are between 0 and 1.
* An extraction without any event is an error.
* `extract --write-template` refuses an existing path.
* A warning is printed if the PET energy window does not contain 511 keV.
* The CX count printed is the number of events written.
* A `name` that is not text, `mip` options out of range and `--n-workers` below 1 are errors.
* NEMA ground truth: `lung_half_height_mm: 0` means the full height.

### Stricter than before: PET

* An unknown key, a wrong type or a value out of range is an error; so is an unknown `prior`.
* `output_dir` has no default. The files of a run are listed in `output_dir/.metreco_run`, and a
  rerun replaces those only; other files stay.
* A directory that holds files but no `.metreco_run` is refused, including the output of the
  earlier code: choose a new directory. The exception is a directory whose only file is the
  `config.yaml` given with `-c`. A file that is in the way of the run also stops it.
* `output_dir` must not be a symbolic link, contain the working directory or hold an input.
* `sinogram` refuses a listmode written by `bench-geometry correct`, and warns that it ignores
  other stored end points.
* `bench-geometry` refuses a listmode with missing datasets or with crystal numbers outside its
  two heads, and names the file; `correct` checks all files before it writes anything.
* `.h5` is appended to output names; a dot in a name is no longer taken as a suffix.
* `use_doi: false` with a listmode written by `bench-geometry correct` is an error.
* New warnings: events on crystal pairs that the sensitivity leaves out; a sensitivity computed
  with other `sens_*` settings than the config has; a listmode written for another scanner
  radius or number of crystals; stored end points that are ignored; keys that have no effect.
* Unreadable or wrong input files stop the command with one line that names the file.
* `randoms` reads every `*.root` file except `*_hits.root`, as `extract` does. This can change
  the acquisition time that it assumes.
* With `use_doi: false`, `--all-doi-bins` is ignored.
* `device: cuda:1` and `device: mps` are refused for PET.
* These are errors: no events; no line of response that crosses the image; an empty mask; a
  sensitivity that is zero in the whole field of view; a `sinogram` output equal to its input;
  an empty energy window or a negative value given to `randoms`.

### Stricter than before: Compton

* An unknown key gives a warning; in the `scanner` block it is an error.
* Missing keys, wrong types and values out of range are errors, reported before anything is
  computed or written, with one line that names the file and the key. A wrong input file is
  named too.
* Now refused: `lm_algo.algorithm` other than `osem` or `mlem` (it was only a label), `mlem`
  with more than one subset, an unknown `penalty`, a `forward_model` with only some of its
  keys, `proj_impl` other than `matmul` or `eager`, a negative `n_events`, more subsets than
  events, `tv: true` without `alpha_tv`.
* Also refused, because the sensitivity would be wrong: with several cameras, a mask that
  reaches beyond the last voxel centres and cameras that are not evenly spaced; for the
  `solid_angle` models, an image that is off centre in x or y or has voxels of different size
  in x and y.
* A sensitivity records more settings (mask, cameras and their material, source energy,
  projector settings, content of the selection efficiency file) and is refused if they differ.
  An existing sensitivity file is replaced only by one made in the same way.
* A run is resumed or repeated only if its settings, with the defaults filled in, and the
  contents of its list mode, calibration and sensitivity are the same. A rerun replaces only the
  images, the likelihood and the run record. A directory that holds files but no record is
  refused, and so is a repeat of a run recorded by the earlier code.
* `merge` refuses merged files among its inputs, and an output that is one of its inputs.

### Fixed: Compton

* TV denoising (`lm_algo.tv`) runs.
* Without a C++ compiler the projector runs uncompiled, with a warning.
* `--device cpu` works for the `solid_angle` sensitivities on a machine with a GPU.

### Other

* Python 3.12, 3.13 and 3.14 are tested.
* `metreco --version` prints the version.
* `constants.yaml` and the Doppler calibrations are part of the package.
* A ring can be given with a `scanner` block in Compton configs.
* cupy and pytomography are no longer needed.
