# Pipeline

```
sim.yaml         metreco simulate             raw singles (*_raw_singles.root)
extraction.yaml  metreco extract              PET listmodes and Compton listmodes (*.h5)
pet.yaml         metreco pet sensitivity      sensitivity image
pet.yaml         metreco pet reconstruct      PET images
compton.yaml     metreco compton sensitivity  sensitivity image
compton.yaml     metreco compton reconstruct  Compton images
                 metreco mip volume.h5        maximum intensity projection (PNG)
```

Run `metreco <command> --help` for the options and `metreco --version` for the version. An error
in the configuration, the files or the installation is reported as `metreco: error: <message>`
with exit code 2; `--debug` shows the traceback. A simulation campaign with a failed run exits
with 1, Ctrl-C with 130.

On a GPU, two runs of the same reconstruction need not be bit-identical. In our tests on point
sources, repeated runs differed by less than 1e-4, relative, in the voxels above 1/1000 of the
peak.

## 1. Simulation

```
metreco simulate -c sim.yaml
```

GATE (OpenGATE) simulation of the ring and of one [source](configuration.md#sources). Needs the
`sim` extra. Output, in `data/raw/sim/{name}/`: one `_raw_singles.root`, `_stats.txt` and
`_seed.txt` per run, and `_hits.root` with `save_hits`. The files hold singles with true
energy, time and position: no detector resolution has been applied.

Nothing runs if raw singles or hits of a selected run already exist there: give
`--skip-existing` to run only the runs without raw singles, or `--overwrite` to replace them.
A ring whose heads overlap is refused.

## 2. Extraction

```
metreco extract -c extraction.yaml
```

Applies the detector response and sorts coincidences ([model](physics.md#digitizer)). Each raw
file gives `{name}.h5` in `io.pet_out` and `{name}_compton.h5` in `io.cx_out`
([formats](data_formats.md)). A copy of the config is written next to them.
`metreco extract --write-template extraction.yaml` writes a starting config, to a path that
does not exist yet. `--n-workers N` processes several files at the same time, with the same
result.

* An output directory that holds listmodes (`*.h5`) which this extraction does not write, of
  other raw files or of an output not in `outputs`, is refused.
* Only the outputs in `outputs` are replaced. The earlier listmodes of a raw file are replaced
  only when the new ones are complete: a raw file that fails keeps them. A raw file that
  succeeds keeps none of them, also for an output that now has no event. After an error the
  message names the raw files that were updated, if any.
* The `scanner` block must describe the simulated ring: the run stops if the depths of the
  interactions fall outside the crystal.
* No event in any raw file is an error.
* A warning is printed if PET listmodes are asked for and the energy window that follows from
  `event.E_i_keV` does not contain 511 keV.

The number of CX events printed is the number written; pairs of vertices closer than 3.0 mm
are counted apart and left out.

Several Compton files are joined with [`metreco compton merge`](#tools).

## 3. PET

```
metreco pet sensitivity -c pet.yaml -o sensitivity.h5
metreco pet reconstruct -c pet.yaml
```

The input of `reconstruct` is every `*.h5` file in `listmode_dir`, in the
[PET listmode format](data_formats.md#pet-listmode-hdf5); `extract` writes such files into
`io.pet_out`. Start the config from [`examples/pet_osem.yaml`](../examples/pet_osem.yaml).

Set `sensitivity_path` to the file written by the first command (`.h5` is appended to a name
that does not end with it). It depends on the geometry, the image grid and the DOI settings,
not on the data, and can be reused. All [keys](configuration.md#pet) are in one config. An
option of `sensitivity` that is not given is taken from it, except `--chunk-size` and
`--sector-pair`, which the config does not set. The `--multiray` options, and
`--interaction-depth` with `use_doi: false`, change settings that `reconstruct` compares: set
the same value in the config, or it refuses the sensitivity.

| `pet sensitivity` option | Meaning |
|---|---|
| `-c`, `-o` | Config and output file (required). |
| `--variant` | Entry of `variants` to apply. |
| `--all-doi-bins` / `--no-all-doi-bins` | All pairs of depth bins, or one depth (`sens_all_doi_bins`). |
| `--doi-blur-fwhm`, `--doi-blur-policy` | `sens_doi_blur_fwhm_mm`, `sens_doi_blur_policy`. |
| `--multiray`, `--multiray-spacing`, `--multiray-n` | `multiray`, `multiray_spacing_mm`, `multiray_n_per_side`. |
| `--interaction-depth` | `interaction_depth_mm`. |
| `--chunk-size` | Lines of response per projector call (default 1000000). |
| `--sector-pair S1,S2` | Restrict to this pair of heads; repeatable. |

| `pet reconstruct` option | Meaning |
|---|---|
| `-c` | Config (required). |
| `--variant` | Entry of `variants` to apply. |
| `--allow-sens-mismatch` | Go on with a sensitivity made for other settings, with a warning. The number of voxels must still match. |

A sensitivity records its settings. The reconstruction stops if its number of voxels differs
from `image_shape`, or if the recorded geometry, sector gaps, switched-off rings, DOI settings,
image grid, masks, PSF or multi-ray settings differ from the config. It only warns if the file
was restricted with `--sector-pair`, if the `sens_*` settings differ, if the file records no
settings, or if it was made with parallelproj 1.x or an unrecorded version (compute it again).

### Output directory of a reconstruction

`output_dir` is required. It receives `{osem|bsrem}_itNN_{n}ss.h5`, `config.yaml`, `variant.txt`
(with `--variant`), a link `sensitivity.h5` to the sensitivity, and `ground_truth.h5` when
`source_type` is set. BSREM also writes its two warm-up iterations,
`osem_warmup_itNN_{n}ss.h5`: the second is always saved, the first according to `save_every`.
The file `.metreco_run` lists the files that the run writes.

| `output_dir` | What happens |
|---|---|
| New or empty | The run is written. |
| Holds only the file given with `-c`, as `config.yaml` | The run is written around it. |
| Holds `.metreco_run` | The files listed there are removed and the new run is written. All other files stay. |
| Holds other files and no `.metreco_run` | The run stops. Choose a new directory. |

A file that the run would write but that is not on the list is in the way: the run stops before
anything is removed. A file that you put under a listed name is replaced.

The `config.yaml` of a run can be given to `-c` to repeat it. It is the whole config file, so
for a variant run give `--variant` again (the name is in `variant.txt`): without it the base
settings run, into the base `output_dir`, and can replace the run there. Once used with `-c`,
the file counts as yours: it is not listed or removed, and a later run of another config into
that directory stops.

The run also stops if `output_dir` is a symbolic link, contains the working directory or holds
an input. An `init_image_path` inside it is first copied next to it, as `.{name}_init.h5` (a
number is added if that name is taken).

### Randoms

```
metreco pet randoms --raw-dir DIR --listmode-dir DIR -o randoms.npy --duration S
```

Writes the expected number of random coincidences of every event, for `randoms_path`. The
singles rates are counted on the raw files; the MET ring is assumed.

| Option | Default | Meaning |
|---|---|---|
| `--raw-dir` | required | Raw `*.root` files, read as by `extract`. |
| `--listmode-dir` | required | Listmodes to which the values belong. |
| `-o` | required | Output; `.npy` is appended if missing. |
| `--duration` | required | Acquisition time of one run (s). |
| `--window` | 1.5 | Coincidence window (ns). |
| `--scale` | 2.0 | Factor k in k * window * S_i * S_j * T. |
| `--energy-window MIN MAX` | 434.35 587.65 | Photopeak window (keV). |
| `--energy-resolution` | 0.12 | FWHM fraction at 511 keV. |
| `--sc-blur-law`, `--sc-energy-sigma` | `fixed`, 0 | As `noise.sc_blur_law` and `sc_energy_sigma_keV` of the extraction. |
| `--seed` | random | Seed of the energy blur. |

Use the energy settings of the extraction that made the listmodes. To reconstruct with a
randoms file, leave `n_files` at 0, or make the file from a directory with the same listmodes.

### Sinogram

```
metreco pet sinogram -c sinogram.yaml [-i listmode.h5] [-o sinogram.h5] [--no-doi]
```

Histograms one listmode into a [sinogram](configuration.md#sinogram). `-i` and `-o` replace
`listmode_path` and `output_path`, `--no-doi` sets `use_doi` false. It places events by
crystal and depth, not by stored [end points](data_formats.md). A listmode written by
`bench-geometry correct` is therefore refused; for other listmodes with stored end points a
warning says that they are ignored. Crystal numbers must lie within the scanner of the config.

The geometry correction of [bench data](real_data.md) is `metreco pet bench-geometry`.

## 4. Compton

```
metreco compton sensitivity -c compton.yaml
metreco compton reconstruct -c compton.yaml
```

`data.file_name` is one file: join several runs first with `metreco compton merge`
(see [below](#tools)). Set `lm_algo.sensitivity_file` to the file written by the first command,
`sensitivity.save_dir`/`file_name`.

The configuration (required keys, types, ranges) is checked before anything is computed or
written; a wrong input file stops the command with one line that names it.

| Option | Commands | Meaning |
|---|---|---|
| `--device auto\|cuda\|mps\|cpu` | both | `auto` (default): NVIDIA GPU, else Apple GPU, else CPU. A requested device that is missing is an error. |
| `-v` | all `compton` commands | Log debug messages. |
| `--allow-sens-mismatch` | `reconstruct` | Use a sensitivity made with other physics or geometry, with a warning. The number of voxels must still match. |

On a CPU the projector is compiled at run time, which needs a C++ compiler (`g++`, or set
`CXX`). Without one it runs uncompiled, with a warning: many times slower, same results within
rounding. A GPU run whose projector cannot be built for lack of a compiler does the same.
Messages also go to a file in `log_dir`.

### Sensitivity file

The file records, in its HDF5 group `provenance`, what it was made from: the model and its
sampling, the cuts, the forward model, the resolutions, the Doppler calibration and selection
efficiency (name and content), the image grid and mask, the cameras with their material, the
source energy and the projector settings.

* `sensitivity` replaces an existing file only if all of this is unchanged. Otherwise it stops
  before computing: choose another `sensitivity.file_name` or remove the file.
* `reconstruct` compares the record with its configuration and stops if they differ
  (`--allow-sens-mismatch` turns this into a warning). It only warns if the configuration has
  no `sensitivity` block, if the file has no record (`.npy`, `.pt` and `.raw` files never
  have one), or if a record lacks some of the newer entries.

### Output directory

Images are written to `{lm_algo.save_dir}/{listmode name}/{run}/iter.N.h5`, with
`run_config.yaml` and `osem_likelihood.npy`. `{run}` is `lm_algo.save_file`, or a name built
from the settings. `run_config.yaml` records the settings with their defaults, the cameras,
the resolutions, and the list mode, calibration and sensitivity that were read. The list mode
is identified by its name, number of events and first and last 100 events, calibration and
sensitivity by their content: all three may be moved to another folder. Log files do not count
as contents of the directory.

| Directory and `first_iter` | What happens |
|---|---|
| Empty or absent, `first_iter: 0` | New run. |
| Holds a run that matches in everything, `first_iter: 0` | `iter.*.h5`, `osem_likelihood.npy` and `run_config.yaml` are replaced. Other files stay. |
| Holds a run that differs, also in `last_iter` or `save_every`, `first_iter: 0` | The run stops: choose another `lm_algo.save_file` or delete the directory. |
| Holds a run, `first_iter` above 0 | Continues from `iter.{first_iter-1}.h5`, which must have been saved. Everything must match except `first_iter`, `last_iter` and `save_every`. |
| Holds files but no `run_config.yaml` | `first_iter: 0` stops. A resume continues with a warning, as nothing can be checked. |
| Holds a record that lacks the cameras or the inputs | It cannot be checked: `first_iter: 0` stops, a resume continues with a warning. |

A resume from an empty or absent directory is an error.

### Tools

```
metreco compton merge INPUT_DIR -o compton.h5 [--n-max N]
```

joins the `*_compton.h5` files of a directory, in the order of their names (`--n-max`: first N
events only). It refuses an input that is itself the result of a merge, and an output that is
one of the inputs or that the next merge would read as an input.

A new source energy needs a [Doppler calibration](physics.md#doppler-calibrations), made in two
steps from a simulation with `save_hits`:

```
metreco compton truth-listmode HITS_DIR -o DIR --tag TAG --companion
metreco compton fit-doppler DIR/compton_truth_TAG.h5 DIR/companion_TAG.npz -o calibration.npz
```

The fit uses the file with the true positions, because the reconstruction adds the position
errors itself. `truth-listmode` builds `compton_{variant}_{tag}.h5` from the true interactions of `*_hits.root`
files, with `--companion` also the table `companion_{tag}.npz`. Set the options to the source:

| `truth-listmode` option | Default | Meaning |
|---|---|---|
| `--variant truth\|snap\|snap_doi` | all three | True positions; crystal centres with true depth; crystal centres with blurred depth. Repeatable. |
| `--companion` | off | Write the truth table, needed by `fit-doppler`. |
| `--energy-blur-keV` | 0 | Sigma of an error on E1; adds a file `..._eblur{sigma}_...` per variant. |
| `--doi-fwhm-mm` | 3.0 | Depth blur of `snap_doi`. |
| `--min-energy-keV` | 50 | Smallest deposit. |
| `--e-source-keV` | 511 | Source energy. |
| `--photopeak-frac` | 0.15 | Half-width of the window on E1 + E2, as a fraction of the source energy. |
| `--seed` | 20260823 | Random seed. |
| `--n-workers` | 20 | Worker processes. |
| `--n-runs` | all | Use the first N files only. |
| `--n-sectors`, `--scanner-radius-mm` | 12, 110 | Geometry of the simulation. |

| `fit-doppler` option | Default | Meaning |
|---|---|---|
| `--K` | 4 | Number of Gaussians. |
| `--poly-degree` | 3 | Degree of the polynomials in beta. |
| `--d-min` | 0 | mm; use `data.d_min` of the reconstruction. |
| `--e1-max` | none | keV; use `data.E1_max`. |
| `--e1-min` | 50 | keV; lower energy threshold of the listmode. |
| `--beta-range-deg LOW HIGH` | from `--e1-min`, `--e1-max` | Range of the fit. |
| `--e-source-keV` | 511 | Source energy of the listmode. |
| `--n-bins` | 16 | Bins in beta; bins with fewer than 5000 events are skipped. |
| `--max-events` | 8000000 | Above this number a random subsample is fitted. |
| `--em-iter` | 400 | Largest number of EM iterations per bin. |
| `--seed` | 20260823 | Random seed. |

## 5. Images

Images are HDF5 files ([format](data_formats.md#images)).

```
metreco mip volume.h5 [-o picture.png] [--rotating] [--device cpu]
```

Writes the axial, coronal and sagittal maximum intensity projections, by default to
`mip_<name>.png` next to the volume. Several volumes are stacked for comparison. `--rotating`
adds a rotating GIF, computed on the GPU when there is one (`--device cpu` forces the CPU).
