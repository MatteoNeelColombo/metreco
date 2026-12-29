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

Config keys are in [configuration](configuration.md), example configs in
[`examples/`](../examples/). `metreco <command> --help` lists the options; `--debug` shows the
traceback of an error.

## 1. Simulation

```
metreco simulate -c sim.yaml
```

Needs the `sim` extra. Writes to `data/raw/sim/{name}/`, for each run:

| File | Content |
|---|---|
| `*_raw_singles.root` | Singles with true energy, time and position. |
| `*_hits.root` | Hits, with `save_hits: true`. |
| `*_stats.txt`, `*_seed.txt` | GATE statistics, random seed. |

If outputs already exist, give `--skip-existing` to run only the missing runs, or `--overwrite`.

## 2. Extraction

```
metreco extract --write-template extraction.yaml
metreco extract -c extraction.yaml
```

The first command writes a starting config. The second applies the detector response, sorts
the [events](physics.md#digitizer) and writes, for each raw file, `{name}.h5` in `io.pet_out`
and `{name}_compton.h5` in `io.cx_out`.

* The `scanner` block must describe the simulated ring.
* Use a separate output directory for each set of raw files.
* `--n-workers N` processes several files at the same time.

Join the Compton files of several runs before the reconstruction:

```
metreco compton merge INPUT_DIR -o compton.h5 [--n-max N]
```

`--n-max` keeps the first N events. Write the output outside `INPUT_DIR`.

## 3. PET

```
metreco pet sensitivity -c pet.yaml -o sensitivity.h5
metreco pet reconstruct -c pet.yaml
```

1. Set `listmode_dir` to the directory of the listmodes (`io.pet_out`). All `*.h5` files in it
   are read.
2. Compute the sensitivity and set `sensitivity_path` to its file. It can be reused for other
   data. Compute it again after a change of geometry, image grid, mask, DOI, PSF or multi-ray
   settings.
3. Set `output_dir` and reconstruct.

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
| `--allow-sens-mismatch` | Accept a sensitivity made with other settings. |

### Output directory of a reconstruction

| File | Content |
|---|---|
| `osem_itNN_{n}ss.h5`, `bsrem_itNN_{n}ss.h5` | Images. |
| `osem_warmup_itNN_{n}ss.h5` | The two OSEM iterations that start BSREM. |
| `config.yaml`, `variant.txt` | Config of the run, and its variant. Give both back to repeat the run. |
| `sensitivity.h5` | Link to the sensitivity. |
| `ground_truth.h5` | True image, with `source_type`. |

A new run in the same `output_dir` replaces the files of the earlier run and leaves all others.
A directory with files that are not from a run is refused.

### Randoms

```
metreco pet randoms --raw-dir DIR --listmode-dir DIR -o randoms.npy --duration S
```

Writes the expected randoms of every event, for `randoms_path`. Use the energy settings of the
extraction, and reconstruct the same listmodes with `n_files: 0`.

| Option | Default | Meaning |
|---|---|---|
| `--raw-dir` | required | Raw `*.root` files. |
| `--listmode-dir` | required | Listmodes made from them. |
| `-o` | required | Output `.npy`. |
| `--duration` | required | Acquisition time of one run (s). |
| `--window` | 1.5 | Coincidence window (ns). |
| `--scale` | 2.0 | Factor k in k * window * S_i * S_j * T. |
| `--energy-window MIN MAX` | 434.35 587.65 | Photopeak window (keV). |
| `--energy-resolution` | 0.12 | FWHM fraction at 511 keV. |
| `--sc-blur-law`, `--sc-energy-sigma` | `fixed`, 0 | As `noise.sc_blur_law` and `sc_energy_sigma_keV` of the extraction. |
| `--seed` | random | Seed of the energy blur. |

### Sinogram

```
metreco pet sinogram -c sinogram.yaml [-i listmode.h5] [-o sinogram.h5] [--no-doi]
```

Histograms one listmode into a [sinogram](configuration.md#sinogram). `-i`, `-o` and `--no-doi`
replace `listmode_path`, `output_path` and `use_doi`. Listmodes written by
`bench-geometry correct` are not supported.

### Bench data

See [real data](real_data.md).

## 4. Compton

```
metreco compton sensitivity -c compton.yaml
metreco compton reconstruct -c compton.yaml
```

1. Set `data.file_name` to the listmode.
2. Compute the sensitivity. It is written to `sensitivity.save_dir`/`file_name`: set
   `lm_algo.sensitivity_file` to that path. Compute it again, under another name, after a change
   of cuts, physics, geometry or image grid.
3. Reconstruct.

| Option | Commands | Meaning |
|---|---|---|
| `--device auto\|cuda\|mps\|cpu` | both | Default `auto`: NVIDIA GPU, else Apple GPU, else CPU. |
| `-v` | all `compton` commands | Debug messages. |
| `--allow-sens-mismatch` | `reconstruct` | Accept a sensitivity made with other settings. |

On a CPU install a C++ compiler (`g++`): without one the reconstruction is much slower.

### Output of a Compton reconstruction

Images are written to `{lm_algo.save_dir}/{listmode name}/{run}/iter.N.h5`, with
`run_config.yaml` and `osem_likelihood.npy`. `{run}` is `lm_algo.save_file`, or a name built
from the settings.

* Same settings: the images are replaced.
* Other settings: choose another `lm_algo.save_file`.
* To continue a run, set `first_iter` to the last saved iteration plus one and raise
  `last_iter`.

### Doppler calibration for a new source energy

Simulate the source with `save_hits: true`, then:

```
metreco compton truth-listmode HITS_DIR -o DIR --tag TAG --companion
metreco compton fit-doppler DIR/compton_truth_TAG.h5 DIR/companion_TAG.npz -o calibration.npz
```

Set `data.doppler_calib` to the result, and `resolutions.sigma_E_keV`. The energies below must be those of the source.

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

```
metreco mip volume.h5 [-o picture.png] [--rotating] [--device cpu]
```

Writes the axial, coronal and sagittal maximum intensity projections, by default to
`mip_<name>.png` next to the volume. Several volumes are stacked for comparison. `--rotating`
adds a rotating GIF.
