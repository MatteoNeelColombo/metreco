# PET reconstruction of bench data

The bench has two heads facing each other, one of which can swing on an arm, and a source on a
rotating plate. The listmodes come from `listmode_pet_generator` of the `moduleanalysis`
repository (CERN GitLab, access required).

## 1. Listmodes

Run `listmode_pet_generator` once per position. Name the files `arm_A_plate_P.h5`, or
`plate_P.h5` for arm 180, with the angles in degrees (multiples of 30). All acquisitions must
last equally long.

## 2. Geometry correction

Find the plate axis and the sense of rotation:

```
metreco pet bench-geometry locate LISTMODE_DIR
```

It prints them with the next command to run. The source must not sit on the plate axis. The axis
found with one source can be used for other acquisitions on the same bench.

Then correct the events and compute the sensitivity:

```
metreco pet bench-geometry correct LISTMODE_DIR --C X Y --s 1 \
    --out-dir corrected --sens-out sensitivity.h5
```

| `locate` option | Default | Meaning |
|---|---|---|
| `--min-events` | 2000 | Files with fewer events are not fitted. |
| `--doi-bins` | 10 | Depth bins. |

| `correct` option | Default | Meaning |
|---|---|---|
| `--C X Y` | required | Plate axis (mm), from `locate`. |
| `--s` | required | `1` or `-1`, sense of rotation, from `locate`. |
| `--out-dir` | required | Directory of `corrected.h5`; keep nothing else there. |
| `--sens-out` | required | Sensitivity file, outside `--out-dir`. |
| `--arms` | 180 | Arm angles to use. |
| `--arm-true NOMINAL=TRUE` | none | Angle that the moving head really reached, for example `150=151.0`. |
| `--Ca X Y` | 0 0 | Pivot of the arm (mm). Use either this or `--arm-true`. |
| `--sa` | 1 | `-1`: the arm turns the opposite way (not verified on data). |
| `--image-shape`, `--fov-mm` | 120 120 51 | Grid of the sensitivity. |
| `--fov-radius`, `--fov-half-height` | 30, 10 | Mask of the sensitivity (mm); half height 0 means none. |
| `--psf` | 1.0 | Image-space PSF sigma (mm). |
| `--outer` | 1 | Switched-off rings of SiPMs at the submodule edges. |
| `--doi-bins` | 10 | Depth bins. |
| `--fixed-depth` | off | Ignore the DOI: every end point at this depth (mm). |
| `--device` | `cuda` | `auto`, `cuda` or `cpu`. |

## 3. Reconstruction

```
metreco pet reconstruct -c pet_real_data.yaml
```

Start from [`examples/pet_real_data.yaml`](../examples/pet_real_data.yaml). Set `listmode_dir`
to `--out-dir` and `sensitivity_path` to `--sens-out`.

**These keys must equal the options given to `correct`: a difference is not detected.**

| Key | `correct` option | Default of `correct` |
|---|---|---|
| `image_shape` | `--image-shape` | [120, 120, 51] |
| `fov_mm` | `--fov-mm` | [120, 120, 51] |
| `fov_radius_mm` | `--fov-radius` | 30 |
| `fov_half_height_mm` | `--fov-half-height` | 10 |
| `psf_sigma_mm` | `--psf` | 1.0 |
| `outer_sipm_layers` | `--outer` | 1 |
| `n_doi_bins` | `--doi-bins` | 10 |

Also set:

| Key | Value |
|---|---|
| `scanner_radius_mm` | 111.0 |
| `crystals_per_sector_axial` | 16 |
| `min_sector_gap` | 6, or 5 if arm angles 150 or 210 are included |
| `use_doi` | true, also after `--fixed-depth` |

The reconstruction warns that the sensitivity cannot be verified: this is expected.
