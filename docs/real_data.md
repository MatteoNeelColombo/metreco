# PET reconstruction of bench data

The bench has two detector heads facing each other. One of them may swing around the other on
an arm. The source sits on a plate that rotates between acquisitions. Data taken on it go
through three steps.

**Prerequisite:** access to the `moduleanalysis` repository (CERN GitLab), which holds the
module calibration and the listmode writer. It is not part of metreco.

## 1. Listmode from the calibrated data

Run `listmode_pet_generator` of `moduleanalysis` once per ROOT file, that is once per position.
Name the listmodes `arm_A_plate_P.h5` or `plate_P.h5` (arm 180), with the angles in degrees.
The crystal numbers of these files place the two
heads on a ring of 12 sectors turned by the plate angle: the fixed head on sector P/30, the other
on sector (P + A)/30. Angles are multiples of 30 degrees. All acquisitions must last equally
long.

## 2. Geometry correction

That ring is exact only if the plate axis passes through the centre between the heads, the plate
turns in the assumed sense and the arm turns about the same centre. `bench-geometry` measures
this from the data and corrects the events. It assumes heads of 32 x 16 crystals and a scanner
radius of 111.0 mm (crystal faces at 101 mm); these are not options.

Both actions check the listmodes first: the depths of both photons must be there (for `correct`
also their energies), one value per event, and the crystal numbers must fit the two heads.

```
metreco pet bench-geometry locate LISTMODE_DIR
```

prints where the source is for each file, the plate axis, the sense of rotation, the options for
arms other than 180, and the next command. The source must not sit on the plate axis. The axis
belongs to the bench: it can be measured with one source and used for another acquisition.

```
metreco pet bench-geometry correct LISTMODE_DIR --C X Y --s 1 \
    --out-dir corrected --sens-out sensitivity.h5
```

| `locate` option | Default | Meaning |
|---|---|---|
| `--min-events` | 2000 | Files with fewer events are listed but not fitted. |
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
| `--image-shape`, `--fov-mm` | 120 120 51 | Grid of the sensitivity, as in the reconstruction. |
| `--fov-radius`, `--fov-half-height` | 30, 10 | Mask of the sensitivity (mm); half height 0 means none. |
| `--psf` | 1.0 | Image-space PSF sigma (mm), as in the reconstruction. |
| `--outer` | 1 | Switched-off rings of SiPMs at the submodule edges. |
| `--doi-bins` | 10 | Depth bins. |
| `--fixed-depth` | off | Ignore the DOI: every end point at this depth (mm). |
| `--device` | `cuda` | `auto`, `cuda` or `cpu` (needs the CPU package of the projector). |

`corrected/corrected.h5` holds, for every event, the crystals, depths, energies and the two
corrected end points in the frame of the plate. Its attribute `bench_geometry` records the
correction. The sensitivity records the same note, the projector version and its own settings,
in a form the reconstruction cannot compare with a config.

## 3. Reconstruction

```
metreco pet reconstruct -c pet_real_data.yaml
```

Start from [`examples/pet_real_data.yaml`](../examples/pet_real_data.yaml). Set `listmode_dir`
to the `--out-dir` of step 2 and `sensitivity_path` to `--sens-out`.

These keys must equal what `correct` used to compute the sensitivity. Only the number of voxels
is checked, so a difference in another one goes unnoticed. Their config defaults differ from
those of `correct`.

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

| Key | Value | Reason |
|---|---|---|
| `scanner_radius_mm` | 111.0 | The radius of step 2. |
| `crystals_per_sector_axial` | 16 | The bench heads have 16 crystals along the axis. |
| `min_sector_gap` | 6 | Two opposite heads (arm angle 180). Use 5 if arm angles 150 or 210 are included. |
| `use_doi` | true | Required to use the corrected end points, also after `--fixed-depth`. |

The reconstruction warns that the sensitivity cannot be verified.
