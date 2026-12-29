# Data formats

Lengths in mm, energies in keV. The axis of the ring is z; head 0 is on the +x side and head k
is rotated by 30 k degrees.

## Crystal numbering

`crystal_id = head * 32 * n_axial + axial * 32 + trans`, where `n_axial` is the number of
crystals of a head along z: 32 for the MET ring (1024 crystals per head, `head` 0 to 11), 16
for the bench heads.

* `trans` (0 to 31) increases counter-clockwise, seen from +z.
* `axial` (0 to `n_axial` - 1) increases towards +z. The head is centred on z = 0.

The entrance face of the crystals is 100 mm from the axis in the MET ring; DOI is measured
from that face, from 0 to 20 mm.

## PET listmode (HDF5)

| Item | Type | Content |
|---|---|---|
| group `header`, attributes | - | `format_version`, `scanner_name`, `n_events`, `n_crystals`, `scanner_radius_mm`, `has_doi` |
| `events/crystal_id_1`, `events/crystal_id_2` | uint16 | Crystals of the two ends. |
| `events/doi_1_mm`, `events/doi_2_mm` | float32 | Depths. |
| `events/energy_1_keV`, `events/energy_2_keV` | float32 | Optional. Measured energies. |
| `events/timestamp_ps` | uint64 | Optional. |
| `events/endpoint_1_xyz`, `events/endpoint_2_xyz` | float32 (N,3) | Optional end points in space. A row of NaN means: use crystal and depth. |

A file written by other software needs the `header` group and the two crystal datasets, plus
the two depth datasets when `use_doi` is true.

## Compton listmode (HDF5)

Dataset `listmode`, float32, shape (N, 9), with attributes `columns`, `length_units`,
`energy_units`:

| Column | 0-2 | 3 | 4-6 | 7 | 8 |
|---|---|---|---|---|---|
| Content | position of the scatter vertex | scatter deposit E1 | position of the absorption vertex | absorption deposit E2 | head number |

## Images

HDF5, gzip, one dataset `volume` of shape (Nx, Ny, Nz). `.npy` files and HDF5 files with a
dataset `image` are read too.

```python
import h5py
with h5py.File("image.h5") as f:
    image = f["volume"][:]
```

A sensitivity image has the same layout and records the settings it was computed with
(PET: the attributes `prov.*` of the dataset `volume`; Compton: the attributes of the group
`provenance`).

## Other files

| File | Content |
|---|---|
| `*_raw_singles.root`, `*_hits.root` | GATE output: singles and hits. GATE energies are in MeV. |
| randoms `.npy` | One value per listmode event, in reading order (files by name). |
| sinogram `.h5` | Dataset `sinogram` (r, phi, z, dz) and `bin_edges_r`, `bin_edges_phi`, `bin_edges_z`, `bin_edges_dz`. |
| `.npz` calibration | [Doppler mixture](physics.md#doppler-calibrations). |

Extraction outputs record their config in the attributes `extraction_config_yaml`,
`extraction_config_resolved_yaml`, `extraction_config_path` and `metreco_version`.
