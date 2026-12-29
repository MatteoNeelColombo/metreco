# Quickstart

A point source at the centre of the ring, taken to a PET image and to a Compton camera image.
`pip install "metreco[cpu]"` is enough. Run every command from this folder.

| File | Content |
|---|---|
| `data/raw_singles.root` | Simulated raw singles of a back-to-back 511 keV point source. |
| `data/compton_listmode.h5` | 50 000 simulated Compton events of a point source. |
| `extraction.yaml`, `pet.yaml`, `compton.yaml` | The configurations, every key commented. |
| `sensitivity/` | The sensitivity images of `pet.yaml` and `compton.yaml`. |

## 1. Extract the events

    metreco extract -c extraction.yaml

Writes `outputs/pet_listmode/raw_singles.h5` and
`outputs/compton_listmode/raw_singles_compton.h5`.

## 2. Reconstruct the PET image

    metreco pet reconstruct -c pet.yaml

Writes `osem_it05_8ss.h5` and `osem_it10_8ss.h5` in `outputs/pet`.

## 3. Reconstruct the Compton image

    metreco compton reconstruct -c compton.yaml

Uses `data/compton_listmode.h5`, because step 1 gives too few Compton events for an image.
Writes `iter.0.h5`, `iter.5.h5`, ... `iter.20.h5` in
`outputs/compton/recon/compton_listmode/quickstart`. It takes about 30 s on a CPU.

## 4. Look at the images

    metreco mip outputs/pet/osem_it10_8ss.h5
    metreco mip outputs/compton/recon/compton_listmode/quickstart/iter.20.h5

Each writes a `mip_<name>.png` next to the volume. Both images have their maximum at the centre.
The example is small and stopped early: it does not show the resolution of the scanner.

## Recompute the sensitivities

Needed only after a change of image grid, ring, cuts or physics. Use a GPU (`device: cuda` in
`pet.yaml`): on an NVIDIA RTX 4090 it takes about 2 min for PET and 20 min for Compton.

    metreco pet sensitivity -c pet.yaml -o sensitivity/pet_sensitivity.h5
    metreco compton sensitivity -c compton.yaml

For Compton give the new file another name (`sensitivity.file_name` and
`lm_algo.sensitivity_file`).
