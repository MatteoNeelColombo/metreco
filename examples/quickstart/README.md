# Quickstart

A point source at the centre of the ring, taken to a PET image and to a Compton
camera image. No simulation and no sensitivity computation is needed: the data
and the two sensitivity images are in this folder.

Run every command from this folder. The package needs one build of the PET
projector: `pip install "metreco[cpu]"` is enough here.

The times below were measured on an AMD Ryzen 9 7900 limited to 4 threads, with
no GPU, on a first run (empty compilation cache). The whole quickstart takes
about 40 s, and about 25 s when run again.

## What is here

| file | content |
|---|---|
| `data/raw_singles.root` | simulated raw singles of a back-to-back 511 keV point source at (0, 0, 0) |
| `data/compton_listmode.h5` | Compton events of a point source at (0, 0, 0): the first 50 000 rows of a larger simulated list mode |
| `extraction.yaml`, `pet.yaml`, `compton.yaml` | the three configurations, every key commented |
| `sensitivity/pet_sensitivity.h5`, `sensitivity/compton_sensitivity.h5` | sensitivity images of `pet.yaml` and `compton.yaml` |

The Compton step has its own list mode because `raw_singles.root` gives too few
Compton events for an image: 3870, of which 502 pass the cuts of
`compton.yaml`. The shipped list mode has 4257 that pass them.

## 1. Extract the events

    metreco extract -c extraction.yaml

Takes about 1 s. It writes `outputs/pet_listmode/raw_singles.h5` (4547 PET
events) and `outputs/compton_listmode/raw_singles_compton.h5`. The printed
table says how many singles became events of each kind and why the others were
discarded.

## 2. Reconstruct the PET image

    metreco pet reconstruct -c pet.yaml

It writes `outputs/pet/osem_it05_8ss.h5` and `osem_it10_8ss.h5` (41 x 41 x 41
voxels of 1 mm) and a copy of the configuration. Each run lists its files in
`outputs/pet/.metreco_run`. Running it again replaces only the files listed
there and leaves all others; a folder with files but without that list is
refused. The reconstruction takes about 2 s. The maximum of the image is at the
source.

## 3. Reconstruct the Compton image

    metreco compton reconstruct -c compton.yaml

An NVIDIA or Apple GPU is used if there is one; `--device cpu` forces the CPU.
It writes `iter.0.h5`, `iter.5.h5`, ... `iter.20.h5` (41 x 41 x 25 voxels of 2
mm) in `outputs/compton/recon/compton_listmode/quickstart/`, and a log in
`outputs/compton/logs`. It takes about 30 s on the CPU the first time, about
half of it to compile the code in the first iteration, and about 17 s later,
while the compiled code is cached; a first run on an NVIDIA RTX 4090 takes
about 15 s. The maximum of the image is at the source. Running it again with
the same settings replaces the images in that folder; after changing a setting
it is refused: give the run another `lm_algo.save_file`.

The spot is broad, about 13 mm wide (FWHM) after the last iteration, and still
narrowing: this is a demonstration with a few thousand events, stopped early. It
does **not** show the resolution of the scanner.

## 4. Look at the images

    metreco mip outputs/pet/osem_it10_8ss.h5
    metreco mip outputs/compton/recon/compton_listmode/quickstart/iter.20.h5

Each writes a `mip_<name>.png` next to the volume: the maximum intensity
projections along the three axes. `--rotating` adds a rotating GIF (with
`--device cpu` if there is no NVIDIA GPU).

## Recompute the sensitivities

Only needed after changing the image grid, the ring, the cuts or the physics of
a configuration; a reconstruction refuses a sensitivity that does not match it.
The Compton command does not overwrite a file made with other settings: give
the new one another name (`sensitivity.file_name` and
`lm_algo.sensitivity_file`).

    metreco pet sensitivity -c pet.yaml -o sensitivity/pet_sensitivity.h5
    metreco compton sensitivity -c compton.yaml

With unchanged settings both replace the shipped file. They back-project all
pairs of crystals, which takes much longer than the reconstruction: use a GPU
(`device: cuda` in `pet.yaml`). On an NVIDIA RTX 4090 the PET one takes about 2
min and the Compton one about 20 min.
