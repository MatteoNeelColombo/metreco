# metreco

Simulation, PET reconstruction and Compton-camera reconstruction for the MET (Multiple
Emission Tomography) prototype, a ring of LYSO:Ce detector heads with depth of interaction.

One command, `metreco`, runs the whole chain: GATE simulation, coincidence and Compton event
extraction, list-mode OSEM/BSREM for PET, list-mode OSEM for Compton events.

![Quickstart images](https://raw.githubusercontent.com/MatteoNeelColombo/metreco/main/docs/img/quickstart.png)

## Pipeline

```
metreco simulate  ->  metreco extract  ->  metreco pet reconstruct      ->  metreco mip
                                       ->  metreco compton reconstruct  ->  metreco mip
```

## Installation

Python 3.12, 3.13 or 3.14. Tested on Linux x86-64.

Choose the extra from your hardware. `nvidia-smi` prints the driver version.

| Machine | Command |
|---|---|
| NVIDIA GPU, driver 580 or newer (recommended) | `pip install "metreco[cuda13]"` |
| NVIDIA GPU, older driver | `pip install "metreco[cuda12]"`, with a CUDA 12 build of PyTorch |
| No GPU | `pip install "metreco[cpu]"` |

The default PyTorch of pip is a CUDA 13 build. For `cuda12`, install a CUDA 12 build first, as
described on [pytorch.org](https://pytorch.org/get-started/locally/).

The CUDA packages of the projector need a visible NVIDIA GPU, also with `device: cpu`: they
run on the GPU even for CPU data, and PET projection stops with an error without one. On a machine
without an NVIDIA GPU install `metreco[cpu]`. The extra chooses the CPU or CUDA package of the
projector library, parallelproj-core. The two provide the same Python module, so to change
from one to the other uninstall the first:

```
pip uninstall parallelproj-core-cuda13
pip install "metreco[cpu]"
```

PET configs use `device: cuda` by default: without a GPU set `device: cpu`. The Compton
commands pick the CPU by themselves.

To simulate, add the `sim` extra, for example `pip install "metreco[cuda13,sim]"`. It needs
glibc 2.34 or newer (Ubuntu 22.04 or later).

With conda, [`environment.yml`](https://github.com/MatteoNeelColombo/metreco/blob/main/environment.yml) creates an environment with
`cuda13` and `sim`:

```
conda env create -f environment.yml
conda activate metreco
```

## Quickstart

A small example that runs without GATE. On a CPU the commands below take about 40 s the first
time (4 threads of an AMD Ryzen 9 7900), and about 25 s later, when the code compiled for the
Compton reconstruction is still cached. It needs a copy of this repository:

```
git clone https://github.com/MatteoNeelColombo/metreco.git
cd metreco/examples/quickstart
metreco extract -c extraction.yaml
metreco pet reconstruct -c pet.yaml
metreco compton reconstruct -c compton.yaml
metreco mip <volume.h5>
```

Both images have their maximum at the source.

PET starts from an excerpt of raw singles. Compton starts from a listmode provided with the
example, because the excerpt is too small. The sensitivity images are provided. See
[`examples/quickstart/README.md`](https://github.com/MatteoNeelColombo/metreco/blob/main/examples/quickstart/README.md) for the output files.

## Commands

| Command | Config | Output |
|---|---|---|
| `metreco simulate -c sim.yaml` | [simulation](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md#simulation) | raw singles |
| `metreco extract -c extraction.yaml` | [extraction](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md#extraction) | PET and Compton listmodes |
| `metreco pet sensitivity -c pet.yaml -o sens.h5` | [PET](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md#pet) | sensitivity image |
| `metreco pet reconstruct -c pet.yaml` | [PET](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md#pet) | PET images |
| `metreco compton sensitivity -c compton.yaml` | [Compton](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md#compton) | sensitivity image |
| `metreco compton reconstruct -c compton.yaml` | [Compton](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md#compton) | Compton images |
| `metreco mip volume.h5` | - | PNG projection |

Example configs are in [`examples/`](https://github.com/MatteoNeelColombo/metreco/tree/main/examples/).

## Documentation

| Page | Content |
|---|---|
| [Pipeline](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/pipeline.md) | What each step reads and writes. |
| [Configuration](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/configuration.md) | All config keys. |
| [Data formats](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/data_formats.md) | Listmodes and images. |
| [Physics](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/physics.md) | Models, approximations, calibrations. |
| [Real data](https://github.com/MatteoNeelColombo/metreco/blob/main/docs/real_data.md) | PET reconstruction of bench data. |

## Citation

See [`CITATION.cff`](https://github.com/MatteoNeelColombo/metreco/blob/main/CITATION.cff). Authors: Matteo Neel Colombo and Luca Presotto,
University of Milano-Bicocca. Questions and bugs: the
[issue tracker](https://github.com/MatteoNeelColombo/metreco/issues).

## Credits

* The Compton reconstruction is a modified version of
  [CORESI](https://github.com/CoReSi-SPECT/coresi) by V. Lequertier and V. Maxim
  (MIT, [license](https://github.com/MatteoNeelColombo/metreco/blob/main/src/metreco/compton/coresi/LICENSE)).
* PET projectors: [parallelproj](https://github.com/gschramm/parallelproj).
* Simulation: [OpenGATE](https://github.com/OpenGATE/opengate).

## License

MIT, see [`LICENSE`](https://github.com/MatteoNeelColombo/metreco/blob/main/LICENSE).
