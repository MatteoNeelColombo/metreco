# metreco

Simulation, PET reconstruction and Compton-camera reconstruction for the MET (Multiple
Emission Tomography) prototype, a ring of LYSO:Ce detector heads with depth of interaction.

## Pipeline

```
metreco simulate  ->  metreco extract  ->  metreco pet reconstruct      ->  metreco mip
                                       ->  metreco compton reconstruct  ->  metreco mip
```

## Installation

Linux, with Python 3.12, 3.13 or 3.14.

1. Create an environment:

   ```
   conda create -n metreco python=3.12
   conda activate metreco
   ```

2. Install metreco with the command for your machine (`nvidia-smi` prints the driver version):

   ```
   pip install "metreco[cuda13]"    # NVIDIA GPU, driver 580 or newer
   pip install "metreco[cuda12]"    # NVIDIA GPU, older driver
   pip install "metreco[cpu]"       # no GPU
   ```

   For `cuda12`, first install a CUDA 12 build of [PyTorch](https://pytorch.org/get-started/locally/).

3. Check the installation:

   ```
   metreco --version
   ```

Without a GPU set `device: cpu` in the PET configs. To run simulations add `sim`, for example
`pip install "metreco[cuda13,sim]"` (Ubuntu 22.04 or later). To change from one command to
another, first uninstall the projector, for example `pip uninstall parallelproj-core-cuda13`.

## Quickstart

```
git clone https://github.com/MatteoNeelColombo/metreco.git
cd metreco/examples/quickstart
metreco extract -c extraction.yaml
metreco pet reconstruct -c pet.yaml
metreco compton reconstruct -c compton.yaml
metreco mip outputs/pet/osem_it10_8ss.h5
```

It takes less than a minute on a CPU. The files are described in
[`examples/quickstart/README.md`](https://github.com/MatteoNeelColombo/metreco/blob/main/examples/quickstart/README.md).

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
