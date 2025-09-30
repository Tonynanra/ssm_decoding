# ssm_decoding

This is the repository for brain-computer interface decoding using Mamba state-space models

### Getting started:

- Prerequisites: ensure that you have the following installed:
  - Ubuntu 22.4
  - Python 3.11
  - Cuda Toolkit: This is required to install mamba, and is different from the cuda driver that you might already have on your pc. Run `nvcc --version` to check for this. If necessary, follow the instructions [here](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) to install.

- Install packages by running `source install.sh`

### Dataset:

This repository uses MC_Maze and MC_RTT datasets from the [Neuro Latents Benchmarks](https://neurallatents.github.io/), the [Nason 2021](https://doi.org/10.7302/jnkz-az17) dataset from [Chestek Lab](https://chestekresearch.engin.umich.edu/), and an in-house EMG dataset provided by Matteo Ceradini. The datasets are stored in the `data` folder. Instructions for downloading the datasets can be found in the  `readme` file under that folder.

### Model:

This repository currently implements a series of state-space and other types of sequence models for neural decoding. Descriptions on each, as well as instructions for adding your own model can be found in the `readme` file under `models` folder.

### Training:

This repository utilizes the [Hydra](https://hydra.cc/docs/1.3/intro/) package for command-line parsing, managing configurations and outputs, with boilerplate code borrowed from Albert Gu's [S4](https://github.com/state-spaces/s4) repo. All configurations are stored in `configs` folder, with `config.yaml` as the root configuration.

The main entry point for model training is at train.py. To train a model, run:

```bash
$ python train.py model=<model> dataset=<dataset>
```
For example, running `$ python train.py model=ssm dataset=nason` will train a Mamba model on the Nason 2021 dataset. The list of supported models can be found in `utils/registry.py`. Any keys within the `model` and `dataset` dict can be used as arguments to the above fields. Alternatively, you can also directly modify the respective entries in the `config.yaml`; without command line arguments, the script will simply run with values found in the config file.

### Inference:

Because of the iterative nature of experiments, currently all inference codes are housed in Jupyter Notebooks, with helper function living in `inference.py`. The main python object for running inference is `Inference`, which accepts a path to the folder of the output checkpoint of one training run.

Inference for experiments conducted before 2025 are located in `inference.ipynb` (Simple comparison of decoding accuracy and efficiency), and `data_extraction.ipynb` (Scaling and ablation analysis)

To reproduce the results in the Jupyter Notebook, go to [DraelosLab-Dropbox site](https://www.dropbox.com/home/MED-draeloslab/Work/Tony), after downloading `brontes checkpoints.zip`, unzip its contents into the `outputs` folder.

### Layerwise relevance propagation (LRP)

LRP experiments' code are currently housed under `lrp.ipynb`. This notebook is written to be run in a model and data-agnostic way, but do be aware that thalamba_lrp is the only model that satisfy the [theoretical requirements of LRP (conservation property)](https://arxiv.org/abs/2406.07592), and nason2021 is the only dataset that has been extensively tested using this analysis

### Common troubleshooting tips
- If mamba-ssm fails to install, you might try manually install Pytorch that is compiled out of the same cuda version as the one installed on your computer. Refer to [here](https://pytorch.org/get-started/previous-versions/) for how to install a specific Pytorch build.
- If you encounter "`undefined symbol: ....`" error during training or inference, try run `pip cache purge`, then manually reinstall mamba-ssm and causal-conv1d. If the issue persists, you might try `pip cache purge` and reinstall the whole python environment.
- As always, feel free to refer to the official documentation of [mamba-ssm](https://github.com/state-spaces/mamba) and [hydra](https://hydra.cc/docs/1.3/intro/) for more tips.
