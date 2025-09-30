# State-Space & Other Sequence Models for Neural Decoding
This folder houses the python code for neural decoding models:
- `ssm.py`: state-space models, Thalamba and Thalamba-LRP
- `NNDecoders.py`: [Willsey's feedforward network](https://github.com/chesteklab/willseyetal2022)
- `rnn.py`: Recurrent models (RNN, GRU, LSTM)
- `transformer.py`: Basic transformer encoder with sinusoidal positional encoding, similar to that found in [Costello et al.](https://proceedings.neurips.cc/paper_files/paper/2023/hash/17a234c91f746d9625a75cf8a8731ee2-Abstract-Conference.html)

The exact configurations of each model can be found in the respective yaml files under `configs/model`. Each yaml's key-value pairs are used as keyword-arguments to initialize the model's python class.

## How to add a new model:
1. Under this folder, create a new python file (eg.`new_model_file.py`), in which write your model's python class (eg. `MyNewModel`). It should be a sub-class of `torch.nn.module`, and should conform to the convention of sequence modelling. Specifically, your model should: 
   - Accept an input with shape $(B, L, D_{in})$, where $B$ is the batch size, $L$ is the sequence length of input time history, and $D_{in}$ is the feature size of input.
   - Produce an output of $(B, D_{out})$, where $D_{out}$ is the feature size of output.
   - In the constructor, accept 3 keyword-arguments named `d_input`, `d_output` and `seq_len`, denoting $D_{in}$, $D_{out}$ and $L$.
   - Include an implicit `**kwargs` parameter in your constructor (this is due to limitations of the way config passing is currently implemented. See `data/readme.md` for more).
2. Under `configs/model`, create a new yaml file that is named after your model (eg. `your_new_model`), then, put all keyword arguments needed for the model constructor, except for `d_input`, `d_output`, `seq_len` (These are passed in at `train.py`, and the training code will handle this for you), as key-value pairs into the yaml.
3. Under `utils/registry.py`'s `model` dict, add your model as a new key-value entry. The value should be the full import path to your python model class, and the key should be the same  as the one you used for the config (eg. `{'your_model_name': 'models.new_model_file.MyNewModel'}`)

Now you can run `python train.py model=your_model_name` to train a checkpoint for your new model.
