#!/bin/bash

# Fixed model and dataset
models=("rnn" "tfm")
dataset="nlb_maze"
d_latents=(32 64 128 256 512 1024)

# Loop over d_latent values
for model in "${models[@]}"; do
for d_latent in "${d_latents[@]}"; do
	# Run the command
	python train.py dataset=$dataset model=$model ++model.d_latent=$d_latent ++hydra.run.dir=./outputs/scaling_latent/$model/\${now:%H-%M-%S}_dat:\${dataset._name_}_mod:\${model._name_}
done
done