#!/bin/bash

# Fixed model and dataset
models=("rnn" "gru" "tfm")
dataset="nlb_maze"


# Loop over d_latent values
for model in "${models[@]}"; do
  # Create a unique screen session name
  screen_name="model_${model}"
  
  # Start a new screen session and run the command
  screen -dmS $screen_name
  screen -S $screen_name -X stuff "python train.py dataset=$dataset model=$model$(printf \\r)"
  sleep 2
done