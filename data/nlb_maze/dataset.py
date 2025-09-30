# %%
from torch.utils.data import Dataset
from nlb_tools.nwb_interface import NWBDataset
import os, pickle
import pandas as pd
import torch
from pathlib import Path
import numpy as np
import tqdm

class NLBMazeDataset(Dataset):
	'''
	This is the centered-out Maze dataset from the Neural-Latents-Benchmark (NLB) series. Its input 
	is spike counts binned at 1ms, which are then smoothed into firing rates using a 50ms gaussian 
	window. The output is the hand velocity. This dataset has a trialized structure, and the data is
	preprocessed so that only those in-trial time points are used. A lag is applied to simulate
	the intrinsic latency of efferent motor neurons.
	'''
	def __init__(self, smth_width, seq_len, start_from, delay, size, **kwargs):        
		base_dir = os.path.dirname(os.path.abspath(__file__))
		cache_path = os.path.join(base_dir, f'exported_datasets/dataset_cache_{size}_{seq_len}.pkl')

		# Load cache if it exists
		if os.path.exists(cache_path):
			with open(cache_path, 'rb') as f:
				cache = pickle.load(f)
		else:
			cache = {}

		# Check if cache matches current parameters
		if cache.get('params') == {'smth_width': smth_width, 'seq_len': seq_len, 'start_from': start_from, 'delay': delay, 'size': size}:
			print("Loading NLB_Maze dataset from cache...")
			self.spikes = cache['spikes']
			self.velocities = cache['velocities']
		else:
			self.load_raw(smth_width, seq_len, start_from, delay, size)

			# Update cache
			cache = {
				'params': {
					'smth_width': smth_width, 
					'seq_len': seq_len, 
					'start_from': start_from, 
					'delay': delay,
					'size': size
				}, 
				'spikes': self.spikes, 
				'velocities': self.velocities
			}      
			with open(cache_path, 'wb') as f:
				pickle.dump(cache, f)

		self.seq_len = seq_len

	def __len__(self):
		return self.spikes.index[-1] + 1

	def __getitem__(self, idx):
		spk_out = self.spikes.loc[idx, :]


		if (len(spk_out.shape) > 1):
			# Duplicating index case: we are at the end of a trial, and the last seq_len rows have the same index
			# This is a special case, as we need to return the last seq_len rows of the trial
			spk_out = spk_out.values
			vel_out = self.velocities.loc[idx, :].values
		else:
			# Normal case: we are in the middle of a trial, and the index is unique
			start_idx = self.spikes.index.get_loc(idx)
			spk_out = self.spikes.iloc[start_idx:start_idx+self.seq_len, :].values
			vel_out = self.velocities.iloc[start_idx:start_idx+self.seq_len, :].values
		return torch.tensor(spk_out, dtype=torch.float32), torch.tensor(vel_out, dtype=torch.float32)#, torch.tensor(self.spikes.loc[idx, 'trial_id'].values[0], dtype=int)
	
	def load_raw(self, smth_width, seq_len, start_from, delay, size):
		"""
		Initialize from the raw data for the NLB_Maze dataset.

		Args:
			smth_width (int): The width used for smoothing the spike data.
			seq_len (int): The desired sequence length.
			delay (int): The delay used for aligning the spike and velocity data.

		Raises:
			ValueError: If seq_len is greater than the minimum trial length.

		Returns:
			None
		"""
		print("Initializing NLB_Maze Dataset from scratch, this may take a while...")
		# Read the raw data
		base_dir = os.path.dirname(os.path.abspath(__file__))
		dataset = NWBDataset(os.path.join(base_dir, "raw_data"), f'*{size}', split_heldout=False)
		
		dataset.data.loc[dataset.data['hand_vel'].isna().to_numpy()[...,0], 'spikes'] = 0 # Set nans to 0
		dataset.smooth_spk(smth_width, name='smth_50', parallelized=True)				  # Smooth spikes with 50ms gaussian
		x = dataset.make_trial_data().drop(columns='spikes')							  # Exclude data outside of trials and drop raw spikes
		
		if start_from is not None:
			# Truncate the data to start from a specific time point
			def truncate(group):
				trial_id = group['trial_id'].iloc[0]
				return group[group['clock_time'] >= dataset.trial_info.loc[trial_id, start_from]]
			x = x.groupby('trial_id').apply(truncate).reset_index(drop=True)

		# Make sure that all trials have at least seq_len time points
		if seq_len > x.groupby('trial_id').size().min():
			raise ValueError(f"Expected seq_len <= the minimum trial length {x.groupby('trial_id').size().min()}, got {seq_len}")
		
		# Delay the velocity data by a certain amount 
		spikes = x[['spikes_smth_50', 'trial_id']].groupby('trial_id').apply(lambda group: group.iloc[:-delay]).drop(columns='trial_id')
		velocities = x[['hand_vel', "trial_id"]].groupby('trial_id').apply(lambda group: group.iloc[delay:]).drop(columns='trial_id')

		spikes['idx'] = 0
		new_start_index = 0

		# Loop over number of trials, within each trial:
		for n in range(spikes.index[-1][0]+1): # A MultiIndex of (row, trial_id)
			# Generate a continuous index for the spikes
			idx = np.array(range(new_start_index, new_start_index + spikes.loc[n].index.shape[0]))
			# Set the last seq_len rows to have the same index values, for easy processing in __getitem__
			idx[-seq_len:] = idx[-seq_len]
			spikes.loc[n, 'idx'] = idx
			new_start_index = idx[-1] + 1
		
		# Save indices to the dataframes
		idx = spikes['idx']
		self.spikes = spikes.set_index('idx', drop=True)
		self.velocities = velocities.set_index(idx, drop=True)

#%%
if __name__ == '__main__':
	dataset = NLBMazeDataset()
	print(dataset[0])