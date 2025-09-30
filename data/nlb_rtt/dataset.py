from torch.utils.data import Dataset
from nlb_tools.nwb_interface import NWBDataset
import os, pickle
import torch


class NLBRTTDataset(Dataset):
	"""
	This is the random-target dataset from the Neural-Latents-Benchmark (NLB) series. Its input 
	is spike counts binned at 1ms, which are then smoothed into firing rates using a 50ms gaussian 
	window. The output is the hand velocity. This dataset does not have a trialized structure, as
	the next target appears immediately once the current one is reached. A lag is applied to simulate
	the intrinsic latency of efferent motor neurons.

	Args:
		split (str): The split of the dataset (one of 'train', 'test').
		seq_len (int): The length of the sequence to be returned by __getitem__.

	Attributes:
		seq_len (int): The length of the sequence to be returned by __getitem__.
		spikes (numpy.ndarray): Array of spike data.
		finger_pos (numpy.ndarray): Array of finger position data.
		finger_vel (numpy.ndarray): Array of finger velocity data.

	"""

	def __init__(self, seq_len=100, **kwargs):
		base_dir = os.path.dirname(os.path.abspath(__file__))
		cache_path = os.path.join(base_dir, f'exported_datasets/dataset_cache_{seq_len}.pkl')

		if os.path.exists(cache_path):
			with open(cache_path, 'rb') as f:
				cache = pickle.load(f)
		else:
			cache = {}

		# Check if cache matches current parameters
		if cache.get('params') == {'seq_len': seq_len}:
			print("Loading dataset from cache...")
			self.spikes = cache['spikes']
			self.finger_vel = cache['finger_vel']
			self.finger_pos = cache['finger_pos']
		else:
			self.load_raw(seq_len)

			# Update cache
			cache = {
				'params': {'seq_len': seq_len},
				'spikes': self.spikes,
				'finger_vel': self.finger_vel,
				'finger_pos': self.finger_pos
			}
			with open(cache_path, 'wb') as f:
				pickle.dump(cache, f)

		self.seq_len = seq_len
		self.length = self.spikes.shape[0] - self.seq_len

	def __len__(self):
		return self.length

	def __getitem__(self, idx):
		spikes = self.spikes[idx:idx+self.seq_len]
		finger_pos = self.finger_pos[idx:idx+self.seq_len]
		finger_vel = self.finger_vel[idx:idx+self.seq_len]
		return torch.tensor(spikes).float(), torch.tensor(finger_vel).float()
	  
	def load_raw(self, seq_len):
		"""
		Load and preprocess raw Random-Target (RTT) data into fixed-length windows.

		Parameters:
			seq_len (int): Number of time bins per sample to be returned by __getitem__.

		"""

		# Locate raw data folder and load NWB dataset (train split)
		base_dir = os.path.dirname(os.path.abspath(__file__))
		dataset = NWBDataset(os.path.join(base_dir, "raw_data"), '*train', split_heldout=False)

		# Resample to 10 ms bins and smooth spikes with a 50 ms Gaussian kernel
		dataset.resample(10)
		dataset.smooth_spk(50, name='smth_50', ignore_nans=True)

		# Define a fixed lag (120 ms) between spiking and kinematics, in bins
		lag = 120
		lag_bins = int(round(lag / dataset.bin_width))

		# Build a boolean mask of valid (non-NaN) velocity samples,
		# then shift mask forward/backward by lag_bins to align data streams.
		nans = dataset.data.finger_vel.x.isna().reset_index(drop=True)
		valid_mask = (
			~nans.to_numpy()                             # drop NaN velocity bins
			& ~nans.shift(-lag_bins, fill_value=True).to_numpy()  # drop last lag_bins
		)

		# Filter and convert to numpy arrays
		# Spikes: smoothed firing rates at valid times
		self.spikes = dataset.data.spikes_smth_50[valid_mask].to_numpy()
		# Velocity: apply lag by lag_bins
		self.finger_vel = dataset.data.finger_vel[valid_mask.shift(lag_bins, fill_value=False).to_numpy()].to_numpy()
		# Position: similarly aligned with velocity
		self.finger_pos = dataset.data.finger_pos[valid_mask.shift(lag_bins, fill_value=False).to_numpy()].to_numpy()

if __name__ == '__main__':
	dataset = NLBRTTDataset()
	print(len(dataset))
	print(dataset[0])
	print(dataset[0][0].shape)
	print(dataset[0][1].shape)
	shape = dataset[0][0].shape
