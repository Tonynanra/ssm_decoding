import torch
from torch.utils.data import Dataset
from pynwb import NWBHDF5IO
import os
from pathlib import Path

class MatteoEMGDataset(Dataset):
	def __init__(self, seq_len=5, **kwargs):
		data_dir = Path(os.path.abspath(__file__)).parent / 'raw_data/2024-08-15_features.nwb'
		with NWBHDF5IO(data_dir, 'r') as io:
			nwb_file = io.read()
			self.emg = nwb_file.acquisition['EMG_MavFeatures'].data[:]
			self.kinematics = nwb_file.acquisition['Kinematics'].data[:]
		self.seq_len = seq_len
		

	def __len__(self):
		return self.emg.shape[0] - self.seq_len

	def __getitem__(self, idx):
		neural_out = torch.tensor(self.emg[idx:idx+self.seq_len], dtype=torch.float32)
		behavior_out = torch.tensor(self.kinematics[idx:idx+self.seq_len], dtype=torch.float32)
		return neural_out, behavior_out