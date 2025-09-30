from scipy.io import loadmat
from torch.utils.data import Dataset
import os
import pandas as pd
import torch

class VaskovEMGDataset(Dataset):
	def __init__(self, seq_len=5, **kwargs):
		base_dir = os.path.dirname(os.path.abspath(__file__))
		dataset = pd.read_csv(os.path.join(base_dir, 'raw_data/P1_1of12.csv'))
		mapping = {val: idx for idx, val in enumerate(dataset.iloc[:, 1].unique())}
		dataset.iloc[:, 1] = dataset.iloc[:, 1].map(mapping)
		self.neural = dataset.iloc[:,2:-1].to_numpy()
		self.behavior = dataset.iloc[:,1].to_numpy()
		self.seq_len = seq_len

	def __len__(self):
		return self.neural.shape[0] - self.seq_len

	def __getitem__(self, idx):
		neural_out = torch.tensor(self.neural[idx:idx+self.seq_len], dtype=torch.float32)
		behavior_out = torch.tensor(self.behavior[idx:idx+self.seq_len], dtype=torch.int64)
		return neural_out, behavior_out