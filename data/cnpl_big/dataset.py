#%%
from torch.utils.data import Dataset
import os
import pickle
import torch

class CNPLBigDataset(Dataset):
	def __init__(self, seq_len=5, **kwargs):
		base_dir = os.path.dirname(os.path.abspath(__file__))
		with open(os.path.join(base_dir, 'raw_data/plot_preprocessing/2023-01-23_plotpreprocess.pkl'), 'rb') as f:
			data = pickle.load(f)
			self.seq_len = seq_len
			self.neural = torch.tensor(data[1]['sbp'], dtype=torch.float32)
			self.behavior = torch.tensor(data[1]['finger_kinematics'][:,2:], dtype=torch.float32)

	def __len__(self):
		return self.neural.shape[0] - self.seq_len

	def __getitem__(self, idx):
		neural_out = self.neural[idx:idx+self.seq_len]
		behavior_out = self.behavior[idx:idx+self.seq_len]
		return neural_out, behavior_out

if __name__ == '__main__':
	dataset = CNPLBigDataset()
	print(len(dataset))
	print(dataset[0])