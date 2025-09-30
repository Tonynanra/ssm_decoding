from scipy.io import loadmat
from torch.utils.data import Dataset
import os
import torch

class Nason2021Dataset(Dataset):
	'''
	This is the dataset associated with the paper "Real-time linear prediction of simultaneous 
	and independent movements of two finger groups using an intracortical brain-machine interface" 
	by Nason et al. (2021). It uses 4 96-channel Utah arrays as inputs, which are preprocessed by
	filtering the signal into spiking-band-power, and binning into 32ms bins. The outputs are index
	and MRS velocity.
	'''
	def __init__(self, seq_len=5, **kwargs):
		base_dir = os.path.dirname(os.path.abspath(__file__))
		dataset = loadmat(os.path.join(base_dir, 'raw_data/MonkeyN_MC.mat'))
		self.neural = dataset['X']
		self.behavior = dataset['y'][:,2:4]
		self.seq_len = seq_len

	def __len__(self):
		return self.neural.shape[0] - self.seq_len

	def __getitem__(self, idx):
		neural_out = torch.tensor(self.neural[idx:idx+self.seq_len], dtype=torch.float32)
		behavior_out = torch.tensor(self.behavior[idx:idx+self.seq_len], dtype=torch.float32)
		return neural_out, behavior_out

# Deprecated and unused
class MaskedNason2021Dataset(Nason2021Dataset):
	def __getitem__(self, idx):
		neural_out, behavior_out = super().__getitem__(idx)
		# neural_out[-1] = 0
		return neural_out, behavior_out

