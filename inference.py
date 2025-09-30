import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Subset
from utils.config import instantiate
from utils.train import print_config
from metrics.metrics import nrmse
from utils import registry
import numpy as np
from scipy.stats import iqr
from tqdm import tqdm
import pickle
import time
import matplotlib.colors as mcolors
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

device = 'cuda'
class Inference:
	def __init__(self, checkpoint_path, benchmark_mode=True, load_untrained=False):
		ckpt = torch.load(f"{checkpoint_path}/checkpoints/best.pth")
		self.config = ckpt['config']
		torch.manual_seed(self.config.seed)

		# dataset, dataloader, model
		self.dataset = instantiate(registry.dataset, self.config.dataset)
		dataset_idx = list(range(len(self.dataset)))
		train_idx, test_idx = train_test_split(dataset_idx, test_size=self.config.dataset.test_size, random_state=self.config.seed, shuffle=False)
		train_set, test_set = Subset(self.dataset, train_idx), Subset(self.dataset, test_idx)
		self.train_loader = DataLoader(train_set, batch_size=1 if benchmark_mode else 128, num_workers=0, pin_memory=True, shuffle=False, drop_last=False)
		self.test_loader = DataLoader(test_set, batch_size=1 if benchmark_mode else 128, num_workers=0 if benchmark_mode else 32, pin_memory=True, shuffle=False, drop_last=False)
		d_input = self.dataset[0][0].shape[-1]
		d_output = self.dataset[0][1].shape[-1]
		self.model = instantiate(registry.model, self.config.model, d_input=d_input, d_output=d_output, seq_len=self.config.dataset.seq_len).to(device)
		if not load_untrained:
			self.model.load_state_dict(ckpt['model_state_dict'])

		#time_dict
		# with open(f"{checkpoint_path}/train_time_dict.pkl", 'rb') as f:
		# 	self.train_time_dict = pickle.load(f)
	
	def run_inference(self, partial=False):
		self.model.eval()
		ys, y_hats = [], []
		time_dict = {'LD': [], 'FWD': []}
		with torch.inference_mode():
			END_LD = time.time()
			for idx, (x, y) in enumerate(tqdm(self.test_loader)):
				x, y = x.to(device, non_blocking=True), y[:,-1].to(device, non_blocking=True) # take the last time step
				LD_FWD = time.time()
				y_hat = self.model(x)
				FWD_END = time.time() #use time.perf_counter() for more accurate results
				ys.append(y)
				y_hats.append(y_hat)
				time_dict['LD'].append(LD_FWD - END_LD)
				time_dict['FWD'].append(FWD_END - LD_FWD)
				if partial and idx >= 5000: break
				END_LD = time.time()
		self.ys = torch.cat(ys).cpu().numpy()
		self.y_hats = torch.cat(y_hats).cpu().numpy()
		self.test_time_dict =  time_dict
	
	def plot_results(self, ax, start=None, stop=None, highlight=False):
		colors = mcolors.TABLEAU_COLORS
		name_dict = {'ssm': 'Thalamba', 'rnn': 'RNN', 'lstm': 'LSTM', 'gru': 'GRU', 'fnnwillsey': 'FNN', 'tfm': 'TFM'}
		y_hats = self.y_hats[start:stop]
		ys = self.ys[start:stop]
		ax.set_title(f"Decoder: {name_dict[self.config.model._name_]}")
		ax.plot(y_hats[:,0], linewidth=2, label='Predicted', color=colors[f"tab:{'green' if highlight else 'red'}"])
		ax.plot(ys[:,0], linewidth=2, label='Actual', color=colors['tab:gray'])
		# plt.text(0.01,0.09, f"Correlation: {np.corrcoef(ys[:,0], y_hats[:,0])[0,1]:.3f}", fontdict={'size': 12}, transform=ax.transAxes)
		# plt.text(0.01, 0.13, f"NRMSE: {nrmse(ys[:,0], y_hats[:,0]):.3f}", fontdict={'size': 12}, transform=plt.gcf().transFigure)
		ax.set_xticks(np.linspace(0, len(ys), 5))
		ax.xaxis.set_major_formatter('{x:.0f}')
		ax.yaxis.set_major_formatter('{x:.3f}')
		ax.set_yticks(np.linspace(np.min(np.array([ys, y_hats])), np.max(np.array([ys, y_hats])), 4))
		ax.set_xlabel('Time (ms)')
		ax.set_ylabel('Velocity (mm/s)')
		ax.legend(fontsize=10)

		# ax.plot(y_hats[:,1], label='Predicted')
		# ax.plot(ys[:,1], label='Actual')
		# ax.set_xlabel('Time (ms)')
		# ax.set_ylabel('Velocity (mm/s)')
		# ax.set_title(f"Kinematic from {self.config.model._name_} trained and tested on {self.config.dataset._name_} data")
		# ax.legend()
		# plt.text(0.01,0.09, f"Correlation: {np.corrcoef(ys[:,1], y_hats[:,1])[0,1]:.5f}", fontdict={'size': 12}, transform=ax.transAxes)
		# plt.text(0.01, 0.13, f"MSE: {mse_loss(torch.tensor(ys[:,1]), torch.tensor(y_hats[:,1])).item():.5e}", fontdict={'size': 12}, transform=plt.gcf().transFigure)

	def calc_time(self):
		'''
		Returns the median and IQR of model's forward passes in miliseconds
		'''
		# train_time_mean = {key: statistics.mean(self.train_time_dict[key]) for key in self.train_time_dict}
		# train_time_sd = {key: statistics.stdev(self.train_time_dict[key]) * np.sqrt(len(self.test_loader)/self.config.dataloader.batch_size) 
		# 		   		for key in self.train_time_dict}
		test_time_median = {key: np.median(self.test_time_dict[key])*1000 for key in self.test_time_dict}
		test_time_iqr = {key: iqr(self.test_time_dict[key])*1000 for key in self.test_time_dict}
		return test_time_median, test_time_iqr #, train_time_mean, train_time_sd
	
	def lrp(self):
		'''
		Returns the LRP of the model computed on the first 1000 test samples.
		'''
		R_ins = []
		inputs = []
		R_outs = []
		self.model.eval()
		# Iterate over DataLoader and process only the first 1000 samples.
		for i, (x, _) in enumerate(tqdm(self.test_loader)):
			x = x.to(device, non_blocking=True)
			x.requires_grad_()
			output = self.model(x)
			R_out = output.sum()
			R_out.backward()
			R_in = x * x.grad
			inputs.append(x.detach().cpu().numpy())
			R_ins.append(R_in.detach().cpu().numpy())
			R_outs.append(R_out.item())
		diffs = np.abs([i - j.sum() for i, j in zip(R_outs, R_ins)])
		print(f"R_out - R_in conservation difference: {diffs.mean():.3f} +- {diffs.std():.3f}")
		return np.concatenate(inputs, axis=0), np.concatenate(R_ins, axis=0)

class InferenceForClassification(Inference):
	def run_inference(self, partial=False):
		self.model.eval()
		ys, y_hats = [], []
		logits = []
		time_dict = {'LD': [], 'FWD': []}
		with torch.inference_mode():
			END_LD = time.time()
			for idx, (x, y) in enumerate(tqdm(self.test_loader)):
				x, y = x.to(device, non_blocking=True), y[:,-1].to(device, non_blocking=True) # take the last time step
				LD_FWD = time.time()
				logit = self.model(x)
				logits.append(logit)
				y_hat = torch.argmax(logit, dim=1)
				FWD_END = time.time() #use time.perf_counter() for more accurate results
				ys.append(y)
				y_hats.append(y_hat)
				time_dict['LD'].append(LD_FWD - END_LD)
				time_dict['FWD'].append(FWD_END - LD_FWD)
				if partial and idx >= 5000: break
				END_LD = time.time()
		self.ys = torch.cat(ys).cpu().numpy()
		self.y_hats = torch.cat(y_hats).cpu().numpy()
		self.logits = torch.cat(logits).cpu().numpy()
		self.test_time_dict =  time_dict


if __name__ == '__main__':
	model_dir = 'outputs/2024-07-18/11-23-09_dat:nason_mod:ssm'
	inference = Inference(model_dir)
	print_config(inference.config)
	inference.run_inference()
