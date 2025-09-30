import torch
from torch import nn
import numpy as np

class Pearsonr(nn.Module):
	def __init__(self, reduce='mean'):
		super(Pearsonr, self).__init__()
		self.reduce = reduce

	def forward(self, x, y):
		'''
		x: a tensor of sequence data in the shape of (batch_size, seq_len, num_features)
		y: a tensor of sequence data with the same shape as x
		Returns: if reduce is mean, returns the mean of the correlation coefficients across all features and batches,
				 otherwise returns a correlation tensor in the shape of (batch_size, num_features)
		'''
		x_mean_sub = x - torch.mean(x, dim=1, keepdim=True)
		y_mean_sub = y - torch.mean(y, dim=1, keepdim=True)
		x_norm = torch.norm(x_mean_sub, dim=1)
		y_norm = torch.norm(y_mean_sub, dim=1)
		sum_prod = torch.sum(x_mean_sub * y_mean_sub, dim=1)
		corr = sum_prod / (x_norm * y_norm)
		corr = torch.where(torch.isnan(corr), torch.zeros_like(corr), corr)

		# Return mean if reduce is mean
		if self.reduce == 'mean':
			return torch.mean(corr)
		else:
			return corr

class CorrelationPenalty(nn.Module):
	"""
	Module to compute the correlation penalty term of the modified loss function described in Costello et al. (2023).
	"""
	def __init__(self):
		super(CorrelationPenalty, self).__init__()

	def forward(self, y_pred):
		"""
		Computes the correlation penalty term, considering the batch dimension and num_samples.

		Args:
			y_pred (torch.Tensor): Predicted positions and velocities, shape [batch_size, num_samples, num_features].

		Returns:
			torch.Tensor: Scalar tensor representing the averaged correlation penalty.
		"""
		_, num_samples, num_features = y_pred.size()  # Unpack dimensions

		# Center y_pred by subtracting the mean over num_samples for each feature in each batch
		mean_y_pred = y_pred.mean(dim=1, keepdim=True)  # Shape: [batch_size, 1, num_features]
		centered_y_pred = y_pred - mean_y_pred  # Shape: [batch_size, num_samples, num_features]

		# Compute covariance matrices for each batch using einsum
		# Shape: [batch_size, num_features, num_features]
		cov_matrices = torch.einsum('bni,bnj->bij', centered_y_pred, centered_y_pred) / (num_samples - 1)

		# Compute standard deviations for each feature in each batch
		variances = cov_matrices.diagonal(dim1=-2, dim2=-1)  # Shape: [batch_size, num_features]
		stddevs = torch.sqrt(variances)

		# Compute outer product of standard deviations for normalization using einsum
		stddevs_outer = torch.einsum('bi,bj->bij', stddevs, stddevs)  # Shape: [batch_size, num_features, num_features]

		# Compute correlation matrices
		corr_matrices = cov_matrices / (stddevs_outer + 1e-8)  # Shape: [batch_size, num_features, num_features]

		# Clamp correlations to the range [-1, 1] for numerical stability
		corr_matrices = torch.clamp(corr_matrices, -1.0, 1.0)

		# Take absolute value of the correlation matrices
		abs_corr_matrices = corr_matrices.abs()  # Shape: [batch_size, num_features, num_features]

		# Sum the absolute correlations over the upper triangle (excluding the diagonal)
		triu_indices = torch.triu_indices(num_features, num_features, offset=1)
		penalties_per_batch = abs_corr_matrices[:, triu_indices[0], triu_indices[1]].sum(dim=1)  # Shape: [batch_size]

		# Average the penalties across the batch
		penalty = penalties_per_batch.mean()  # Scalar

		return penalty

class ModMSELoss(nn.Module):
	'''
	Modified MSE loss function that includes a correlation penalty term.
	See Costello et al. (2023) for details.
	'''
	def __init__(self, k=1):
		super(ModMSELoss, self).__init__()
		self.mse_fn = nn.MSELoss()
		self.correlation_penalty = CorrelationPenalty()
		self.k = k

	def forward(self, y_pred, y_true):
		mse_loss = self.mse_fn(y_pred, y_true)
		penalty = self.correlation_penalty(y_pred) if y_pred.dim() == 3 else 0
		total_loss = mse_loss + self.k * penalty
		return total_loss

def nrmse(ys, y_hats, reduce='mean'):
	'''
	ys: a ndarray of true values in the shape of (seq_len, num_features)
	y_hats: a ndarray of predicted values with the same shape as y
	returns: normalized root mean squared error for each feature (then reduced by mean)
	'''
	rmse = np.sqrt(np.mean((ys - y_hats)**2, axis=0))
	sd = np.std(ys, axis=0)
	nrmse = rmse / sd
	if reduce == 'mean':
		return np.mean(nrmse)
	else:
		return nrmse


if __name__ == '__main__':
	from scipy.stats import pearsonr
	x = torch.randn(3, 100, 3)
	y = torch.randn(3, 100, 3)
	corr_hat = Pearsonr(reduce='mean')(x, y)
	corr = torch.zeros(x.shape[0], x.shape[2], dtype=torch.float32)
	for i in range(x.shape[0]):
		for j in range(x.shape[2]):
			corr[i, j] = torch.tensor([pearsonr(x[i, :, j], y[i, :, j])[0]])
	corr = corr.mean()
	print(f"Diff: {(corr_hat - corr)}")
	corr = pearsonr(x, y, axis=1)
	print(corr[0].mean() - corr_hat)

	# Example usage
	batch_size = 32   # Number of batches
	num_samples = 100  # Number of samples per batch
	num_features = 10  # Number of output variables (e.g., number of fingers * 2)

	# Random predictions and true values
	y_pred = torch.randn(batch_size, num_samples, num_features, requires_grad=True)
	y_true = torch.randn(batch_size, num_samples, num_features)

	# Hyperparameter for correlation penalty
	k = 0.1

	# Initialize the standard MSE loss function
	mse_loss_fn = nn.MSELoss()

	# Initialize the correlation penalty module
	correlation_penalty = CorrelationPenalty()

	# Compute MSE loss
	# Reshape y_pred and y_true to merge batch and num_samples dimensions for MSELoss
	y_pred_flat = y_pred.view(batch_size * num_samples, num_features)
	y_true_flat = y_true.view(batch_size * num_samples, num_features)
	mse_loss = mse_loss_fn(y_pred_flat, y_true_flat)

	# Compute correlation penalty
	penalty = correlation_penalty(y_pred)
		
