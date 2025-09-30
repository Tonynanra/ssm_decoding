import torch
import torch.nn as nn

class RNNBase(nn.Module):
	"""
	A wrapper module for Vanilla RNN, GRU, and LSTM, with a linear projection at the end
	"""
	def __init__(self, d_input, d_latent, d_output, dropout_probs, **kwargs):
		super().__init__()
		self.in_proj = nn.Linear(d_input, d_latent)
		self.dropout = nn.Dropout(dropout_probs, True)
		self.rnn = None
		self.fc = nn.Linear(d_latent, d_output)

	def forward(self, x):
		"""
		Args:
			x: Neural data tensor of shape (B, L, D_in)
		Returns:
			out: Output tensor of shape (B, D_out) taken the last time step

		"""
		out = self.dropout(self.in_proj(x))
		out, _ = self.rnn(out) # shape: (B, L, H)
		out = self.fc(out)   # shape: (B, L, D_out)
		out = out[:, -1]     # Take the last time step
		return out
	
class RNN(RNNBase):
	def __init__(self, d_input, d_latent, d_output, num_layers, **kwargs):
		super().__init__(d_input, d_latent, d_output, **kwargs)
		self.rnn = nn.RNN(d_latent, d_latent, num_layers, batch_first=True, nonlinearity='relu')

class LSTM(RNNBase):
	def __init__(self, d_input, d_latent, d_output, num_layers, **kwargs):
		super().__init__(d_input, d_latent, d_output, **kwargs)
		self.rnn = nn.LSTM(d_latent, d_latent, num_layers, batch_first=True)

class GRU(RNNBase):
	def __init__(self, d_input, d_latent, d_output, num_layers, **kwargs):
		super().__init__(d_input, d_latent, d_output, **kwargs)
		self.rnn = nn.GRU(d_latent, d_latent, num_layers, batch_first=True)


if __name__ == '__main__':
	from torchsummary import summary
	rnn = LSTM(10, 20, 2, 2, 'rnn')
	print(summary(rnn, (5, 10), device='cpu'))
