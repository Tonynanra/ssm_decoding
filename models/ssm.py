from transformers import MambaConfig
from transformers.models.mamba.modeling_mamba import MambaMixer
from mamba_ssm import Mamba
from torch import nn
from mamba_lrp.model.mamba_huggingface import ModifiedMambaMixer
import torch

class Thalamba(nn.Module):
	def __init__(self,
			  	 *, 
				 d_input, 
				 d_output, 
				 d_latent, 
				 d_state, 
				 num_blocks, 
				 pre_norm, 
				 post_norm, 
				 dropout_probs, 
				 **kwargs):
		super().__init__()
		self.in_proj = nn.Linear(d_input, d_latent)
		self.dropout = nn.Dropout(dropout_probs, True)
		self.ssms = nn.ModuleList(ResidualBlock(d_latent, d_state, pre_norm, post_norm) for _ in range(num_blocks))
		self.output = nn.Linear(d_latent, d_output)
	
	def forward(self, x):
		'''
		Forward function of the top-level SSM model, ssm refer to the residual-Mamba blocks
		Args:
			x: Neural data tensor of shape (B, L, D_in)
		output: 
			Tensor of shape (B, L, D_out) during training 
			or (B, D_out) taking the last time step during inference
		'''
		x = self.dropout(self.in_proj(x))
		for ssm in self.ssms:
			x = ssm(x)
		x = self.output(x)
		if not self.training:
			x = x[:, -1]
		return x

class ThalambaLRP(Thalamba):
	def __init__(self, num_blocks, **kwargs):
		super().__init__(num_blocks=num_blocks, **kwargs)
		self.ssms = nn.ModuleList(LRPResidualBlock(**kwargs) for _ in range(num_blocks))

class ThalambaLRPForClassification(ThalambaLRP):
	def __init__(self, num_blocks, **kwargs):
		super().__init__(num_blocks=num_blocks, **kwargs)
		self.output = nn.Linear(kwargs.pop('d_latent'), 12)
	
	def forward(self, x):
		x = super().forward(x)
		if self.training:
			x = x.permute(0,2,1).squeeze(axis=1)
		else: x = x.squeeze()
		return x

		
class ResidualBlock(nn.Module):
	def __init__(self, d_latent, d_state, pre_norm=True, post_norm=True):
		super().__init__()
		self.layer = Mamba(d_latent, d_state, use_fast_path=True)
		if pre_norm:
			self.pre_norm = nn.LayerNorm(d_latent)
			
		if post_norm:
			self.post_norm = nn.LayerNorm(d_latent)
	
	def forward(self, x):
		'''
		Forward function of the residual-Mamba block, layer refers to the Mamba block
		'''
		x_res = x.clone()
		if hasattr(self, 'pre_norm'):
			x = self.pre_norm(x)
		x = self.layer(x)
		x = x + x_res
		if hasattr(self, 'post_norm'):
			x = self.post_norm(x)
		return x

class LRPResidualBlock(ResidualBlock):
	def __init__(self, d_latent, d_state, pre_norm=True, post_norm=True, **kwargs):
		super().__init__(d_latent, d_state, pre_norm=pre_norm, post_norm=post_norm)
		hf_config = MambaConfig(hidden_size=d_latent, state_size=d_state)
		self.layer = ModifiedMambaMixer(MambaMixer(hf_config, -1))
	
