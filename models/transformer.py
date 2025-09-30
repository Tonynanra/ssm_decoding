import torch
from torch import nn
import math

class TFModel(nn.Module):
	def __init__(self, d_input, d_latent, d_output, num_layers, num_heads, dropout_probs, seq_len, **kwargs):
		super().__init__()
		self.in_proj = nn.Linear(d_input, d_latent)
		self.pos_embed = PositionalEncoding(d_latent, dropout_probs, seq_len)
		self.TF = nn.Sequential(*[EncoderLayer(d_latent, num_heads, dropout_probs) for _ in range(num_layers)])
		self.out_proj = nn.Linear(d_latent, d_output)
	
	def forward(self, x):
		x = self.in_proj(x)
		x = self.pos_embed(x)
		x = self.TF(x)
		x = self.out_proj(x)
		return x[:, -1]

class PositionalEncoding(nn.Module):
	def __init__(self, emb_size: int, dropout: float, seq_len):
		super(PositionalEncoding, self).__init__()
		den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
		pos = torch.arange(0, seq_len).unsqueeze(1)
		pos_embedding = torch.zeros((seq_len, emb_size))
		pos_embedding[:, 0::2] = torch.sin(pos * den)
		pos_embedding[:, 1::2] = torch.cos(pos * den)
		pos_embedding = pos_embedding.unsqueeze(0)  # Shape: (1, maxlen, emb_size)
		self.dropout = nn.Dropout(dropout)
		self.register_buffer('pos_embedding', pos_embedding)
	
	def forward(self, token_embedding):
		x = token_embedding + self.pos_embedding[:, :token_embedding.size(1), :]
		return self.dropout(x)

class EncoderLayer(nn.Module):
	def __init__(self, embed_dim, num_heads, dropout_probs):
		super().__init__()
		self.attention = MHABlock(embed_dim, num_heads, dropout_probs)
		self.norm1 = nn.LayerNorm(embed_dim)
		self.ffn = FFNBlock(embed_dim, dropout_probs)
		self.norm2 = nn.LayerNorm(embed_dim)
	
	def forward(self, x):
		x = self.norm1(x + self.attention(x))
		x = self.norm2(x + self.ffn(x))
		return x

class MHABlock(nn.Module):
	def __init__(self, embed_dim, num_heads, dropout_probs):
		super().__init__()
		self.num_heads = num_heads
		self.head_dim = embed_dim // num_heads
		self.W_q = nn.Linear(embed_dim, embed_dim)
		self.W_k = nn.Linear(embed_dim, embed_dim)
		self.W_v = nn.Linear(embed_dim, embed_dim)
		self.softmax = nn.Softmax(dim=-1)
		self.dropout = nn.Dropout(dropout_probs)

	def forward(self, x):
		batch_size, seq_len, embed_dim = x.size()

		def split_heads(input):
			input = input.view(batch_size, seq_len, self.num_heads, self.head_dim)
			return input.transpose(1, 2)  # Shape: (batch_size, num_heads, seq_len, head_dim)

		q, k, v = map(split_heads, (self.W_q(x), self.W_k(x), self.W_v(x)))

		scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
		attention = self.softmax(scores)
		output = (attention @ v).transpose(1, 2).contiguous()
		output = output.view(batch_size, seq_len, self.num_heads * self.head_dim)
		return output

class FFNBlock(nn.Module):
	def __init__(self, embed_dim, dropout_probs):
		super().__init__()
		self.linear1 = nn.Linear(embed_dim, embed_dim * 4)
		self.activation = nn.GELU()
		self.linear2 = nn.Linear(embed_dim * 4, embed_dim)
		self.dropout = nn.Dropout(dropout_probs)
	
	def forward(self, x):
		x = self.linear1(x)
		x = self.activation(x)
		x = self.linear2(x)
		x = self.dropout(x)
		return x
