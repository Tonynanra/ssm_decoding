'''
Published in "Real-time brain-machine interface in non-human primates achieves 
    high-velocity prosthetic finger movements using a shallow feedforward neural network decoder"
    by Willsey et al.(2022)
Code adapted from https://github.com/chesteklab/willseyetal2022
'''

import torch.nn as nn
import torch.nn.functional as F

# Helper Function
def flatten(x, start_dim=1, end_dim=-1):
    return x.flatten(start_dim=start_dim, end_dim=end_dim)


# Definition of the neural network 
class FC4L256Np05_CNN1L16N_SBP(nn.Module):
    def __init__(self, d_input, hidden_size, seq_len, ConvSizeOut, d_output, dropout_probs=0.5):
        super().__init__()
        # assign layer objects to class attributes
        self.bn0 = nn.BatchNorm1d(d_input)
        self.cn1 = nn.Conv1d(seq_len, ConvSizeOut, 1, bias=True)
        self.bn1 = nn.BatchNorm1d(d_input * ConvSizeOut)
        self.fc1 = nn.Linear(d_input * ConvSizeOut, hidden_size)
        self.do1 = nn.Dropout(dropout_probs)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.do2 = nn.Dropout(dropout_probs)
        self.bn3 = nn.BatchNorm1d(hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.do3 = nn.Dropout(dropout_probs)
        self.bn4 = nn.BatchNorm1d(hidden_size)
        self.fc4 = nn.Linear(hidden_size, d_output)


    def forward(self, x):
        # forward always defines connectivity
        x = x.permute(0, 2, 1)
        x = self.bn0(x)
        x = self.cn1(x.permute(0, 2, 1))
        x = F.relu(self.bn1(flatten(x)))
        x = F.relu(self.bn2(self.do1(self.fc1(x))))
        x = F.relu(self.bn3(self.do2(self.fc2(x))))
        x = F.relu(self.bn4(self.do3(self.fc3(x))))
        scores = self.fc4(x)
        return scores
