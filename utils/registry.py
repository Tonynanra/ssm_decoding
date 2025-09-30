"""Registry for mapping class names to python class paths. Adapted from https://github.com/state-spaces/s4/blob/main/src/utils/registry.py"""

dataset = {
	"nlb_rtt": "data.nlb_rtt.dataset.NLBRTTDataset",
	'nlb_maze': 'data.nlb_maze.dataset.NLBMazeDataset',
	'nason': 'data.nason.dataset.Nason2021Dataset',
	'cnpl_big': 'data.cnpl_big.dataset.CNPLBigDataset',
	'nason_masked': 'data.nason.dataset.MaskedNason2021Dataset',
	'emg': 'data.emg.dataset.EMGDataset',
	'matteo_emg': 'data.matteo_emg.dataset.MatteoEMGDataset',
	'vaskov_emg': 'data.vaskov_emg.dataset.VaskovEMGDataset',
}


model = {
	'rnn': 'models.rnn.RNN',
	'lstm': 'models.rnn.LSTM',
	'gru': 'models.rnn.GRU',
	'ssm': 'models.ssm.Thalamba',
	'fnnwillsey': 'models.NNDecoders.FC4L256Np05_CNN1L16N_SBP',
	'tfm': 'models.transformer.TFModel',
	'thalamba_lrp': 'models.ssm.ThalambaLRP',
	'thalamba_lrp_classifier': 'models.ssm.ThalambaLRPForClassification',

}

loss = {
	'mse': 'torch.nn.MSELoss',
	'corr': 'metrics.metrics.Pearsonr',
	'mod_mse': 'metrics.metrics.ModMSELoss',
}

optimizer = {
	"adam":    "torch.optim.Adam",
	"adamw":   "torch.optim.AdamW",
	"rmsprop": "torch.optim.RMSprop",
	"sgd":     "torch.optim.SGD",
	"lamb":    "src.utils.optim.lamb.JITLamb",
}

scheduler = {
	"plateau":         "torch.optim.lr_scheduler.ReduceLROnPlateau",
	"step":            "torch.optim.lr_scheduler.StepLR",
	"multistep":       "torch.optim.lr_scheduler.MultiStepLR",
	"cosine":          "torch.optim.lr_scheduler.CosineAnnealingLR",
	"one_cycle":       "torch.optim.lr_scheduler.OneCycleLR"
}


