import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from utils.train import process_config, print_config
from utils.config import instantiate
import torch
import gc
from torch.utils.data import Subset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import train_test_split
import re
import pickle
from utils import registry
from tqdm import tqdm
import logging
from torchsummary import summary
import os

@hydra.main(config_path='configs', config_name='config.yaml')
def main(config: OmegaConf):
	"""
	Entry point for training. Handles config resume logic, seeding, data
	loading, model/loss/optimizer/scheduler instantiation, and kicks off
	the train loop.
	"""
	# If run is resuming from a checkpoint, replace config with the one stored in checkpoint
	if config.resume_from is not None:
		ckpt = torch.load(config.resume_from)
		config_new = ckpt['config']
		config_new.resume_from = config.resume_from
		config_new.trainer.additional_epochs = config.trainer.additional_epochs
		config = config_new
		del ckpt
	
	# Process config
	config = process_config(config)

	# Set seed to either a random number or the number specified in the config
	if config.seed == 'random':
		config.seed = torch.randint(0, 65536, (1,)).item()
	torch.manual_seed(config.seed)

	# Instantiate dataset & dataloader
	dataset = instantiate(registry.dataset, config.dataset)
	dataset_idx = list(range(len(dataset)))
	train_idx, test_idx = train_test_split(dataset_idx, test_size=config.dataset.test_size, random_state=config.seed, shuffle=False)
	train_set, test_set = Subset(dataset, train_idx), Subset(dataset, test_idx)
	del dataset, dataset_idx, train_idx, test_idx
	train_loader = DataLoader(train_set, **config.dataloader,
							  shuffle=True,
							  persistent_workers=(config.dataloader.num_workers > 0),
							  pin_memory=True)
	test_loader = DataLoader(test_set, **config.dataloader,
							 shuffle=False,
							 persistent_workers=(config.dataloader.num_workers > 0),
							 pin_memory=True)
	d_input = train_set[0][0].shape[-1]
	d_output = train_set[0][1].shape[-1]

	# model, loss, optimizer, scheduler
	model = instantiate(registry.model, config.model, d_input=d_input, d_output=d_output, seq_len=config.dataset.seq_len).to(device)
	loss_fn = instantiate(registry.loss, config.loss).to(device)
	optimizer = instantiate(registry.optimizer, config.optimizer, model.parameters())

	# Currently only One-cycle LR scheduler is supported
	if config.scheduler._name_ == 'one_cycle':
		scheduler = instantiate(registry.scheduler, config.scheduler, optimizer, epochs=config.trainer.max_epochs, steps_per_epoch=len(train_loader))
	
	# Train! 
	time_dict = train(config, train_loader, test_loader, model, loss_fn, optimizer, scheduler)
	with open("train_time_dict.pkl", 'wb') as f:
		pickle.dump(time_dict, f)



def train(config, train_loader, test_loader, model, loss_fn, optimizer, scheduler):
	"""
	Execute the full training and validation loop, log metrics, and save checkpoints.

	Parameters:
		config (OmegaConf): Hydra configuration with dataset, model, trainer settings.
		train_loader (DataLoader): DataLoader for the training set.
		test_loader (DataLoader): DataLoader for the validation/test set.
		model (torch.nn.Module): The neural network to train.
		loss_fn (torch.nn.Module): Loss function.
		optimizer (torch.optim.Optimizer): Optimizer for training.
		scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.

	Returns:
		dict: Mapping of timing phases to lists of timing measurements.
			  Keys are 'LD' (data load), 'FWD' (forward pass), 
			  'BWD' (backward pass), and 'GRAD' (gradient update).
	"""

	# Find the output directory created by Hydra
	output_dir = HydraConfig.get().runtime.output_dir
	final_folder = os.path.basename(output_dir)
	pattern = re.compile(r'^\d{2}-\d{2}-\d{2}_dat:[a-zA-Z0-9_]+_mod:[a-zA-Z0-9_]+$')
	# Rename it to datetime_dat:dataset_mod:model
	if pattern.match(final_folder):
		parts = final_folder.split('_')
		new_folder_name = f"{parts[0]}_dat:{config.dataset._name_}_mod:{config.model._name_}"
		new_output_dir = os.path.join(os.path.dirname(output_dir), new_folder_name)
		os.rename(output_dir, new_output_dir)
		output_dir = new_output_dir
	else:
		raise ValueError("The directory path does not match the expected pattern.")
	
	logger = logging.getLogger(__name__)

	# If run is resuming from a checkpoint, load the checkpoint
	if config.resume_from is not None:
		best_checkpoint = torch.load(config.resume_from)
		model.load_state_dict(best_checkpoint['model_state_dict'])
		optimizer.load_state_dict(best_checkpoint['optimizer_state_dict'])
		scheduler.load_state_dict(best_checkpoint['scheduler_state_dict'])
		start_epoch = best_checkpoint['epoch'] + 1
		best_loss = best_checkpoint['best_loss']
		logger.info(f"Resuming training from checkpoint at {config.resume_from}")

	else:
		start_epoch = 0
		best_loss = float('inf')
		logger.info("No resume_from attribute found in config. Starting training from scratch.")

	# Check whether we are training additional epochs beyond max_epochs
	if config.trainer.additional_epochs is not None:
		if scheduler.last_epoch < scheduler.total_steps:
			raise NotImplementedError("Adding additional epochs to an interrupted training session is not supported.")
		scheduler = instantiate(registry.scheduler, config.scheduler, optimizer, epochs=config.trainer.additional_epochs, steps_per_epoch=len(train_loader))
		total_epochs = config.trainer.max_epochs + config.trainer.additional_epochs
	else:
		total_epochs = config.trainer.max_epochs


	# Initialize evaluation metrics
	eval_fns = registry.loss
	for fn in eval_fns:
		eval_fns[fn] = instantiate(registry.loss, fn)

	# Desend into the output directory, setup folder structure
	os.chdir(output_dir)
	os.makedirs(os.path.abspath("checkpoints"), exist_ok=True)
	if 'best_checkpoint' in locals(): torch.save(best_checkpoint, os.path.abspath("checkpoints/best.pth"))	
	# Initialize tensorboard for logging
	writer = SummaryWriter(f'runs/data:{config.dataset._name_}_model:{config.model._name_}')
	# Print config and model details
	print_config(config)
	logger.info(summary(model, next(iter(train_loader))[0], batch_dim=0, device=device))
	logger.info(f"Training started")
	

	time_dict_total = {'LD': [], 'FWD': [], 'BWD': [], 'GRAD': []}
	num_iters = 0
	# Training loop
	for epoch in range(start_epoch, total_epochs):
		# Training
		model.train()
		train_loss = 0.0
		# time_dict = {'LD': [], 'FWD': [], 'BWD': [], 'GRAD': []}
		# END_LD = time.time()
		for batch_idx, (x, y) in enumerate(tqdm(train_loader)):
			x = x.to(device, non_blocking=True)
			if config.model._name_ in ['ssm', 'thalamba_lrp', "thalamba_lrp_classifier"]:	# baseline models train on one timepoint, Mamba trains on full sequence
				y = y.to(device, non_blocking=True)
			else:
				y = y[:,-1].to(device, non_blocking=True)
			optimizer.zero_grad()
			# LD_FWD = time.time()
			output = model(x)
			# FWD_BWD = time.time()
			loss = loss_fn(output, y)
			loss.backward()
			# BWD_GRAD = time.time()
			grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.trainer.max_grad_norm)
			optimizer.step()
			scheduler.step()
			# GRAD_END = time.time()
			train_loss += loss.item()
			num_iters += 1
			# time_dict['LD'].append(LD_FWD - END_LD)
			# time_dict['FWD'].append(FWD_BWD - LD_FWD)
			# time_dict['BWD'].append(BWD_GRAD - FWD_BWD)
			# time_dict['GRAD'].append(GRAD_END - BWD_GRAD)
			# END_LD = time.time()
		train_loss /= len(train_loader)
		# for key in time_dict: 
			# time_dict[key] = statistics.mean(time_dict[key])
			# time_dict_total[key].append(time_dict[key])
			
		# Validation
		model.eval()
		val_loss = 0.0
		eval_results = {}
		outputs, targets = [], []
		gc.collect()
		with torch.inference_mode():
			for batch_idx, (x, y) in enumerate(tqdm(test_loader)):
				x, y = x.to(device, non_blocking=True), y[:,-1].to(device, non_blocking=True) # Only last timestep for evaluation
				output = model(x)
				outputs.append(output.cpu())
				targets.append(y.cpu())
				loss = loss_fn(output, y) 
				val_loss += loss.item()
			val_loss /= len(test_loader)
			outputs = torch.cat(outputs, dim=0)[None,...]
			targets = torch.cat(targets, dim=0)[None,...]
			for fn in eval_fns:
				eval_results[fn] = eval_fns[fn](outputs, targets)
		
		# Logging
		log_message = (
			'Epoch: [{0}][{1}/{2}]  '
			'Train_Loss: {train_loss:.4f}  '
			'Eval_loss: {val_loss:.4f}  '
			'Grad: {grad_norm:.4f}  '
			'LR: {lr:.8f}  '
		).format(epoch, num_iters, config.trainer.max_epochs*len(train_loader), 
					train_loss=train_loss,
					val_loss=val_loss,
					grad_norm=grad_norm,
					lr=scheduler.get_last_lr()[0])
		for eval in eval_results:
			log_message += f"{eval}: {eval_results[eval]:.4f}  "
		logger.info(log_message)
		# logger.info(f"Time(s): loading: {time_dict['LD']:.4e},  forward: {time_dict['FWD']:.4e},  backward: {time_dict['BWD']:.4e},  grad: {time_dict['GRAD']:.4e}")
		
		# Log to tensorboard
		writer.add_scalar("Loss/Training Loss", train_loss, num_iters)
		writer.add_scalar("Loss/Validation Loss", val_loss, num_iters)
		writer.add_scalar("Loss/Grad Norm", grad_norm, num_iters)
		for eval in eval_results:
			writer.add_scalar(f"Evals/{eval}", eval_results[eval], num_iters)
		
		# Save the final model into a checkpoint
		last_checkpoint = {
			'config': config,
			'epoch': epoch,
			'model_state_dict': model.state_dict(),
			'optimizer_state_dict': optimizer.state_dict(),
			'scheduler_state_dict': scheduler.state_dict(),
			'best_loss': val_loss
		}
		torch.save(last_checkpoint, os.path.abspath(f"checkpoints/last.pth"))
		
		# Save the model with best validation loss into a checkpoint
		if val_loss < best_loss:
			best_loss = val_loss
			best_checkpoint = last_checkpoint
			torch.save(best_checkpoint, os.path.abspath("checkpoints/best.pth"))
			logger.info(f"Saving new best checkpoint to best.pth")
	print(f"Outputs saved in {HydraConfig.get().runtime.output_dir}")
	return time_dict_total

if __name__ == '__main__':
	device = 'cuda'
	torch.backends.cudnn.enabled = True
	torch.backends.cudnn.benchmark = True
	torch.backends.cuda.matmul.allow_tf32 = True
	torch.backends.cudnn.allow_tf32 = True
	main()