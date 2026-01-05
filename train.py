"""
Training script for RW-CD
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
import numpy as np
from tqdm import tqdm

from models.egnn import EGNN
from models.diffusion import DiffusionProcess
from models.constraints import PhysicsConstraints
from utils.dataset import create_dataloader, create_synthetic_data


class EMA:
    """Exponential Moving Average for model parameters."""
    
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """Update shadow parameters."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + \
                                   (1 - self.decay) * param.data
    
    def apply_shadow(self):
        """Apply shadow parameters to model."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """Restore original parameters."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class Trainer:
    """Trainer for RW-CD."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model
        self.model = EGNN(
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_rbf=args.num_rbf,
            cutoff=args.cutoff,
            node_feat_dim=args.node_feat_dim,
            time_dim=args.time_dim
        ).to(self.device)
        
        # Diffusion process
        self.diffusion = DiffusionProcess(T=args.num_timesteps, schedule='cosine')
        
        # Physics constraints (for regularization)
        self.constraints = PhysicsConstraints(
            target_bond_length=args.target_bond_length,
            excluded_volume_radius=args.excluded_volume_radius,
            bending_stiffness=args.bending_stiffness
        )
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay
        )
        
        # EMA
        self.ema = EMA(self.model, decay=args.ema_decay)
        
        # Data loader
        self.train_loader = create_dataloader(
            args.data_path,
            topology_type=args.topology_type,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers
        )
        
        # Tensorboard
        self.writer = SummaryWriter(log_dir=args.log_dir)
        
        # Training state
        self.global_step = 0
        self.epoch = 0
    
    def train_step(self, batch):
        """Single training step."""
        self.model.train()
        
        # Move to device
        x_0 = batch['coordinates'].to(self.device)
        node_feat = batch['node_features'].to(self.device)
        edge_index = batch['edge_index'].to(self.device)
        
        batch_size = x_0.shape[0]
        
        # Sample timesteps
        t = torch.randint(0, self.diffusion.T, (batch_size,), device=self.device)
        
        # Forward diffusion
        x_t, noise = self.diffusion.q_sample(x_0, t)
        
        # Predict noise
        noise_pred = self.model(x_t, t, node_feat, edge_index)
        
        # Compute loss
        loss_diffusion = F.mse_loss(noise_pred, noise)
        
        # Physics regularization (optional)
        if self.args.physics_reg_weight > 0:
            # Predict x_0
            alpha_bar = self.diffusion.schedule.alpha_bar.to(self.device)[t].view(-1, 1, 1)
            x_0_pred = (x_t - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
            
            # Compute physics energy
            energy = self.constraints.total_energy(
                x_0_pred, edge_index, batch['topology_type'],
                bond_weight=1.0, bending_weight=0.1, ev_weight=0.5
            )
            loss_physics = energy.mean()
        else:
            loss_physics = torch.tensor(0.0, device=self.device)
        
        # Total loss
        loss = loss_diffusion + self.args.physics_reg_weight * loss_physics
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
        
        self.optimizer.step()
        
        # Update EMA
        self.ema.update()
        
        return {
            'loss': loss.item(),
            'loss_diffusion': loss_diffusion.item(),
            'loss_physics': loss_physics.item()
        }
    
    def train_epoch(self):
        """Train for one epoch."""
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch in pbar:
            metrics = self.train_step(batch)
            
            # Log
            self.writer.add_scalar('train/loss', metrics['loss'], self.global_step)
            self.writer.add_scalar('train/loss_diffusion', metrics['loss_diffusion'], self.global_step)
            self.writer.add_scalar('train/loss_physics', metrics['loss_physics'], self.global_step)
            
            # Update progress bar
            pbar.set_postfix(metrics)
            
            self.global_step += 1
            
            # Save checkpoint
            if self.global_step % self.args.save_interval == 0:
                self.save_checkpoint()
        
        self.epoch += 1
    
    def train(self):
        """Main training loop."""
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.args.num_epochs):
            self.train_epoch()
        
        # Final save
        self.save_checkpoint(final=True)
        
        print("Training complete!")
    
    def save_checkpoint(self, final=False):
        """Save checkpoint."""
        # Apply EMA for saving
        self.ema.apply_shadow()
        
        checkpoint = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'ema': self.ema.shadow,
            'global_step': self.global_step,
            'epoch': self.epoch,
            'args': self.args
        }
        
        if final:
            path = os.path.join(self.args.checkpoint_dir, 'final_model.pt')
        else:
            path = os.path.join(self.args.checkpoint_dir, f'checkpoint_step_{self.global_step}.pt')
        
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")
        
        # Restore original parameters
        self.ema.restore()


def main():
    parser = argparse.ArgumentParser(description='Train RW-CD')
    
    # Model
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=8)
    parser.add_argument('--num_rbf', type=int, default=64)
    parser.add_argument('--cutoff', type=float, default=1.2)
    parser.add_argument('--node_feat_dim', type=int, default=5)
    parser.add_argument('--time_dim', type=int, default=256)
    
    # Diffusion
    parser.add_argument('--num_timesteps', type=int, default=1000)
    
    # Physics constraints
    parser.add_argument('--target_bond_length', type=float, default=0.28)
    parser.add_argument('--excluded_volume_radius', type=float, default=0.35)
    parser.add_argument('--bending_stiffness', type=float, default=1.0)
    parser.add_argument('--physics_reg_weight', type=float, default=0.01)
    
    # Training
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Data
    parser.add_argument('--data_path', type=str, default='data/polymer_data.npz')
    parser.add_argument('--topology_type', type=str, default='linear', 
                       choices=['linear', 'cyclic', 'branched'])
    
    # Logging
    parser.add_argument('--log_dir', type=str, default='logs')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--save_interval', type=int, default=10000)
    
    args = parser.parse_args()
    
    # Create synthetic data if not exists
    if not os.path.exists(args.data_path):
        print(f"Creating synthetic data at {args.data_path}")
        os.makedirs(os.path.dirname(args.data_path), exist_ok=True)
        create_synthetic_data(
            n_samples=10000,
            n_nodes=50,
            topology_type=args.topology_type,
            save_path=args.data_path
        )
    
    # Train
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
