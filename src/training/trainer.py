"""
Training pipeline for multi-modal user behavior analysis.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import wandb
from tqdm import tqdm
import os
from typing import Dict, List, Optional, Tuple, Any
import json
from datetime import datetime

from ..models.multimodal_fusion import MultiModalFusionNetwork, MultiTaskFusionNetwork
from ..data.data_models import BehaviorDataset
from .metrics import MetricsCalculator


class MultiModalTrainer:
    """Trainer class for multi-modal user behavior analysis."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        config: Dict[str, Any] = None,
        device: str = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config or {}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Move model to device
        self.model.to(self.device)
        
        # Initialize optimizer and scheduler
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        
        # Loss function
        self.criterion = nn.MSELoss()  # For regression tasks
        
        # Metrics calculator
        self.metrics_calculator = MetricsCalculator()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }
        
        # Setup logging
        self.writer = None
        if self.config.get('use_tensorboard', False):
            self.writer = SummaryWriter(log_dir=self.config.get('log_dir', 'runs'))
        
        if self.config.get('use_wandb', False):
            wandb.init(
                project=self.config.get('wandb_project', 'multimodal-behavior'),
                config=self.config
            )
    
    def _setup_optimizer(self) -> optim.Optimizer:
        """Setup optimizer based on config."""
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        learning_rate = self.config.get('learning_rate', 1e-4)
        weight_decay = self.config.get('weight_decay', 1e-5)
        
        if optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _setup_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Setup learning rate scheduler."""
        scheduler_name = self.config.get('scheduler', 'cosine').lower()
        
        if scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('num_epochs', 100)
            )
        elif scheduler_name == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('step_size', 30),
                gamma=self.config.get('gamma', 0.1)
            )
        elif scheduler_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=self.config.get('patience', 10),
                factor=self.config.get('factor', 0.5)
            )
        else:
            return None
    
    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(
                batch['text_features'],
                batch['visual_features'],
                batch['behavioral_features'],
                batch['demographic_features']
            )
            
            # Calculate loss
            if isinstance(outputs, dict):
                predictions = outputs['prediction']
            else:
                predictions = outputs
            
            loss = self.criterion(predictions.squeeze(), batch['targets'])
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            all_predictions.extend(predictions.squeeze().detach().cpu().numpy())
            all_targets.extend(batch['targets'].detach().cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
        
        # Calculate average loss and metrics
        avg_loss = total_loss / len(self.train_loader)
        metrics = self.metrics_calculator.calculate_metrics(
            np.array(all_targets), np.array(all_predictions)
        )
        
        return avg_loss, metrics
    
    def validate_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                outputs = self.model(
                    batch['text_features'],
                    batch['visual_features'],
                    batch['behavioral_features'],
                    batch['demographic_features']
                )
                
                # Calculate loss
                if isinstance(outputs, dict):
                    predictions = outputs['prediction']
                else:
                    predictions = outputs
                
                loss = self.criterion(predictions.squeeze(), batch['targets'])
                total_loss += loss.item()
                
                all_predictions.extend(predictions.squeeze().cpu().numpy())
                all_targets.extend(batch['targets'].cpu().numpy())
        
        # Calculate average loss and metrics
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.metrics_calculator.calculate_metrics(
            np.array(all_targets), np.array(all_predictions)
        )
        
        return avg_loss, metrics
    
    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Move batch to device."""
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
    
    def train(self, num_epochs: int = None) -> Dict[str, Any]:
        """Train the model."""
        num_epochs = num_epochs or self.config.get('num_epochs', 100)
        patience = self.config.get('patience', 20)
        early_stopping_counter = 0
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_loss, train_metrics = self.train_epoch()
            
            # Validate epoch
            val_loss, val_metrics = self.validate_epoch()
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Update training history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['train_metrics'].append(train_metrics)
            self.training_history['val_metrics'].append(val_metrics)
            
            # Logging
            self._log_epoch(epoch, train_loss, val_loss, train_metrics, val_metrics)
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint(is_best=True)
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1
            
            # Early stopping
            if early_stopping_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        print("Training completed!")
        return self.training_history
    
    def _log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float]
    ):
        """Log epoch results."""
        print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"Train Metrics: {train_metrics}")
        print(f"Val Metrics: {val_metrics}")
        
        # TensorBoard logging
        if self.writer is not None:
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            for metric_name, metric_value in train_metrics.items():
                self.writer.add_scalar(f'Train/{metric_name}', metric_value, epoch)
            for metric_name, metric_value in val_metrics.items():
                self.writer.add_scalar(f'Validation/{metric_name}', metric_value, epoch)
        
        # Weights & Biases logging
        if self.config.get('use_wandb', False):
            log_dict = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                **{f'train_{k}': v for k, v in train_metrics.items()},
                **{f'val_{k}': v for k, v in val_metrics.items()}
            }
            wandb.log(log_dict)
    
    def _save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_dir = self.config.get('checkpoint_dir', 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'training_history': self.training_history
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest_checkpoint.pth'))
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_checkpoint.pth'))
            print(f"Saved best model at epoch {self.current_epoch}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.training_history = checkpoint['training_history']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def evaluate(self, data_loader: DataLoader = None) -> Dict[str, float]:
        """Evaluate the model."""
        if data_loader is None:
            data_loader = self.test_loader
        
        if data_loader is None:
            raise ValueError("No data loader provided for evaluation")
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                batch = self._move_batch_to_device(batch)
                
                outputs = self.model(
                    batch['text_features'],
                    batch['visual_features'],
                    batch['behavioral_features'],
                    batch['demographic_features']
                )
                
                if isinstance(outputs, dict):
                    predictions = outputs['prediction']
                else:
                    predictions = outputs
                
                all_predictions.extend(predictions.squeeze().cpu().numpy())
                all_targets.extend(batch['targets'].cpu().numpy())
        
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_metrics(
            np.array(all_targets), np.array(all_predictions)
        )
        
        print("Evaluation Results:")
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.4f}")
        
        return metrics
    
    def predict(self, data_loader: DataLoader) -> np.ndarray:
        """Make predictions on a dataset."""
        self.model.eval()
        all_predictions = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting"):
                batch = self._move_batch_to_device(batch)
                
                outputs = self.model(
                    batch['text_features'],
                    batch['visual_features'],
                    batch['behavioral_features'],
                    batch['demographic_features']
                )
                
                if isinstance(outputs, dict):
                    predictions = outputs['prediction']
                else:
                    predictions = outputs
                
                all_predictions.extend(predictions.squeeze().cpu().numpy())
        
        return np.array(all_predictions)
    
    def close(self):
        """Clean up resources."""
        if self.writer is not None:
            self.writer.close()
        
        if self.config.get('use_wandb', False):
            wandb.finish()
