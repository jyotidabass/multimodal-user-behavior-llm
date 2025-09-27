"""
Evaluation metrics for multi-modal user behavior analysis.
"""

import numpy as np
import torch
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from typing import Dict, List, Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns


class MetricsCalculator:
    """Calculator for various evaluation metrics."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all stored metrics."""
        self.stored_predictions = []
        self.stored_targets = []
    
    def calculate_metrics(
        self,
        targets: Union[np.ndarray, List],
        predictions: Union[np.ndarray, List],
        task_type: str = "regression"
    ) -> Dict[str, float]:
        """
        Calculate comprehensive metrics for the given task type.
        
        Args:
            targets: Ground truth values
            predictions: Model predictions
            task_type: Type of task ("regression", "classification", "binary")
            
        Returns:
            Dictionary of metric names and values
        """
        targets = np.array(targets)
        predictions = np.array(predictions)
        
        if task_type == "regression":
            return self._calculate_regression_metrics(targets, predictions)
        elif task_type == "classification":
            return self._calculate_classification_metrics(targets, predictions)
        elif task_type == "binary":
            return self._calculate_binary_metrics(targets, predictions)
        else:
            raise ValueError(f"Unsupported task type: {task_type}")
    
    def _calculate_regression_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray
    ) -> Dict[str, float]:
        """Calculate regression metrics."""
        metrics = {}
        
        # Basic regression metrics
        metrics['mse'] = mean_squared_error(targets, predictions)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(targets, predictions)
        metrics['r2'] = r2_score(targets, predictions)
        
        # Additional metrics
        metrics['mape'] = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
        metrics['smape'] = np.mean(2 * np.abs(targets - predictions) / (np.abs(targets) + np.abs(predictions) + 1e-8)) * 100
        
        # Correlation metrics
        metrics['pearson_corr'] = np.corrcoef(targets, predictions)[0, 1]
        metrics['spearman_corr'] = self._spearman_correlation(targets, predictions)
        
        return metrics
    
    def _calculate_classification_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        metrics = {}
        
        # Convert predictions to class labels if needed
        if predictions.ndim > 1 and predictions.shape[1] > 1:
            pred_labels = np.argmax(predictions, axis=1)
        else:
            pred_labels = np.round(predictions).astype(int)
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(targets, pred_labels)
        metrics['precision'] = precision_score(targets, pred_labels, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(targets, pred_labels, average='weighted', zero_division=0)
        metrics['f1'] = f1_score(targets, pred_labels, average='weighted', zero_division=0)
        
        # Per-class metrics
        unique_classes = np.unique(targets)
        for cls in unique_classes:
            cls_precision = precision_score(targets == cls, pred_labels == cls, zero_division=0)
            cls_recall = recall_score(targets == cls, pred_labels == cls, zero_division=0)
            cls_f1 = f1_score(targets == cls, pred_labels == cls, zero_division=0)
            
            metrics[f'precision_class_{cls}'] = cls_precision
            metrics[f'recall_class_{cls}'] = cls_recall
            metrics[f'f1_class_{cls}'] = cls_f1
        
        return metrics
    
    def _calculate_binary_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray
    ) -> Dict[str, float]:
        """Calculate binary classification metrics."""
        metrics = {}
        
        # Convert predictions to probabilities if needed
        if predictions.ndim > 1 and predictions.shape[1] > 1:
            pred_probs = predictions[:, 1]  # Positive class probability
            pred_labels = np.argmax(predictions, axis=1)
        else:
            pred_probs = predictions
            pred_labels = (predictions > 0.5).astype(int)
        
        # Basic binary metrics
        metrics['accuracy'] = accuracy_score(targets, pred_labels)
        metrics['precision'] = precision_score(targets, pred_labels, zero_division=0)
        metrics['recall'] = recall_score(targets, pred_labels, zero_division=0)
        metrics['f1'] = f1_score(targets, pred_labels, zero_division=0)
        
        # AUC metrics
        try:
            metrics['roc_auc'] = roc_auc_score(targets, pred_probs)
            metrics['pr_auc'] = average_precision_score(targets, pred_probs)
        except ValueError:
            metrics['roc_auc'] = 0.0
            metrics['pr_auc'] = 0.0
        
        # Confusion matrix metrics
        tn, fp, fn, tp = confusion_matrix(targets, pred_labels).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        return metrics
    
    def _spearman_correlation(self, x: np.ndarray, y: np.ndarray) -> float:
        """Calculate Spearman correlation coefficient."""
        from scipy.stats import spearmanr
        try:
            correlation, _ = spearmanr(x, y)
            return correlation if not np.isnan(correlation) else 0.0
        except:
            return 0.0
    
    def calculate_custom_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        user_ids: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate custom metrics specific to user behavior analysis."""
        metrics = {}
        
        # User-level aggregation metrics
        if user_ids is not None:
            user_metrics = self._calculate_user_level_metrics(targets, predictions, user_ids)
            metrics.update(user_metrics)
        
        # Engagement-specific metrics
        engagement_metrics = self._calculate_engagement_metrics(targets, predictions)
        metrics.update(engagement_metrics)
        
        # Ranking metrics
        ranking_metrics = self._calculate_ranking_metrics(targets, predictions)
        metrics.update(ranking_metrics)
        
        return metrics
    
    def _calculate_user_level_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        user_ids: np.ndarray
    ) -> Dict[str, float]:
        """Calculate user-level aggregated metrics."""
        metrics = {}
        
        unique_users = np.unique(user_ids)
        user_errors = []
        
        for user_id in unique_users:
            user_mask = user_ids == user_id
            user_targets = targets[user_mask]
            user_predictions = predictions[user_mask]
            
            if len(user_targets) > 0:
                user_error = np.mean(np.abs(user_targets - user_predictions))
                user_errors.append(user_error)
        
        if user_errors:
            metrics['mean_user_error'] = np.mean(user_errors)
            metrics['std_user_error'] = np.std(user_errors)
            metrics['user_error_95th_percentile'] = np.percentile(user_errors, 95)
        
        return metrics
    
    def _calculate_engagement_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray
    ) -> Dict[str, float]:
        """Calculate engagement-specific metrics."""
        metrics = {}
        
        # High engagement prediction accuracy
        high_engagement_threshold = np.percentile(targets, 75)
        high_engagement_mask = targets >= high_engagement_threshold
        
        if np.sum(high_engagement_mask) > 0:
            high_engagement_targets = targets[high_engagement_mask]
            high_engagement_predictions = predictions[high_engagement_mask]
            
            metrics['high_engagement_mae'] = mean_absolute_error(
                high_engagement_targets, high_engagement_predictions
            )
            metrics['high_engagement_r2'] = r2_score(
                high_engagement_targets, high_engagement_predictions
            )
        
        # Low engagement prediction accuracy
        low_engagement_threshold = np.percentile(targets, 25)
        low_engagement_mask = targets <= low_engagement_threshold
        
        if np.sum(low_engagement_mask) > 0:
            low_engagement_targets = targets[low_engagement_mask]
            low_engagement_predictions = predictions[low_engagement_mask]
            
            metrics['low_engagement_mae'] = mean_absolute_error(
                low_engagement_targets, low_engagement_predictions
            )
            metrics['low_engagement_r2'] = r2_score(
                low_engagement_targets, low_engagement_predictions
            )
        
        return metrics
    
    def _calculate_ranking_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray
    ) -> Dict[str, float]:
        """Calculate ranking metrics."""
        metrics = {}
        
        # Spearman correlation for ranking
        metrics['ranking_correlation'] = self._spearman_correlation(targets, predictions)
        
        # Top-K accuracy
        for k in [5, 10, 20]:
            if len(targets) >= k:
                top_k_indices = np.argsort(predictions)[-k:]
                top_k_targets = targets[top_k_indices]
                top_k_actual_indices = np.argsort(targets)[-k:]
                
                # Calculate overlap
                overlap = len(set(top_k_indices) & set(top_k_actual_indices))
                metrics[f'top_{k}_accuracy'] = overlap / k
        
        return metrics
    
    def plot_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        save_path: Optional[str] = None,
        task_type: str = "regression"
    ):
        """Plot evaluation metrics and visualizations."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        if task_type == "regression":
            # Scatter plot
            axes[0, 0].scatter(targets, predictions, alpha=0.5)
            axes[0, 0].plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
            axes[0, 0].set_xlabel('True Values')
            axes[0, 0].set_ylabel('Predictions')
            axes[0, 0].set_title('Predictions vs True Values')
            
            # Residuals plot
            residuals = targets - predictions
            axes[0, 1].scatter(predictions, residuals, alpha=0.5)
            axes[0, 1].axhline(y=0, color='r', linestyle='--')
            axes[0, 1].set_xlabel('Predictions')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Residuals Plot')
            
            # Distribution of predictions vs targets
            axes[1, 0].hist(targets, alpha=0.5, label='Targets', bins=30)
            axes[1, 0].hist(predictions, alpha=0.5, label='Predictions', bins=30)
            axes[1, 0].set_xlabel('Value')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Distribution Comparison')
            axes[1, 0].legend()
            
            # Error distribution
            errors = np.abs(targets - predictions)
            axes[1, 1].hist(errors, bins=30, alpha=0.7)
            axes[1, 1].set_xlabel('Absolute Error')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Error Distribution')
        
        elif task_type in ["classification", "binary"]:
            # Confusion matrix
            if task_type == "binary":
                pred_labels = (predictions > 0.5).astype(int)
            else:
                pred_labels = np.argmax(predictions, axis=1) if predictions.ndim > 1 else np.round(predictions).astype(int)
            
            cm = confusion_matrix(targets, pred_labels)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
            axes[0, 0].set_xlabel('Predicted')
            axes[0, 0].set_ylabel('True')
            axes[0, 0].set_title('Confusion Matrix')
            
            # ROC Curve (for binary classification)
            if task_type == "binary":
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(targets, predictions)
                axes[0, 1].plot(fpr, tpr, label='ROC Curve')
                axes[0, 1].plot([0, 1], [0, 1], 'r--', label='Random')
                axes[0, 1].set_xlabel('False Positive Rate')
                axes[0, 1].set_ylabel('True Positive Rate')
                axes[0, 1].set_title('ROC Curve')
                axes[0, 1].legend()
            else:
                axes[0, 1].axis('off')
            
            # Class distribution
            unique_classes = np.unique(targets)
            class_counts = [np.sum(targets == cls) for cls in unique_classes]
            axes[1, 0].bar(unique_classes, class_counts)
            axes[1, 0].set_xlabel('Class')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].set_title('Class Distribution')
            
            # Prediction confidence (for binary)
            if task_type == "binary":
                axes[1, 1].hist(predictions, bins=30, alpha=0.7)
                axes[1, 1].set_xlabel('Prediction Probability')
                axes[1, 1].set_ylabel('Frequency')
                axes[1, 1].set_title('Prediction Distribution')
            else:
                axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def compare_models(
        self,
        model_results: Dict[str, Dict[str, float]],
        metric_name: str = "r2"
    ) -> plt.Figure:
        """Compare multiple models on a specific metric."""
        models = list(model_results.keys())
        scores = [model_results[model].get(metric_name, 0) for model in models]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(models, scores)
        ax.set_ylabel(metric_name.upper())
        ax.set_title(f'Model Comparison: {metric_name.upper()}')
        ax.set_ylim(0, max(scores) * 1.1 if max(scores) > 0 else 1)
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
