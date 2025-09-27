"""
Visualization utilities for multi-modal user behavior analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Tuple, Any
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


class BehaviorVisualizer:
    """Visualization tools for user behavior analysis."""
    
    def __init__(self, style: str = "seaborn-v0_8"):
        plt.style.use(style)
        self.colors = px.colors.qualitative.Set3
    
    def plot_feature_distributions(
        self,
        features: Dict[str, np.ndarray],
        titles: Optional[Dict[str, str]] = None,
        save_path: Optional[str] = None
    ):
        """Plot distributions of different feature types."""
        n_features = len(features)
        fig, axes = plt.subplots(2, (n_features + 1) // 2, figsize=(15, 8))
        
        if n_features == 1:
            axes = [axes]
        elif n_features == 2:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for idx, (feature_name, feature_data) in enumerate(features.items()):
            ax = axes[idx]
            
            if len(feature_data.shape) == 1:
                # Single feature
                ax.hist(feature_data, bins=30, alpha=0.7, color=self.colors[idx % len(self.colors)])
                ax.set_xlabel('Value')
                ax.set_ylabel('Frequency')
            else:
                # Multi-dimensional feature - show mean distribution
                mean_features = np.mean(feature_data, axis=1)
                ax.hist(mean_features, bins=30, alpha=0.7, color=self.colors[idx % len(self.colors)])
                ax.set_xlabel('Mean Feature Value')
                ax.set_ylabel('Frequency')
            
            title = titles.get(feature_name, feature_name) if titles else feature_name
            ax.set_title(title)
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_correlation_matrix(
        self,
        features: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """Plot correlation matrix of features."""
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(features.shape[1])]
        
        # Calculate correlation matrix
        if features.shape[0] > 1:
            corr_matrix = np.corrcoef(features.T)
        else:
            corr_matrix = np.eye(features.shape[1])
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap='coolwarm',
            center=0,
            square=True,
            xticklabels=feature_names,
            yticklabels=feature_names,
            ax=ax
        )
        
        ax.set_title('Feature Correlation Matrix')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(
        self,
        importance_scores: np.ndarray,
        feature_names: List[str],
        top_k: int = 20,
        save_path: Optional[str] = None
    ):
        """Plot feature importance scores."""
        # Sort features by importance
        sorted_indices = np.argsort(importance_scores)[::-1][:top_k]
        sorted_scores = importance_scores[sorted_indices]
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(sorted_scores)), sorted_scores)
        ax.set_yticks(range(len(sorted_scores)))
        ax.set_yticklabels(sorted_names)
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_k} Feature Importance')
        
        # Color bars by importance
        colors = plt.cm.viridis(sorted_scores / max(sorted_scores))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_embedding_visualization(
        self,
        embeddings: np.ndarray,
        labels: Optional[np.ndarray] = None,
        method: str = "tsne",
        n_components: int = 2,
        save_path: Optional[str] = None
    ):
        """Visualize high-dimensional embeddings in 2D."""
        # Reduce dimensionality
        if method == "tsne":
            reducer = TSNE(n_components=n_components, random_state=42)
            reduced_embeddings = reducer.fit_transform(embeddings)
        elif method == "pca":
            reducer = PCA(n_components=n_components)
            reduced_embeddings = reducer.fit_transform(embeddings)
        else:
            raise ValueError("Method must be 'tsne' or 'pca'")
        
        # Create scatter plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if labels is not None:
            unique_labels = np.unique(labels)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            
            for label, color in zip(unique_labels, colors):
                mask = labels == label
                ax.scatter(
                    reduced_embeddings[mask, 0],
                    reduced_embeddings[mask, 1],
                    c=[color],
                    label=f'Class {label}',
                    alpha=0.6
                )
            ax.legend()
        else:
            ax.scatter(
                reduced_embeddings[:, 0],
                reduced_embeddings[:, 1],
                alpha=0.6
            )
        
        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        ax.set_title(f'{method.upper()} Visualization of Embeddings')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_attention_weights(
        self,
        attention_weights: np.ndarray,
        modality_names: List[str],
        save_path: Optional[str] = None
    ):
        """Plot attention weights between modalities."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create heatmap
        sns.heatmap(
            attention_weights,
            annot=True,
            cmap='Blues',
            xticklabels=modality_names,
            yticklabels=modality_names,
            ax=ax
        )
        
        ax.set_title('Cross-Modal Attention Weights')
        ax.set_xlabel('Key Modalities')
        ax.set_ylabel('Query Modalities')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_prediction_analysis(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot comprehensive prediction analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Scatter plot: Predictions vs Targets
        axes[0, 0].scatter(targets, predictions, alpha=0.5)
        axes[0, 0].plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('True Values')
        axes[0, 0].set_ylabel('Predictions')
        axes[0, 0].set_title('Predictions vs True Values')
        
        # Add R² score
        r2 = np.corrcoef(targets, predictions)[0, 1] ** 2
        axes[0, 0].text(0.05, 0.95, f'R² = {r2:.3f}', transform=axes[0, 0].transAxes, 
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Residuals plot
        residuals = targets - predictions
        axes[0, 1].scatter(predictions, residuals, alpha=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predictions')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals Plot')
        
        # Distribution comparison
        axes[1, 0].hist(targets, alpha=0.5, label='Targets', bins=30)
        axes[1, 0].hist(predictions, alpha=0.5, label='Predictions', bins=30)
        axes[1, 0].set_xlabel('Value')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution Comparison')
        axes[1, 0].legend()
        
        # Error distribution
        errors = np.abs(targets - predictions)
        axes[1, 1].hist(errors, bins=30, alpha=0.7, color='orange')
        axes[1, 1].set_xlabel('Absolute Error')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Error Distribution')
        
        # Add statistics
        mae = np.mean(errors)
        rmse = np.sqrt(np.mean(errors ** 2))
        axes[1, 1].text(0.7, 0.9, f'MAE = {mae:.3f}\nRMSE = {rmse:.3f}', 
                        transform=axes[1, 1].transAxes,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ):
        """Plot training history."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        if 'train_loss' in history and 'val_loss' in history:
            axes[0].plot(history['train_loss'], label='Training Loss')
            axes[0].plot(history['val_loss'], label='Validation Loss')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].set_title('Training and Validation Loss')
            axes[0].legend()
            axes[0].grid(True)
        
        # Metrics plot
        metric_keys = [k for k in history.keys() if k.startswith('val_') and k != 'val_loss']
        if metric_keys:
            for metric_key in metric_keys:
                axes[1].plot(history[metric_key], label=metric_key.replace('val_', ''))
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Metric Value')
            axes[1].set_title('Validation Metrics')
            axes[1].legend()
            axes[1].grid(True)
        else:
            axes[1].text(0.5, 0.5, 'No validation metrics to plot', 
                        ha='center', va='center', transform=axes[1].transAxes)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_interactive_dashboard(
        self,
        data: pd.DataFrame,
        features: List[str],
        target: str,
        save_path: Optional[str] = None
    ):
        """Create interactive dashboard using Plotly."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Feature Distributions', 'Correlation Heatmap', 
                          'Feature vs Target', 'Prediction Analysis'),
            specs=[[{"type": "histogram"}, {"type": "heatmap"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Feature distributions
        for feature in features[:3]:  # Show first 3 features
            fig.add_trace(
                go.Histogram(x=data[feature], name=feature, opacity=0.7),
                row=1, col=1
            )
        
        # Correlation heatmap
        corr_matrix = data[features].corr()
        fig.add_trace(
            go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale='RdBu',
                zmid=0
            ),
            row=1, col=2
        )
        
        # Feature vs target scatter
        for feature in features[:2]:  # Show first 2 features
            fig.add_trace(
                go.Scatter(
                    x=data[feature],
                    y=data[target],
                    mode='markers',
                    name=feature,
                    opacity=0.6
                ),
                row=2, col=1
            )
        
        # Prediction analysis (if predictions column exists)
        if 'predictions' in data.columns:
            fig.add_trace(
                go.Scatter(
                    x=data[target],
                    y=data['predictions'],
                    mode='markers',
                    name='Predictions',
                    opacity=0.6
                ),
                row=2, col=2
            )
            
            # Add diagonal line
            min_val = min(data[target].min(), data['predictions'].min())
            max_val = max(data[target].max(), data['predictions'].max())
            fig.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(dash='dash', color='red')
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            height=800,
            title_text="Multi-Modal User Behavior Analysis Dashboard",
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
        
        fig.show()
    
    def plot_user_behavior_patterns(
        self,
        user_data: Dict[str, Any],
        save_path: Optional[str] = None
    ):
        """Plot user behavior patterns."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Watch time patterns
        if 'watch_times' in user_data:
            watch_times = user_data['watch_times']
            axes[0, 0].hist(watch_times, bins=24, alpha=0.7, color='skyblue')
            axes[0, 0].set_xlabel('Hour of Day')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].set_title('Watch Time Distribution')
            axes[0, 0].set_xticks(range(0, 24, 4))
        
        # Device usage
        if 'device_usage' in user_data:
            device_usage = user_data['device_usage']
            axes[0, 1].pie(device_usage.values(), labels=device_usage.keys(), autopct='%1.1f%%')
            axes[0, 1].set_title('Device Usage Distribution')
        
        # Genre preferences
        if 'genre_preferences' in user_data:
            genre_prefs = user_data['genre_preferences']
            genres = list(genre_prefs.keys())
            counts = list(genre_prefs.values())
            
            axes[1, 0].bar(genres, counts, color='lightgreen')
            axes[1, 0].set_xlabel('Genre')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].set_title('Genre Preferences')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Engagement over time
        if 'engagement_timeline' in user_data:
            timeline = user_data['engagement_timeline']
            dates = list(timeline.keys())
            engagement = list(timeline.values())
            
            axes[1, 1].plot(dates, engagement, marker='o', color='orange')
            axes[1, 1].set_xlabel('Date')
            axes[1, 1].set_ylabel('Engagement Score')
            axes[1, 1].set_title('Engagement Over Time')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
