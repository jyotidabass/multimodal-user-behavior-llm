"""
Demo script for Multi-Modal User Behavior Analysis.
This script demonstrates the complete pipeline from data loading to prediction.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from typing import Dict, List, Any
import json
from datetime import datetime, timedelta
import random

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.data_models import (
    TextReview, ViewingPattern, DemographicData, VisualContent, 
    UserBehaviorSample, BehaviorDataset
)
from data.preprocessing import TextPreprocessor, ImagePreprocessor, BehavioralFeatureExtractor
from models.multimodal_fusion import MultiModalFusionNetwork
from models.vision_transformer import VisionTransformer, CLIPVisualEncoder
from models.cross_modal_attention import MultiModalCrossAttention
from training.trainer import MultiModalTrainer
from training.metrics import MetricsCalculator
from utils.clip_utils import CLIPTextEncoder, CLIPFeatureExtractor
from utils.visualization import BehaviorVisualizer


class MultiModalBehaviorAnalyzer:
    """Main class for multi-modal user behavior analysis."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize components
        self.text_preprocessor = TextPreprocessor()
        self.image_preprocessor = ImagePreprocessor()
        self.behavioral_extractor = BehavioralFeatureExtractor()
        self.clip_extractor = CLIPFeatureExtractor()
        self.visualizer = BehaviorVisualizer()
        self.metrics_calculator = MetricsCalculator()
        
        # Initialize model
        self.model = None
        self.trainer = None
        
        print(f"Initialized MultiModalBehaviorAnalyzer on device: {self.device}")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'text_dim': 512,
            'visual_dim': 768,
            'behavioral_dim': 10,
            'demographic_dim': 6,
            'embed_dim': 512,
            'num_heads': 8,
            'num_layers': 3,
            'dropout': 0.1,
            'learning_rate': 1e-4,
            'batch_size': 32,
            'num_epochs': 50,
            'fusion_strategy': 'hierarchical',
            'use_tensorboard': True,
            'use_wandb': False
        }
    
    def create_sample_data(self, num_users: int = 100) -> List[UserBehaviorSample]:
        """Create sample data for demonstration."""
        print(f"Creating sample data for {num_users} users...")
        
        # Sample data templates
        sample_reviews = [
            "This movie was absolutely amazing! The cinematography was stunning.",
            "Great plot and character development. Highly recommended.",
            "Average movie, nothing special but entertaining enough.",
            "Disappointing ending, but the beginning was promising.",
            "One of the best films I've seen this year. Must watch!",
            "The acting was terrible and the story made no sense.",
            "Beautiful visuals but the story was confusing.",
            "Perfect family movie with great humor and heart.",
            "Too slow-paced for my taste, fell asleep halfway through.",
            "Outstanding performance by the lead actor. Oscar-worthy!"
        ]
        
        genres = ["Action", "Comedy", "Drama", "Horror", "Sci-Fi", "Romance", "Thriller", "Documentary"]
        devices = ["mobile", "desktop", "tv"]
        genders = ["male", "female", "other"]
        subscriptions = ["free", "basic", "premium"]
        locations = ["US", "UK", "Canada", "Australia", "Germany", "France"]
        
        samples = []
        
        for user_id in range(num_users):
            # Create demographic data
            demographic = DemographicData(
                user_id=f"user_{user_id}",
                age=random.randint(18, 65),
                gender=random.choice(genders),
                location=random.choice(locations),
                subscription_type=random.choice(subscriptions),
                account_age_days=random.randint(30, 1000),
                total_watch_time=random.uniform(50, 500),
                favorite_genres=random.sample(genres, random.randint(2, 5)),
                preferred_language="English"
            )
            
            # Create reviews
            num_reviews = random.randint(3, 15)
            reviews = []
            for i in range(num_reviews):
                review = TextReview(
                    user_id=f"user_{user_id}",
                    content_id=f"content_{random.randint(1, 1000)}",
                    review_text=random.choice(sample_reviews),
                    rating=random.uniform(1.0, 5.0),
                    timestamp=int((datetime.now() - timedelta(days=random.randint(1, 365))).timestamp())
                )
                reviews.append(review)
            
            # Create viewing patterns
            num_viewings = random.randint(10, 50)
            viewing_patterns = []
            for i in range(num_viewings):
                viewing = ViewingPattern(
                    user_id=f"user_{user_id}",
                    content_id=f"content_{random.randint(1, 1000)}",
                    watch_duration=random.uniform(300, 7200),  # 5 minutes to 2 hours
                    completion_rate=random.uniform(0.2, 1.0),
                    timestamp=int((datetime.now() - timedelta(days=random.randint(1, 180))).timestamp()),
                    device_type=random.choice(devices),
                    watch_time_of_day=random.randint(0, 23),
                    watch_day_of_week=random.randint(0, 6),
                    pause_count=random.randint(0, 10),
                    skip_segments=[(random.randint(0, 100), random.randint(101, 200)) for _ in range(random.randint(0, 3))]
                )
                viewing_patterns.append(viewing)
            
            # Create visual content (dummy images)
            visual_content = []
            for i in range(random.randint(2, 8)):
                # Create a dummy image tensor
                dummy_image = torch.randn(3, 224, 224)
                visual = VisualContent(
                    content_id=f"content_{random.randint(1, 1000)}",
                    image_path=f"dummy_image_{i}.jpg",
                    image_type=random.choice(["thumbnail", "poster", "screenshot"]),
                    image_tensor=dummy_image
                )
                visual_content.append(visual)
            
            # Create user behavior sample
            sample = UserBehaviorSample(
                user_id=f"user_{user_id}",
                reviews=reviews,
                viewing_patterns=viewing_patterns,
                demographic=demographic,
                visual_content=visual_content
            )
            samples.append(sample)
        
        print(f"Created {len(samples)} user behavior samples")
        return samples
    
    def preprocess_data(self, samples: List[UserBehaviorSample]) -> BehaviorDataset:
        """Preprocess the data for training."""
        print("Preprocessing data...")
        
        # Process text features
        for sample in samples:
            for review in sample.reviews:
                if review.review_text:
                    review.embedding = self.text_preprocessor.encode_text(review.review_text)
        
        # Process visual features (using dummy features for demo)
        for sample in samples:
            for visual in sample.visual_content:
                if visual.image_tensor is not None:
                    # Use a simple CNN to extract features from dummy images
                    visual.visual_features = torch.randn(768)  # Dummy visual features
        
        # Create dataset
        dataset = BehaviorDataset(samples)
        print(f"Preprocessed dataset with {len(dataset)} samples")
        return dataset
    
    def create_model(self) -> MultiModalFusionNetwork:
        """Create the multi-modal fusion model."""
        print("Creating multi-modal fusion model...")
        
        model = MultiModalFusionNetwork(
            text_dim=self.config['text_dim'],
            visual_dim=self.config['visual_dim'],
            behavioral_dim=self.config['behavioral_dim'],
            demographic_dim=self.config['demographic_dim'],
            embed_dim=self.config['embed_dim'],
            num_heads=self.config['num_heads'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout'],
            fusion_strategy=self.config['fusion_strategy']
        )
        
        print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
        return model
    
    def train_model(self, dataset: BehaviorDataset) -> MultiModalTrainer:
        """Train the model."""
        print("Training model...")
        
        # Split dataset
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        # Create data loaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            collate_fn=dataset.collate_fn
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            collate_fn=dataset.collate_fn
        )
        
        # Create model and trainer
        self.model = self.create_model()
        
        self.trainer = MultiModalTrainer(
            model=self.model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=self.config,
            device=self.device
        )
        
        # Train the model
        history = self.trainer.train(num_epochs=self.config['num_epochs'])
        
        print("Training completed!")
        return self.trainer
    
    def evaluate_model(self, dataset: BehaviorDataset) -> Dict[str, float]:
        """Evaluate the trained model."""
        if self.trainer is None:
            raise ValueError("Model must be trained before evaluation")
        
        print("Evaluating model...")
        
        # Create test data loader
        test_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            collate_fn=dataset.collate_fn
        )
        
        # Evaluate
        metrics = self.trainer.evaluate(test_loader)
        
        print("Evaluation Results:")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")
        
        return metrics
    
    def make_predictions(self, dataset: BehaviorDataset) -> np.ndarray:
        """Make predictions on the dataset."""
        if self.trainer is None:
            raise ValueError("Model must be trained before making predictions")
        
        print("Making predictions...")
        
        # Create data loader
        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            collate_fn=dataset.collate_fn
        )
        
        # Make predictions
        predictions = self.trainer.predict(data_loader)
        
        print(f"Generated {len(predictions)} predictions")
        return predictions
    
    def visualize_results(self, dataset: BehaviorDataset, predictions: np.ndarray):
        """Visualize the results."""
        print("Creating visualizations...")
        
        # Extract features and targets
        features = {
            'text_features': [],
            'visual_features': [],
            'behavioral_features': [],
            'demographic_features': []
        }
        targets = []
        
        for sample in dataset:
            features['text_features'].append(sample['text_features'].numpy())
            features['visual_features'].append(sample['visual_features'].numpy())
            features['behavioral_features'].append(sample['behavioral_features'].numpy())
            features['demographic_features'].append(sample['demographic_features'].numpy())
            targets.append(sample['target'].numpy())
        
        # Convert to numpy arrays
        for key in features:
            features[key] = np.array(features[key])
        targets = np.array(targets)
        
        # Plot feature distributions
        self.visualizer.plot_feature_distributions(
            features,
            titles={
                'text_features': 'Text Features Distribution',
                'visual_features': 'Visual Features Distribution',
                'behavioral_features': 'Behavioral Features Distribution',
                'demographic_features': 'Demographic Features Distribution'
            }
        )
        
        # Plot prediction analysis
        self.visualizer.plot_prediction_analysis(targets, predictions)
        
        # Plot training history if available
        if self.trainer and hasattr(self.trainer, 'training_history'):
            self.visualizer.plot_training_history(self.trainer.training_history)
    
    def run_complete_demo(self):
        """Run the complete demonstration."""
        print("=" * 60)
        print("MULTI-MODAL USER BEHAVIOR ANALYSIS DEMO")
        print("=" * 60)
        
        try:
            # Step 1: Create sample data
            print("\n1. Creating sample data...")
            samples = self.create_sample_data(num_users=200)
            
            # Step 2: Preprocess data
            print("\n2. Preprocessing data...")
            dataset = self.preprocess_data(samples)
            
            # Step 3: Train model
            print("\n3. Training model...")
            trainer = self.train_model(dataset)
            
            # Step 4: Evaluate model
            print("\n4. Evaluating model...")
            metrics = self.evaluate_model(dataset)
            
            # Step 5: Make predictions
            print("\n5. Making predictions...")
            predictions = self.make_predictions(dataset)
            
            # Step 6: Visualize results
            print("\n6. Creating visualizations...")
            self.visualize_results(dataset, predictions)
            
            # Step 7: Save results
            print("\n7. Saving results...")
            self.save_results(metrics, predictions)
            
            print("\n" + "=" * 60)
            print("DEMO COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            
        except Exception as e:
            print(f"\nError during demo: {e}")
            import traceback
            traceback.print_exc()
    
    def save_results(self, metrics: Dict[str, float], predictions: np.ndarray):
        """Save results to files."""
        # Create results directory
        os.makedirs("results", exist_ok=True)
        
        # Save metrics
        with open("results/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        
        # Save predictions
        np.save("results/predictions.npy", predictions)
        
        # Save model if trained
        if self.trainer:
            self.trainer._save_checkpoint(is_best=True)
        
        print("Results saved to 'results/' directory")


def main():
    """Main function to run the demo."""
    # Configuration
    config = {
        'text_dim': 512,
        'visual_dim': 768,
        'behavioral_dim': 10,
        'demographic_dim': 6,
        'embed_dim': 256,  # Smaller for faster demo
        'num_heads': 4,
        'num_layers': 2,
        'dropout': 0.1,
        'learning_rate': 1e-3,
        'batch_size': 16,
        'num_epochs': 10,  # Fewer epochs for demo
        'fusion_strategy': 'hierarchical',
        'use_tensorboard': False,
        'use_wandb': False,
        'patience': 5
    }
    
    # Create analyzer and run demo
    analyzer = MultiModalBehaviorAnalyzer(config)
    analyzer.run_complete_demo()


if __name__ == "__main__":
    main()
