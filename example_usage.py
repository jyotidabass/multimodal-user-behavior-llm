"""
Example usage of the Multi-Modal User Behavior Analysis system.

This script demonstrates how to use the system for analyzing user behavior
by combining text reviews, viewing patterns, and demographic data.
"""

import torch
import numpy as np
from PIL import Image
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src import (
    MultiModalFusionNetwork, CLIPTextEncoder, CLIPImageEncoder,
    TextReview, ViewingPattern, DemographicData, VisualContent,
    UserBehaviorSample, BehaviorDataset
)


def create_sample_user_data():
    """Create sample data for a single user."""
    
    # Create sample reviews
    reviews = [
        TextReview(
            user_id="user_001",
            content_id="movie_001",
            review_text="Amazing movie with great cinematography and acting!",
            rating=4.5,
            timestamp=1640995200
        ),
        TextReview(
            user_id="user_001",
            content_id="movie_002", 
            review_text="Good plot but the ending was disappointing.",
            rating=3.0,
            timestamp=1641081600
        )
    ]
    
    # Create viewing patterns
    viewing_patterns = [
        ViewingPattern(
            user_id="user_001",
            content_id="movie_001",
            watch_duration=5400,  # 1.5 hours
            completion_rate=1.0,
            timestamp=1640995200,
            device_type="tv",
            watch_time_of_day=20,  # 8 PM
            watch_day_of_week=5,   # Saturday
            pause_count=2,
            skip_segments=[]
        ),
        ViewingPattern(
            user_id="user_001",
            content_id="movie_002",
            watch_duration=3600,  # 1 hour
            completion_rate=0.8,
            timestamp=1641081600,
            device_type="mobile",
            watch_time_of_day=12,  # Noon
            watch_day_of_week=1,   # Monday
            pause_count=5,
            skip_segments=[(100, 200)]
        )
    ]
    
    # Create demographic data
    demographic = DemographicData(
        user_id="user_001",
        age=28,
        gender="female",
        location="US",
        subscription_type="premium",
        account_age_days=365,
        total_watch_time=150.5,
        favorite_genres=["Action", "Drama", "Comedy"],
        preferred_language="English"
    )
    
    # Create visual content (dummy images)
    visual_content = [
        VisualContent(
            content_id="movie_001",
            image_path="movie_001_poster.jpg",
            image_type="poster",
            image_tensor=torch.randn(3, 224, 224)  # Dummy image tensor
        ),
        VisualContent(
            content_id="movie_002",
            image_path="movie_002_thumbnail.jpg", 
            image_type="thumbnail",
            image_tensor=torch.randn(3, 224, 224)  # Dummy image tensor
        )
    ]
    
    # Create user behavior sample
    user_sample = UserBehaviorSample(
        user_id="user_001",
        reviews=reviews,
        viewing_patterns=viewing_patterns,
        demographic=demographic,
        visual_content=visual_content
    )
    
    return user_sample


def process_text_features(reviews):
    """Process text reviews using CLIP."""
    print("Processing text features...")
    
    # Initialize CLIP text encoder
    text_encoder = CLIPTextEncoder()
    
    # Encode reviews
    for review in reviews:
        if review.review_text:
            review.embedding = text_encoder.encode_text(review.review_text)
            print(f"Encoded review: '{review.review_text[:50]}...'")
    
    return reviews


def process_visual_features(visual_content):
    """Process visual content using CLIP."""
    print("Processing visual features...")
    
    # Initialize CLIP image encoder
    image_encoder = CLIPImageEncoder()
    
    # Process visual content (using dummy features for demo)
    for visual in visual_content:
        # In a real scenario, you would load and process actual images
        visual.visual_features = torch.randn(768)  # Dummy features
        print(f"Processed {visual.image_type}: {visual.image_path}")
    
    return visual_content


def create_and_train_model():
    """Create and train the multi-modal fusion model."""
    print("Creating multi-modal fusion model...")
    
    # Model configuration
    config = {
        'text_dim': 512,
        'visual_dim': 768,
        'behavioral_dim': 10,
        'demographic_dim': 6,
        'embed_dim': 256,
        'num_heads': 4,
        'num_layers': 2,
        'dropout': 0.1,
        'fusion_strategy': 'hierarchical'
    }
    
    # Create model
    model = MultiModalFusionNetwork(**config)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create sample data
    user_sample = create_sample_user_data()
    
    # Process features
    user_sample.reviews = process_text_features(user_sample.reviews)
    user_sample.visual_content = process_visual_features(user_sample.visual_content)
    
    # Extract features
    text_features = user_sample.get_text_features()
    visual_features = user_sample.get_visual_features()
    behavioral_features = user_sample.get_behavioral_features()
    demographic_features = user_sample.get_demographic_features()
    
    print(f"Text features shape: {text_features.shape}")
    print(f"Visual features shape: {visual_features.shape}")
    print(f"Behavioral features shape: {behavioral_features.shape}")
    print(f"Demographic features shape: {demographic_features.shape}")
    
    # Make prediction
    model.eval()
    with torch.no_grad():
        # Add batch dimension
        text_features = text_features.unsqueeze(0)
        visual_features = visual_features.unsqueeze(0)
        behavioral_features = behavioral_features.unsqueeze(0)
        demographic_features = demographic_features.unsqueeze(0)
        
        output = model(
            text_features,
            visual_features, 
            behavioral_features,
            demographic_features
        )
        
        prediction = output['prediction'].item()
        print(f"Predicted engagement score: {prediction:.4f}")
    
    return model, user_sample


def demonstrate_cross_modal_attention():
    """Demonstrate cross-modal attention mechanisms."""
    print("\nDemonstrating cross-modal attention...")
    
    from src import MultiModalCrossAttention
    
    # Create cross-modal attention module
    attention = MultiModalCrossAttention(
        text_dim=512,
        visual_dim=768,
        behavioral_dim=10,
        embed_dim=256,
        num_heads=4,
        dropout=0.1
    )
    
    # Create sample features
    batch_size = 2
    text_features = torch.randn(batch_size, 512)
    visual_features = torch.randn(batch_size, 768)
    behavioral_features = torch.randn(batch_size, 10)
    
    # Apply cross-modal attention
    enhanced_features = attention(text_features, visual_features, behavioral_features)
    
    print(f"Original text features shape: {text_features.shape}")
    print(f"Enhanced text features shape: {enhanced_features['text_features'].shape}")
    print(f"Enhanced visual features shape: {enhanced_features['visual_features'].shape}")
    print(f"Enhanced behavioral features shape: {enhanced_features['behavioral_features'].shape}")


def demonstrate_vision_transformer():
    """Demonstrate vision transformer for image analysis."""
    print("\nDemonstrating Vision Transformer...")
    
    from src import VisionTransformer
    
    # Create vision transformer
    vit = VisionTransformer(
        img_size=224,
        patch_size=16,
        embed_dim=768,
        depth=6,
        num_heads=8,
        num_classes=0  # No classification head
    )
    
    # Create sample image batch
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224)
    
    # Process images
    features = vit(images)
    
    print(f"Input images shape: {images.shape}")
    print(f"Output features shape: {features.shape}")
    print(f"Vision Transformer parameters: {sum(p.numel() for p in vit.parameters()):,}")


def main():
    """Main demonstration function."""
    print("=" * 60)
    print("MULTI-MODAL USER BEHAVIOR ANALYSIS - EXAMPLE USAGE")
    print("=" * 60)
    
    try:
        # Demonstrate main functionality
        print("\n1. Creating and training model...")
        model, user_sample = create_and_train_model()
        
        # Demonstrate cross-modal attention
        demonstrate_cross_modal_attention()
        
        # Demonstrate vision transformer
        demonstrate_vision_transformer()
        
        print("\n" + "=" * 60)
        print("EXAMPLE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nKey Features Demonstrated:")
        print("✓ Multi-modal data processing (text, visual, behavioral, demographic)")
        print("✓ CLIP-based text and image encoding")
        print("✓ Cross-modal attention mechanisms")
        print("✓ Vision Transformer for image analysis")
        print("✓ Multi-modal fusion architecture")
        print("✓ End-to-end prediction pipeline")
        
    except Exception as e:
        print(f"Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
