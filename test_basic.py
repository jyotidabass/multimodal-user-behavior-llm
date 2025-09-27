"""
Basic test to verify the core functionality works.
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that core modules can be imported."""
    try:
        from src.data.data_models import (
            TextReview, ViewingPattern, DemographicData, VisualContent,
            UserBehaviorSample, BehaviorDataset
        )
        print("✓ Data models imported successfully")
        
        from src.models.vision_transformer import VisionTransformer
        print("✓ Vision Transformer imported successfully")
        
        from src.models.cross_modal_attention import MultiModalCrossAttention
        print("✓ Cross-modal attention imported successfully")
        
        from src.models.multimodal_fusion import MultiModalFusionNetwork
        print("✓ Multi-modal fusion imported successfully")
        
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_data_models():
    """Test data model creation."""
    try:
        from src.data.data_models import TextReview, ViewingPattern, DemographicData
        
        # Test TextReview
        review = TextReview(
            user_id="test_user",
            content_id="test_content",
            review_text="Test review",
            rating=4.0,
            timestamp=1640995200
        )
        print(f"✓ TextReview created: {review.user_id}")
        
        # Test ViewingPattern
        viewing = ViewingPattern(
            user_id="test_user",
            content_id="test_content",
            watch_duration=3600,
            completion_rate=0.8,
            timestamp=1640995200,
            device_type="mobile",
            watch_time_of_day=12,
            watch_day_of_week=1,
            pause_count=2,
            skip_segments=[]
        )
        print(f"✓ ViewingPattern created: {viewing.device_type}")
        
        # Test DemographicData
        demo = DemographicData(
            user_id="test_user",
            age=25,
            gender="female",
            location="US",
            subscription_type="premium",
            account_age_days=365,
            total_watch_time=100.0,
            favorite_genres=["Action", "Drama"],
            preferred_language="English"
        )
        print(f"✓ DemographicData created: {demo.gender}")
        
        return True
    except Exception as e:
        print(f"✗ Data model error: {e}")
        return False

def test_model_creation():
    """Test model creation without training."""
    try:
        import torch
        from src.models.multimodal_fusion import MultiModalFusionNetwork
        
        # Create a simple model
        model = MultiModalFusionNetwork(
            text_dim=512,
            visual_dim=768,
            behavioral_dim=10,
            demographic_dim=6,
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            dropout=0.1,
            fusion_strategy="hierarchical"
        )
        
        print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Test forward pass with dummy data
        batch_size = 2
        text_features = torch.randn(batch_size, 512)
        visual_features = torch.randn(batch_size, 768)
        behavioral_features = torch.randn(batch_size, 10)
        demographic_features = torch.randn(batch_size, 6)
        
        with torch.no_grad():
            output = model(text_features, visual_features, behavioral_features, demographic_features)
            print(f"✓ Forward pass successful, output shape: {output['prediction'].shape}")
        
        return True
    except Exception as e:
        print(f"✗ Model creation error: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("MULTI-MODAL USER BEHAVIOR ANALYSIS - BASIC TEST")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Data Models Test", test_data_models),
        ("Model Creation Test", test_model_creation),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
        else:
            print(f"  {test_name} FAILED")
    
    print("\n" + "=" * 50)
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED!")
        print("The core functionality is working correctly.")
    else:
        print("❌ Some tests failed. Check the error messages above.")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
