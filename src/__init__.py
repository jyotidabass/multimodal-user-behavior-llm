"""
Multi-Modal User Behavior Analysis Package

A comprehensive system for analyzing user behavior by combining:
- Text reviews (using CLIP text encoder)
- Viewing patterns (behavioral data)
- Visual content (thumbnails/posters using Vision Transformers)
- Demographic information

Key features:
- Cross-modal attention mechanisms
- Multi-modal fusion architectures
- Comprehensive evaluation metrics
- Interactive visualizations
"""

__version__ = "1.0.0"
__author__ = "Multi-Modal Behavior Analysis Team"

# Import main classes
from .data.data_models import (
    TextReview, ViewingPattern, DemographicData, VisualContent,
    UserBehaviorSample, BehaviorDataset
)

from .models.multimodal_fusion import (
    MultiModalFusionNetwork, MultiTaskFusionNetwork,
    AttentionBasedFusion, GatedFusion, TemporalFusionNetwork
)

from .models.vision_transformer import (
    VisionTransformer, VisualContentAnalyzer, CLIPVisualEncoder,
    MultiScaleVisualAnalyzer
)

from .models.cross_modal_attention import (
    CrossModalAttention, MultiModalCrossAttention,
    HierarchicalCrossAttention, AdaptiveCrossAttention
)

from .training.trainer import MultiModalTrainer
from .training.metrics import MetricsCalculator

from .utils.clip_utils import (
    CLIPTextEncoder, CLIPImageEncoder, CLIPMultiModalEncoder,
    CLIPFeatureExtractor
)

from .utils.visualization import BehaviorVisualizer

__all__ = [
    # Data models
    "TextReview", "ViewingPattern", "DemographicData", "VisualContent",
    "UserBehaviorSample", "BehaviorDataset",
    
    # Models
    "MultiModalFusionNetwork", "MultiTaskFusionNetwork",
    "AttentionBasedFusion", "GatedFusion", "TemporalFusionNetwork",
    "VisionTransformer", "VisualContentAnalyzer", "CLIPVisualEncoder",
    "MultiScaleVisualAnalyzer",
    "CrossModalAttention", "MultiModalCrossAttention",
    "HierarchicalCrossAttention", "AdaptiveCrossAttention",
    
    # Training
    "MultiModalTrainer", "MetricsCalculator",
    
    # Utilities
    "CLIPTextEncoder", "CLIPImageEncoder", "CLIPMultiModalEncoder",
    "CLIPFeatureExtractor", "BehaviorVisualizer"
]
