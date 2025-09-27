# Multi-Modal User Behavior Analysis

A comprehensive system for analyzing user behavior by combining text reviews, viewing patterns, and demographic data using vision transformers and cross-modal attention mechanisms.

## Features

- **Vision Transformers**: Analyze thumbnails and posters for visual content understanding
- **CLIP Integration**: Leverage pre-trained CLIP models for image-text alignment
- **Cross-Modal Attention**: Advanced attention mechanisms for fusing different modalities
- **Multi-Modal Fusion**: Combine text, visual, and behavioral data effectively
- **User Behavior Prediction**: Predict user preferences and engagement patterns

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Text Reviews  │    │  Viewing Data   │    │ Demographics    │
│   (CLIP Text)   │    │ (Behavioral)    │    │ (Categorical)   │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                    ┌─────────────┴─────────────┐
                    │   Cross-Modal Attention   │
                    │        Mechanism          │
                    └─────────────┬─────────────┘
                                 │
                    ┌─────────────┴─────────────┐
                    │   Multi-Modal Fusion     │
                    │        Network           │
                    └─────────────┬─────────────┘
                                 │
                    ┌─────────────┴─────────────┐
                    │   Behavior Prediction    │
                    │      Output Layer        │
                    └───────────────────────────┘
```

## Installation

### Option 1: Install from requirements.txt
```bash
pip install -r requirements.txt
```

### Option 2: Install as a package
```bash
pip install -e .
```

### Option 3: Install with development dependencies
```bash
pip install -e ".[dev,viz]"
```

## Quick Start

### Basic Usage
```python
from src import MultiModalFusionNetwork, CLIPTextEncoder
import torch

# Create the model
model = MultiModalFusionNetwork(
    text_dim=512,
    visual_dim=768,
    behavioral_dim=10,
    demographic_dim=6
)

# Process text with CLIP
text_encoder = CLIPTextEncoder()
text_features = text_encoder.encode_text("Amazing movie!")

# Make predictions
predictions = model(text_features, visual_features, behavioral_features, demographic_features)
```

### Run the Complete Demo
```bash
# Run the full demonstration
python demo/demo.py

# Or run the simple example
python example_usage.py
```

## Project Structure

```
multimodal-user-behavior-llm/
├── src/
│   ├── models/
│   │   ├── vision_transformer.py
│   │   ├── cross_modal_attention.py
│   │   └── multimodal_fusion.py
│   ├── data/
│   │   ├── data_models.py
│   │   └── preprocessing.py
│   ├── training/
│   │   ├── trainer.py
│   │   └── metrics.py
│   └── utils/
│       ├── clip_utils.py
│       └── visualization.py
├── demo/
│   └── demo.py
├── requirements.txt
└── README.md
```

## API Documentation

### Core Classes

#### MultiModalFusionNetwork
Main model for combining multiple modalities:
```python
model = MultiModalFusionNetwork(
    text_dim=512,           # CLIP text embedding dimension
    visual_dim=768,         # Vision transformer output dimension
    behavioral_dim=10,      # Behavioral feature dimension
    demographic_dim=6,      # Demographic feature dimension
    embed_dim=512,          # Common embedding dimension
    num_heads=8,            # Number of attention heads
    num_layers=3,           # Number of fusion layers
    fusion_strategy="hierarchical"  # Fusion strategy
)
```

#### CLIPTextEncoder
Process text reviews using CLIP:
```python
encoder = CLIPTextEncoder(model_name="ViT-B/32")
features = encoder.encode_text("Great movie!")
batch_features = encoder.encode_texts_batch(["Text 1", "Text 2"])
```

#### VisionTransformer
Analyze visual content:
```python
vit = VisionTransformer(
    img_size=224,
    patch_size=16,
    embed_dim=768,
    depth=12
)
features = vit(images)  # images: (batch_size, 3, 224, 224)
```

#### Cross-Modal Attention
```python
attention = MultiModalCrossAttention(
    text_dim=512,
    visual_dim=768,
    behavioral_dim=10,
    embed_dim=512
)
enhanced_features = attention(text_features, visual_features, behavioral_features)
```

### Data Models

#### UserBehaviorSample
Container for all user data:
```python
sample = UserBehaviorSample(
    user_id="user_001",
    reviews=[TextReview(...)],
    viewing_patterns=[ViewingPattern(...)],
    demographic=DemographicData(...),
    visual_content=[VisualContent(...)]
)

# Extract features
text_features = sample.get_text_features()
visual_features = sample.get_visual_features()
behavioral_features = sample.get_behavioral_features()
demographic_features = sample.get_demographic_features()
```

### Training Pipeline

#### MultiModalTrainer
```python
trainer = MultiModalTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config
)

# Train the model
history = trainer.train(num_epochs=100)

# Evaluate
metrics = trainer.evaluate(test_loader)

# Make predictions
predictions = trainer.predict(data_loader)
```

## Technologies Used

- **PyTorch**: Deep learning framework
- **CLIP**: Contrastive Language-Image Pre-training
- **Vision Transformers**: Image processing
- **Transformers**: Hugging Face transformers library
- **Cross-Modal Attention**: Custom attention mechanisms
- **Einops**: Tensor operations
- **Scikit-learn**: Evaluation metrics
- **Matplotlib/Seaborn**: Visualization
- **Plotly**: Interactive dashboards
