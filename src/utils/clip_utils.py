"""
CLIP utilities for text and image processing.
"""

import torch
import torch.nn as nn
import clip
from typing import List, Dict, Optional, Tuple
import numpy as np
from PIL import Image
import requests
from io import BytesIO


class CLIPTextEncoder:
    """CLIP text encoder for processing user reviews."""
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        # Load CLIP model
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        
        # Freeze CLIP parameters for feature extraction
        for param in self.model.parameters():
            param.requires_grad = False
    
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode a single text string."""
        with torch.no_grad():
            text_tokens = clip.tokenize([text], truncate=True).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.squeeze(0).cpu()
    
    def encode_texts_batch(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        """Encode multiple texts in batches."""
        all_features = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            with torch.no_grad():
                text_tokens = clip.tokenize(batch_texts, truncate=True).to(self.device)
                text_features = self.model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                all_features.append(text_features.cpu())
        
        return torch.cat(all_features, dim=0)
    
    def compute_text_similarity(self, text1: str, text2: str) -> float:
        """Compute similarity between two texts."""
        features1 = self.encode_text(text1)
        features2 = self.encode_text(text2)
        
        similarity = torch.cosine_similarity(features1.unsqueeze(0), features2.unsqueeze(0))
        return similarity.item()
    
    def find_most_similar_texts(
        self,
        query_text: str,
        candidate_texts: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Find most similar texts to a query."""
        query_features = self.encode_text(query_text)
        candidate_features = self.encode_texts_batch(candidate_texts)
        
        # Compute similarities
        similarities = torch.cosine_similarity(
            query_features.unsqueeze(0),
            candidate_features
        )
        
        # Get top-k indices
        top_indices = torch.topk(similarities, top_k).indices
        
        results = []
        for idx in top_indices:
            text = candidate_texts[idx.item()]
            similarity = similarities[idx].item()
            results.append((text, similarity))
        
        return results


class CLIPImageEncoder:
    """CLIP image encoder for processing visual content."""
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        # Load CLIP model
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        
        # Freeze CLIP parameters
        for param in self.model.parameters():
            param.requires_grad = False
    
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode a single PIL image."""
        with torch.no_grad():
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            image_features = self.model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.squeeze(0).cpu()
    
    def encode_image_from_path(self, image_path: str) -> torch.Tensor:
        """Encode image from file path."""
        try:
            image = Image.open(image_path).convert('RGB')
            return self.encode_image(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return zero vector if image loading fails
            return torch.zeros(512)  # CLIP ViT-B/32 output dimension
    
    def encode_images_batch(self, images: List[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Encode multiple images in batches."""
        all_features = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            image_tensors = []
            
            for img in batch_images:
                image_tensor = self.preprocess(img).to(self.device)
                image_tensors.append(image_tensor)
            
            image_tensors = torch.stack(image_tensors)
            
            with torch.no_grad():
                image_features = self.model.encode_image(image_tensors)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                all_features.append(image_features.cpu())
        
        return torch.cat(all_features, dim=0)
    
    def compute_image_similarity(self, image1: Image.Image, image2: Image.Image) -> float:
        """Compute similarity between two images."""
        features1 = self.encode_image(image1)
        features2 = self.encode_image(image2)
        
        similarity = torch.cosine_similarity(features1.unsqueeze(0), features2.unsqueeze(0))
        return similarity.item()
    
    def compute_text_image_similarity(self, text: str, image: Image.Image) -> float:
        """Compute similarity between text and image."""
        text_features = self.model.encode_text(clip.tokenize([text], truncate=True).to(self.device))
        image_features = self.model.encode_image(self.preprocess(image).unsqueeze(0).to(self.device))
        
        # Normalize features
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        similarity = torch.cosine_similarity(text_features, image_features)
        return similarity.item()


class CLIPMultiModalEncoder:
    """Multi-modal CLIP encoder for text and image processing."""
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.text_encoder = CLIPTextEncoder(model_name, device)
        self.image_encoder = CLIPImageEncoder(model_name, device)
        self.model = self.text_encoder.model
        self.preprocess = self.text_encoder.preprocess
    
    def encode_text_image_pair(
        self,
        text: str,
        image: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode text and image pair."""
        text_features = self.text_encoder.encode_text(text)
        image_features = self.image_encoder.encode_image(image)
        return text_features, image_features
    
    def compute_alignment_score(self, text: str, image: Image.Image) -> float:
        """Compute text-image alignment score."""
        return self.image_encoder.compute_text_image_similarity(text, image)
    
    def find_best_matching_images(
        self,
        query_text: str,
        images: List[Image.Image],
        top_k: int = 5
    ) -> List[Tuple[Image.Image, float]]:
        """Find best matching images for a text query."""
        text_features = self.text_encoder.encode_text(query_text)
        image_features = self.image_encoder.encode_images_batch(images)
        
        # Compute similarities
        similarities = torch.cosine_similarity(
            text_features.unsqueeze(0),
            image_features
        )
        
        # Get top-k indices
        top_indices = torch.topk(similarities, top_k).indices
        
        results = []
        for idx in top_indices:
            image = images[idx.item()]
            similarity = similarities[idx].item()
            results.append((image, similarity))
        
        return results
    
    def find_best_matching_texts(
        self,
        query_image: Image.Image,
        texts: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Find best matching texts for an image query."""
        image_features = self.image_encoder.encode_image(query_image)
        text_features = self.text_encoder.encode_texts_batch(texts)
        
        # Compute similarities
        similarities = torch.cosine_similarity(
            image_features.unsqueeze(0),
            text_features
        )
        
        # Get top-k indices
        top_indices = torch.topk(similarities, top_k).indices
        
        results = []
        for idx in top_indices:
            text = texts[idx.item()]
            similarity = similarities[idx].item()
            results.append((text, similarity))
        
        return results


class CLIPFeatureExtractor:
    """Feature extractor for user behavior analysis using CLIP."""
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = CLIPMultiModalEncoder(model_name, device)
    
    def extract_user_features(
        self,
        reviews: List[str],
        image_paths: List[str],
        aggregation_method: str = "mean"
    ) -> Dict[str, torch.Tensor]:
        """Extract aggregated features for a user."""
        features = {}
        
        # Extract text features from reviews
        if reviews:
            text_features = self.encoder.text_encoder.encode_texts_batch(reviews)
            
            if aggregation_method == "mean":
                features['text_features'] = text_features.mean(dim=0)
            elif aggregation_method == "max":
                features['text_features'] = text_features.max(dim=0)[0]
            elif aggregation_method == "concat":
                # Truncate to fixed length for consistency
                max_reviews = 10
                if len(text_features) > max_reviews:
                    text_features = text_features[:max_reviews]
                # Pad if necessary
                while len(text_features) < max_reviews:
                    text_features = torch.cat([text_features, torch.zeros(1, text_features.shape[1])])
                features['text_features'] = text_features.flatten()
        else:
            # Default text features
            features['text_features'] = torch.zeros(512)
        
        # Extract image features from image paths
        if image_paths:
            images = []
            for path in image_paths:
                try:
                    image = Image.open(path).convert('RGB')
                    images.append(image)
                except Exception as e:
                    print(f"Error loading image {path}: {e}")
                    continue
            
            if images:
                image_features = self.encoder.image_encoder.encode_images_batch(images)
                
                if aggregation_method == "mean":
                    features['image_features'] = image_features.mean(dim=0)
                elif aggregation_method == "max":
                    features['image_features'] = image_features.max(dim=0)[0]
                elif aggregation_method == "concat":
                    # Similar to text features
                    max_images = 5
                    if len(image_features) > max_images:
                        image_features = image_features[:max_images]
                    while len(image_features) < max_images:
                        image_features = torch.cat([image_features, torch.zeros(1, image_features.shape[1])])
                    features['image_features'] = image_features.flatten()
            else:
                features['image_features'] = torch.zeros(512)
        else:
            features['image_features'] = torch.zeros(512)
        
        return features
    
    def compute_content_alignment_scores(
        self,
        content_descriptions: List[str],
        content_images: List[Image.Image]
    ) -> List[float]:
        """Compute alignment scores between content descriptions and images."""
        scores = []
        
        for desc, img in zip(content_descriptions, content_images):
            score = self.encoder.compute_alignment_score(desc, img)
            scores.append(score)
        
        return scores
    
    def extract_semantic_features(
        self,
        text_data: List[str],
        image_data: List[str]
    ) -> torch.Tensor:
        """Extract semantic features from text and image data."""
        all_features = []
        
        # Process text data
        if text_data:
            text_features = self.encoder.text_encoder.encode_texts_batch(text_data)
            all_features.append(text_features.mean(dim=0))
        
        # Process image data
        if image_data:
            images = []
            for path in image_data:
                try:
                    image = Image.open(path).convert('RGB')
                    images.append(image)
                except:
                    continue
            
            if images:
                image_features = self.encoder.image_encoder.encode_images_batch(images)
                all_features.append(image_features.mean(dim=0))
        
        if all_features:
            return torch.cat(all_features, dim=0)
        else:
            return torch.zeros(512)


def load_clip_model(model_name: str = "ViT-B/32", device: str = None) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Load CLIP model and return model and preprocess function."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(model_name, device=device)
    return model, preprocess


def create_clip_embeddings(
    texts: List[str],
    images: List[str],
    model_name: str = "ViT-B/32",
    batch_size: int = 32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create CLIP embeddings for texts and images."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device)
    
    # Process texts
    text_features = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        text_tokens = clip.tokenize(batch_texts, truncate=True).to(device)
        
        with torch.no_grad():
            batch_features = model.encode_text(text_tokens)
            batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
            text_features.append(batch_features.cpu())
    
    text_embeddings = torch.cat(text_features, dim=0)
    
    # Process images
    image_features = []
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i + batch_size]
        image_tensors = []
        
        for img_path in batch_images:
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = preprocess(image).to(device)
                image_tensors.append(image_tensor)
            except:
                # Create zero tensor for failed images
                image_tensors.append(torch.zeros(3, 224, 224).to(device))
        
        if image_tensors:
            image_tensors = torch.stack(image_tensors)
            
            with torch.no_grad():
                batch_features = model.encode_image(image_tensors)
                batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                image_features.append(batch_features.cpu())
    
    if image_features:
        image_embeddings = torch.cat(image_features, dim=0)
    else:
        image_embeddings = torch.zeros(len(images), 512)
    
    return text_embeddings, image_embeddings
