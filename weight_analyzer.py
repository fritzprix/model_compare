"""
Module for analyzing weight similarities between models
"""
import torch
import numpy as np
from transformers import AutoModel
from typing import Dict, List, Tuple
from tqdm import tqdm
from scipy.spatial.distance import cosine


class WeightAnalyzer:
    """Analyze and compare model weights"""
    
    def __init__(self, device: str = "cpu"):
        """
        Initialize weight analyzer
        
        Args:
            device: Device to load models on ('cpu' or 'cuda')
        """
        self.device = device
        
    def load_model(self, model_id: str) -> AutoModel:
        """
        Load model from Hugging Face
        
        Args:
            model_id: Hugging Face model ID
            
        Returns:
            Loaded model
        """
        print(f"Loading model {model_id}...")
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map=self.device,
            low_cpu_mem_usage=True
        )
        return model
    
    def get_all_weights(self, model: AutoModel) -> Dict[str, torch.Tensor]:
        """
        Extract all weights from model
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary mapping parameter names to tensors
        """
        weights = {}
        for name, param in model.named_parameters():
            weights[name] = param.detach().cpu()
        return weights
    
    def compute_cosine_similarity(
        self, 
        weights1: Dict[str, torch.Tensor], 
        weights2: Dict[str, torch.Tensor]
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute cosine similarity between two sets of weights
        
        Args:
            weights1: First model's weights
            weights2: Second model's weights
            
        Returns:
            Tuple of (overall_similarity, layer_wise_similarities)
        """
        layer_similarities = {}
        all_similarities = []
        
        # Find common parameter names
        common_params = set(weights1.keys()) & set(weights2.keys())
        
        print(f"\nComputing cosine similarity for {len(common_params)} parameters...")
        
        for name in tqdm(sorted(common_params)):
            w1 = weights1[name].flatten().numpy()
            w2 = weights2[name].flatten().numpy()
            
            # Compute cosine similarity (1 - cosine distance)
            similarity = 1 - cosine(w1, w2)
            layer_similarities[name] = similarity
            all_similarities.append(similarity)
        
        overall_similarity = np.mean(all_similarities)
        
        return overall_similarity, layer_similarities
    
    def analyze_layer_groups(
        self, 
        layer_similarities: Dict[str, float]
    ) -> Dict[str, Dict]:
        """
        Group similarities by layer type
        
        Args:
            layer_similarities: Dictionary of parameter-wise similarities
            
        Returns:
            Dictionary with grouped statistics
        """
        groups = {
            "embedding": [],
            "attention": [],
            "mlp": [],
            "layernorm": [],
            "lm_head": [],
            "other": []
        }
        
        for name, sim in layer_similarities.items():
            if "embed" in name:
                groups["embedding"].append(sim)
            elif "self_attn" in name or "attention" in name:
                groups["attention"].append(sim)
            elif "mlp" in name or "fc" in name:
                groups["mlp"].append(sim)
            elif "norm" in name or "ln" in name:
                groups["layernorm"].append(sim)
            elif "lm_head" in name:
                groups["lm_head"].append(sim)
            else:
                groups["other"].append(sim)
        
        # Compute statistics for each group
        stats = {}
        for group_name, values in groups.items():
            if values:
                stats[group_name] = {
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "min": np.min(values),
                    "max": np.max(values),
                    "count": len(values)
                }
        
        return stats
    
    def get_layer_wise_similarities(
        self,
        layer_similarities: Dict[str, float]
    ) -> List[float]:
        """
        Extract per-layer similarities for transformer blocks
        
        Args:
            layer_similarities: Dictionary of parameter-wise similarities
            
        Returns:
            List of average similarities per layer
        """
        layer_dict = {}
        
        for name, sim in layer_similarities.items():
            # Extract layer number if present
            if "layers." in name:
                parts = name.split(".")
                layer_idx = None
                for i, part in enumerate(parts):
                    if part == "layers" and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                            break
                        except ValueError:
                            continue
                
                if layer_idx is not None:
                    if layer_idx not in layer_dict:
                        layer_dict[layer_idx] = []
                    layer_dict[layer_idx].append(sim)
        
        # Compute average per layer
        layer_avgs = []
        for idx in sorted(layer_dict.keys()):
            layer_avgs.append(np.mean(layer_dict[idx]))
        
        return layer_avgs
