"""
Module for comparing model architectures
"""
from transformers import AutoConfig
from typing import Dict, List, Tuple


class ArchitectureChecker:
    """Compare architecture configurations of models"""
    
    def __init__(self, config_params: List[str]):
        """
        Initialize with list of config parameters to compare
        
        Args:
            config_params: List of attribute names to compare
        """
        self.config_params = config_params
    
    def load_config(self, model_id: str) -> AutoConfig:
        """
        Load model configuration from Hugging Face
        
        Args:
            model_id: Hugging Face model ID
            
        Returns:
            Model configuration object
        """
        print(f"Loading config for {model_id}...")
        return AutoConfig.from_pretrained(model_id)
    
    def compare_configs(self, config1: AutoConfig, config2: AutoConfig) -> Tuple[bool, Dict]:
        """
        Compare two model configurations
        
        Args:
            config1: First model config
            config2: Second model config
            
        Returns:
            Tuple of (is_identical, comparison_dict)
        """
        comparison = {}
        is_identical = True
        
        for param in self.config_params:
            val1 = getattr(config1, param, None)
            val2 = getattr(config2, param, None)
            
            matches = val1 == val2
            comparison[param] = {
                "model1": val1,
                "model2": val2,
                "match": matches
            }
            
            if not matches:
                is_identical = False
        
        return is_identical, comparison
    
    def get_model_summary(self, config: AutoConfig) -> Dict:
        """
        Get summary of model architecture
        
        Args:
            config: Model configuration
            
        Returns:
            Dictionary with architecture summary
        """
        summary = {}
        
        for param in self.config_params:
            summary[param] = getattr(config, param, "N/A")
        
        # Calculate total parameters (approximate)
        if hasattr(config, 'hidden_size') and hasattr(config, 'num_hidden_layers'):
            h = config.hidden_size
            n = config.num_hidden_layers
            vocab = config.vocab_size if hasattr(config, 'vocab_size') else 32000
            intermediate = config.intermediate_size if hasattr(config, 'intermediate_size') else h * 4
            
            # Rough parameter count
            embed_params = vocab * h
            attention_params = n * (4 * h * h)  # Q, K, V, O projections
            ffn_params = n * (2 * h * intermediate)  # Up and down projections
            total_params = embed_params + attention_params + ffn_params
            
            summary['estimated_params'] = f"{total_params / 1e9:.2f}B"
        
        return summary
