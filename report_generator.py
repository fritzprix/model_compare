"""
Module for generating comparison reports
"""
from datetime import datetime
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path


class ReportGenerator:
    """Generate markdown reports and visualizations"""
    
    def __init__(self, output_dir: str):
        """
        Initialize report generator
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def generate_report(
        self,
        models_info: Dict,
        arch_results: Dict,
        weight_results: Dict,
        report_file: str
    ):
        """
        Generate comprehensive markdown report
        
        Args:
            models_info: Information about models being compared
            arch_results: Architecture comparison results
            weight_results: Weight similarity results
            report_file: Output filename
        """
        report_path = self.output_dir / report_file
        
        with open(report_path, 'w', encoding='utf-8') as f:
            # Header
            f.write("# Model Comparison Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            # Models overview
            f.write("## 1. Models Overview\n\n")
            for model_key, model_info in models_info.items():
                f.write(f"### Model {model_key}\n")
                f.write(f"- **Name:** {model_info['name']}\n")
                f.write(f"- **ID:** `{model_info['id']}`\n")
                f.write(f"- **Description:** {model_info['description']}\n\n")
            
            f.write("---\n\n")
            
            # Architecture comparison
            f.write("## 2. Architecture Comparison\n\n")
            
            for comparison_key, result in arch_results.items():
                f.write(f"### {result['title']}\n\n")
                f.write(f"**Models:** {result['model1_key']} vs {result['model2_key']}\n\n")
                f.write(f"**Architectures Identical:** {'✅ Yes' if result['identical'] else '❌ No'}\n\n")
                
                # Architecture table
                f.write("| Parameter | Model 1 | Model 2 | Match |\n")
                f.write("|-----------|---------|---------|-------|\n")
                
                for param, values in result['comparison'].items():
                    match_icon = "✅" if values['match'] else "❌"
                    f.write(f"| {param} | {values['model1']} | {values['model2']} | {match_icon} |\n")
                
                f.write("\n")
                
                # Model summaries
                f.write("#### Model 1 Summary\n\n")
                for key, value in result['model1_summary'].items():
                    f.write(f"- **{key}:** {value}\n")
                f.write("\n")
                
                f.write("#### Model 2 Summary\n\n")
                for key, value in result['model2_summary'].items():
                    f.write(f"- **{key}:** {value}\n")
                f.write("\n")
            
            f.write("---\n\n")
            
            # Weight similarity results
            f.write("## 3. Weight Similarity Analysis\n\n")
            
            for comparison_key, result in weight_results.items():
                f.write(f"### {result['title']}\n\n")
                f.write(f"**Models:** {result['model1_key']} vs {result['model2_key']}\n\n")
                f.write(f"**Overall Cosine Similarity:** {result['overall_similarity']:.6f}\n\n")
                
                # Interpretation
                if result['overall_similarity'] > 0.95:
                    interpretation = "매우 높은 유사도 - 대부분의 가중치가 유지됨"
                elif result['overall_similarity'] > 0.8:
                    interpretation = "높은 유사도 - 상당한 가중치가 유지됨"
                elif result['overall_similarity'] > 0.5:
                    interpretation = "중간 유사도 - 일부 가중치가 변경됨"
                else:
                    interpretation = "낮은 유사도 - 가중치가 크게 다름"
                
                f.write(f"**Interpretation:** {interpretation}\n\n")
                
                # Layer group statistics
                if 'group_stats' in result:
                    f.write("#### Layer Group Statistics\n\n")
                    f.write("| Layer Group | Mean Similarity | Std Dev | Min | Max | Count |\n")
                    f.write("|-------------|-----------------|---------|-----|-----|-------|\n")
                    
                    for group_name, stats in result['group_stats'].items():
                        f.write(f"| {group_name} | {stats['mean']:.4f} | {stats['std']:.4f} | "
                               f"{stats['min']:.4f} | {stats['max']:.4f} | {stats['count']} |\n")
                    
                    f.write("\n")
                
                # Layer-wise visualization reference
                if 'layerwise_plot' in result:
                    f.write(f"#### Layer-wise Similarity Plot\n\n")
                    f.write(f"![Layer-wise Similarity]({result['layerwise_plot']})\n\n")
                
                f.write("\n")
            
            f.write("---\n\n")
            
            # Conclusions
            f.write("## 4. Conclusions\n\n")
            
            # Compare A vs A' and A vs B
            if len(weight_results) >= 2:
                keys = list(weight_results.keys())
                sim_1 = weight_results[keys[0]]['overall_similarity']
                sim_2 = weight_results[keys[1]]['overall_similarity']
                
                f.write("### Key Findings\n\n")
                f.write(f"1. **{weight_results[keys[0]]['title']}** (Similarity: {sim_1:.6f})\n")
                f.write(f"   - 동일 계통에서 파생된 모델 간의 유사도\n\n")
                
                f.write(f"2. **{weight_results[keys[1]]['title']}** (Similarity: {sim_2:.6f})\n")
                f.write(f"   - 독립적으로 학습된 모델 간의 유사도\n\n")
                
                f.write(f"3. **Difference:** {abs(sim_1 - sim_2):.6f}\n")
                f.write(f"   - Fine-tuning이 독립 학습에 비해 얼마나 더 원본을 보존하는지 확인\n\n")
            
            f.write("### Experimental Validity\n\n")
            f.write("이 실험은 다음을 확인합니다:\n\n")
            f.write("- ✅ 동일한 아키텍처에서 학습 방식(Fine-tuning vs Independent Pre-training)이 가중치 유사도에 미치는 영향\n")
            f.write("- ✅ RLHF/Instruction Tuning이 Base 모델의 가중치를 얼마나 보존하는지\n")
            f.write("- ✅ 독립적으로 학습된 모델이 완전히 다른 가중치 공간을 탐색하는지\n\n")
        
        print(f"✅ Report saved to: {report_path}")
        return report_path
    
    def plot_layerwise_similarity(
        self,
        layer_similarities: List[float],
        comparison_name: str
    ) -> str:
        """
        Create layer-wise similarity plot
        
        Args:
            layer_similarities: List of similarities per layer
            comparison_name: Name for the comparison
            
        Returns:
            Path to saved plot
        """
        plt.figure(figsize=(12, 6))
        
        layers = list(range(len(layer_similarities)))
        
        plt.plot(layers, layer_similarities, marker='o', linewidth=2, markersize=6)
        plt.xlabel('Layer Index', fontsize=12)
        plt.ylabel('Cosine Similarity', fontsize=12)
        plt.title(f'Layer-wise Weight Similarity: {comparison_name}', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1.05])
        
        # Add mean line
        mean_sim = np.mean(layer_similarities)
        plt.axhline(y=mean_sim, color='r', linestyle='--', label=f'Mean: {mean_sim:.4f}')
        plt.legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_filename = f"layerwise_{comparison_name.replace(' ', '_').replace('/', '_')}.png"
        plot_path = self.output_dir / plot_filename
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        print(f"✅ Layer-wise plot saved to: {plot_path}")
        return plot_filename
    
    def plot_similarity_heatmap(
        self,
        layer_similarities: Dict[str, float],
        comparison_name: str,
        top_n: int = 50
    ) -> str:
        """
        Create heatmap of parameter similarities
        
        Args:
            layer_similarities: Dictionary of parameter-wise similarities
            comparison_name: Name for the comparison
            top_n: Number of parameters to show
            
        Returns:
            Path to saved plot
        """
        # Sort by similarity
        sorted_items = sorted(layer_similarities.items(), key=lambda x: x[1])
        
        # Take top and bottom N
        selected_items = sorted_items[:top_n//2] + sorted_items[-top_n//2:]
        
        names = [item[0].split('.')[-2:] for item in selected_items]  # Shorten names
        names = ['.'.join(n) for n in names]
        values = [item[1] for item in selected_items]
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.2)))
        
        # Reshape for heatmap
        data = np.array(values).reshape(-1, 1)
        
        sns.heatmap(data, annot=True, fmt='.4f', cmap='RdYlGn', 
                   yticklabels=names, xticklabels=['Similarity'],
                   vmin=0, vmax=1, cbar_kws={'label': 'Cosine Similarity'})
        
        plt.title(f'Parameter Similarity Heatmap: {comparison_name}', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        plot_filename = f"heatmap_{comparison_name.replace(' ', '_').replace('/', '_')}.png"
        plot_path = self.output_dir / plot_filename
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Heatmap saved to: {plot_path}")
        return plot_filename
