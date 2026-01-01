"""
Main script for model comparison experiment
"""
import argparse
import sys
from pathlib import Path

# Import modules
from config import MODELS, COMPARISON_PAIRS, ARCH_PARAMS, OUTPUT_DIR, REPORT_FILE
from architecture_checker import ArchitectureChecker
from weight_analyzer import WeightAnalyzer
from report_generator import ReportGenerator


def main():
    parser = argparse.ArgumentParser(description='Compare LLM models architecture and weights')
    parser.add_argument('--device', type=str, default='cpu', 
                       help='Device to use (cpu or cuda)')
    parser.add_argument('--skip-weights', action='store_true',
                       help='Skip weight comparison (only compare architectures)')
    parser.add_argument('--output-dir', type=str, default=OUTPUT_DIR,
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Model Comparison Experiment")
    print("="*80)
    print()
    
    # Initialize components
    arch_checker = ArchitectureChecker(ARCH_PARAMS)
    weight_analyzer = WeightAnalyzer(device=args.device) if not args.skip_weights else None
    report_gen = ReportGenerator(args.output_dir)
    
    # Storage for results
    arch_results = {}
    weight_results = {}
    
    print("📋 Models to compare:")
    for key, info in MODELS.items():
        print(f"  - {key}: {info['name']} ({info['id']})")
    print()
    
    # Run comparisons
    for pair_idx, (model1_key, model2_key, description) in enumerate(COMPARISON_PAIRS):
        print("="*80)
        print(f"Comparison {pair_idx + 1}: {description}")
        print(f"Models: {model1_key} vs {model2_key}")
        print("="*80)
        print()
        
        model1_info = MODELS[model1_key]
        model2_info = MODELS[model2_key]
        
        # ========================================
        # Part 1: Architecture Comparison
        # ========================================
        print("🔍 Step 1: Comparing Architectures...")
        print("-"*80)
        
        try:
            config1 = arch_checker.load_config(model1_info['id'])
            config2 = arch_checker.load_config(model2_info['id'])
            
            is_identical, comparison = arch_checker.compare_configs(config1, config2)
            summary1 = arch_checker.get_model_summary(config1)
            summary2 = arch_checker.get_model_summary(config2)
            
            # Store results
            comparison_key = f"{model1_key}_vs_{model2_key}"
            arch_results[comparison_key] = {
                'title': description,
                'model1_key': model1_key,
                'model2_key': model2_key,
                'identical': is_identical,
                'comparison': comparison,
                'model1_summary': summary1,
                'model2_summary': summary2
            }
            
            print(f"✅ Architecture comparison complete")
            print(f"   Identical: {'Yes' if is_identical else 'No'}")
            print()
            
            if not is_identical:
                print("⚠️  Warning: Architectures are not identical!")
                print("   Weight comparison may not be meaningful.")
                print()
            
        except Exception as e:
            print(f"❌ Error comparing architectures: {e}")
            print()
            continue
        
        # ========================================
        # Part 2: Weight Similarity Analysis
        # ========================================
        if not args.skip_weights and is_identical:
            print("🔍 Step 2: Analyzing Weight Similarities...")
            print("-"*80)
            
            try:
                # Load models
                model1 = weight_analyzer.load_model(model1_info['id'])
                model2 = weight_analyzer.load_model(model2_info['id'])
                
                # Extract weights
                print("Extracting weights from Model 1...")
                weights1 = weight_analyzer.get_all_weights(model1)
                print(f"  Found {len(weights1)} parameters")
                
                print("Extracting weights from Model 2...")
                weights2 = weight_analyzer.get_all_weights(model2)
                print(f"  Found {len(weights2)} parameters")
                
                # Compute similarities
                overall_sim, layer_sims = weight_analyzer.compute_cosine_similarity(
                    weights1, weights2
                )
                
                print(f"\n✅ Overall Cosine Similarity: {overall_sim:.6f}")
                
                # Analyze by layer groups
                group_stats = weight_analyzer.analyze_layer_groups(layer_sims)
                
                print("\n📊 Layer Group Statistics:")
                for group_name, stats in group_stats.items():
                    print(f"  {group_name}: mean={stats['mean']:.4f}, "
                          f"std={stats['std']:.4f} (n={stats['count']})")
                
                # Get layer-wise similarities
                layerwise_sims = weight_analyzer.get_layer_wise_similarities(layer_sims)
                
                # Generate plots
                print("\n📈 Generating visualizations...")
                layerwise_plot = report_gen.plot_layerwise_similarity(
                    layerwise_sims, 
                    f"{model1_key}_vs_{model2_key}"
                )
                
                # Store results
                weight_results[comparison_key] = {
                    'title': description,
                    'model1_key': model1_key,
                    'model2_key': model2_key,
                    'overall_similarity': overall_sim,
                    'layer_similarities': layer_sims,
                    'group_stats': group_stats,
                    'layerwise_similarities': layerwise_sims,
                    'layerwise_plot': layerwise_plot
                }
                
                print("✅ Weight analysis complete")
                print()
                
                # Clean up to free memory
                del model1, model2, weights1, weights2
                
            except Exception as e:
                print(f"❌ Error analyzing weights: {e}")
                import traceback
                traceback.print_exc()
                print()
        
        elif not is_identical:
            print("⏭️  Skipping weight comparison (architectures not identical)")
            print()
        
        print()
    
    # ========================================
    # Generate Final Report
    # ========================================
    print("="*80)
    print("📝 Generating Final Report...")
    print("="*80)
    print()
    
    try:
        report_path = report_gen.generate_report(
            models_info=MODELS,
            arch_results=arch_results,
            weight_results=weight_results,
            report_file=REPORT_FILE
        )
        
        print()
        print("="*80)
        print("✅ Experiment Complete!")
        print("="*80)
        print(f"\n📄 Report: {report_path}")
        print(f"📁 All outputs: {Path(args.output_dir).absolute()}")
        print()
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
