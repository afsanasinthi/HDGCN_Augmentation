"""
Combine results from all 3 splits into a single final results file
"""
import os
from datetime import datetime

def read_result_file(filename):
    """Read a single result file and extract accuracy values"""
    if not os.path.exists(filename):
        return None
    
    with open(filename, 'r') as f:
        content = f.read()
    
    # Extract Top-1 and Top-5 accuracy
    top1_acc = None
    top5_acc = None
    
    for line in content.split('\n'):
        if 'Top-1 Accuracy:' in line:
            top1_acc = float(line.split(':')[1].strip().replace('%', ''))
        elif 'Top-5 Accuracy:' in line:
            top5_acc = float(line.split(':')[1].strip().replace('%', ''))
    
    return {'top1': top1_acc, 'top5': top5_acc}

if __name__ == "__main__":
    print("Combining results from all splits...")
    
    results = []
    for split_num in range(1, 4):
        filename = f'results_split{split_num}.txt'
        result = read_result_file(filename)
        if result:
            results.append(result)
            print(f"  Split {split_num}: Top-1 = {result['top1']:.4f}%, Top-5 = {result['top5']:.4f}%")
        else:
            print(f"  Split {split_num}: Results file not found!")
    
    if len(results) == 0:
        print("\nError: No result files found!")
        print("Please run the evaluations first.")
        exit(1)
    
    # Calculate average
    avg_top1 = sum([r['top1'] for r in results]) / len(results)
    avg_top5 = sum([r['top5'] for r in results]) / len(results)
    
    # Calculate std
    std_top1 = (sum([(r['top1'] - avg_top1)**2 for r in results]) / len(results))**0.5
    std_top5 = (sum([(r['top5'] - avg_top5)**2 for r in results]) / len(results))**0.5
    
    # Write combined results
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open('final_results.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("HD-GCN: Final Combined Results for Custom Splits\n")
        f.write("="*70 + "\n\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Dataset: NTU RGB+D 60\n")
        f.write(f"Protocol: Custom Cross-Subject (10 train, 30 test subjects)\n")
        f.write(f"Number of Splits: {len(results)}\n")
        f.write(f"Models per Split: 6 (Joint CoM 1, Bone CoM 1, Joint CoM 2, Bone CoM 2, Joint CoM 21, Bone CoM 21)\n\n")
        
        f.write("="*70 + "\n")
        f.write("Individual Split Results:\n")
        f.write("="*70 + "\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"Split {i}:\n")
            f.write(f"  Top-1 Accuracy: {result['top1']:.4f}%\n")
            f.write(f"  Top-5 Accuracy: {result['top5']:.4f}%\n\n")
        
        f.write("="*70 + "\n")
        f.write("Summary Statistics:\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Top-1 Accuracy:\n")
        f.write(f"  Average: {avg_top1:.4f}%\n")
        f.write(f"  Std Dev: {std_top1:.4f}%\n")
        f.write(f"  Range: [{min([r['top1'] for r in results]):.4f}%, {max([r['top1'] for r in results]):.4f}%]\n\n")
        
        f.write(f"Top-5 Accuracy:\n")
        f.write(f"  Average: {avg_top5:.4f}%\n")
        f.write(f"  Std Dev: {std_top5:.4f}%\n")
        f.write(f"  Range: [{min([r['top5'] for r in results]):.4f}%, {max([r['top5'] for r in results]):.4f}%]\n\n")
        
        f.write("="*70 + "\n")
        f.write("Detailed Information:\n")
        f.write("="*70 + "\n\n")
        
        f.write("Training Configuration:\n")
        f.write("  - Epochs: 90\n")
        f.write("  - Base Learning Rate: 0.1\n")
        f.write("  - Batch Size: 64\n")
        f.write("  - Optimizer: SGD with Nesterov momentum\n")
        f.write("  - Weight Decay: 0.0004\n")
        f.write("  - Warm-up Epochs: 5\n\n")
        
        f.write("Data Augmentation (Training):\n")
        f.write("  - Random Rotation: Yes\n")
        f.write("  - Random Temporal Sampling: Yes (p_interval: [0.5, 1])\n")
        f.write("  - Window Size: 64 frames\n\n")
        
        f.write("Model Architecture:\n")
        f.write("  - Base Model: HD-GCN (Hierarchically Decomposed GCN)\n")
        f.write("  - Hierarchical Decomposition: 3 Centers of Mass (CoM 1, 2, 21)\n")
        f.write("  - Input Modalities: Joint + Bone\n")
        f.write("  - Ensemble Method: Six-way fusion (normalized score averaging)\n\n")
        
        f.write("="*70 + "\n")
        f.write(f"Results saved at: {timestamp}\n")
        f.write("="*70 + "\n")
    
    print(f"\nFinal combined results saved to: final_results.txt")
    print(f"\nSummary:")
    print(f"  Average Top-1 Accuracy: {avg_top1:.4f}% ± {std_top1:.4f}%")
    print(f"  Average Top-5 Accuracy: {avg_top5:.4f}% ± {std_top5:.4f}%")

