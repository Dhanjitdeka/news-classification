"""
Model Evaluation and Comparison

Comprehensive evaluation of news classification models with metrics and visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from typing import Dict, List, Tuple, Any
import time
import json
import os
from classifiers import TraditionalMLClassifier, NeuralNetworkClassifier


class ModelEvaluator:
    """Comprehensive model evaluation and comparison."""
    
    def __init__(self, unique_labels: List[str]):
        """
        Initialize the evaluator.
        
        Args:
            unique_labels: List of unique class labels
        """
        self.unique_labels = unique_labels
        self.num_classes = len(unique_labels)
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def evaluate_single_model(self, model, X_test: np.ndarray, y_test: np.ndarray,
                            model_name: str) -> Dict[str, Any]:
        """
        Evaluate a single model.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"Evaluating {model_name}...")
        
        # Make predictions
        start_time = time.time()
        y_pred = model.predict(X_test)
        prediction_time = time.time() - start_time
        
        # Get prediction probabilities if available
        try:
            y_pred_proba = model.predict_proba(X_test)
        except:
            y_pred_proba = None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'prediction_time': prediction_time,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Prediction time: {prediction_time:.4f} seconds")
        
        return results
    
    def evaluate_all_models(self, models: Dict[str, Any], X_test: np.ndarray, 
                          y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate all models and return comprehensive results.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation results for all models
        """
        all_results = {}
        
        for model_name, model in models.items():
            results = self.evaluate_single_model(model, X_test, y_test, model_name)
            all_results[model_name] = results
        
        return all_results
    
    def create_comparison_plots(self, results: Dict[str, Dict[str, Any]], 
                              output_dir: str = 'news_category_sorter/results'):
        """Create comprehensive comparison plots."""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Accuracy comparison
        self._plot_accuracy_comparison(results, output_dir)
        
        # 2. Training time comparison
        self._plot_training_time_comparison(results, output_dir)
        
        # 3. Confusion matrices
        self._plot_confusion_matrices(results, output_dir)
        
        # 4. Per-class performance
        self._plot_per_class_performance(results, output_dir)
        
        # 5. Model comparison radar chart
        self._plot_radar_chart(results, output_dir)
        
        print(f"All plots saved to {output_dir}")
    
    def _plot_accuracy_comparison(self, results: Dict[str, Dict[str, Any]], output_dir: str):
        """Plot accuracy comparison across models."""
        model_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in model_names]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, accuracies, color='skyblue', edgecolor='navy', alpha=0.7)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
        plt.xlabel('Models', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.ylim(0, 1)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(output_dir, 'accuracy_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_training_time_comparison(self, results: Dict[str, Dict[str, Any]], output_dir: str):
        """Plot training time comparison."""
        model_names = list(results.keys())
        training_times = []
        
        for name in model_names:
            if 'training_time' in results[name]:
                training_times.append(results[name]['training_time'])
            else:
                training_times.append(0)  # Unknown training time
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, training_times, color='lightcoral', edgecolor='darkred', alpha=0.7)
        
        # Add value labels
        for bar, time_val in zip(bars, training_times):
            if time_val > 0:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(training_times)*0.01,
                        f'{time_val:.1f}s', ha='center', va='bottom', fontweight='bold')
        
        plt.title('Model Training Time Comparison', fontsize=16, fontweight='bold')
        plt.xlabel('Models', fontsize=12)
        plt.ylabel('Training Time (seconds)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(output_dir, 'training_time_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrices(self, results: Dict[str, Dict[str, Any]], output_dir: str):
        """Plot confusion matrices for all models."""
        n_models = len(results)
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, (model_name, result) in enumerate(results.items()):
            if i >= 4:  # Limit to 4 models for readability
                break
                
            cm = result['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.unique_labels,
                       yticklabels=self.unique_labels,
                       ax=axes[i])
            
            axes[i].set_title(f'{model_name.title()} Confusion Matrix', fontweight='bold')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        # Hide unused subplots
        for i in range(len(results), 4):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_performance(self, results: Dict[str, Dict[str, Any]], output_dir: str):
        """Plot per-class F1 scores for all models."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(self.unique_labels))
        width = 0.2
        
        for i, (model_name, result) in enumerate(results.items()):
            f1_scores = result['f1_per_class']
            ax.bar(x + i * width, f1_scores, width, label=model_name, alpha=0.8)
        
        ax.set_xlabel('Categories', fontsize=12)
        ax.set_ylabel('F1-Score', fontsize=12)
        ax.set_title('Per-Class F1-Score Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x + width * (len(results) - 1) / 2)
        ax.set_xticklabels(self.unique_labels, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'per_class_f1_scores.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_radar_chart(self, results: Dict[str, Dict[str, Any]], output_dir: str):
        """Create radar chart comparing model performance."""
        # Prepare data for radar chart
        metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        for model_name, result in results.items():
            values = [result[metric] for metric in metrics]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name)
            ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Radar Chart', size=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'performance_radar_chart.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_detailed_report(self, results: Dict[str, Dict[str, Any]], 
                               output_dir: str = 'news_category_sorter/results') -> str:
        """Generate detailed evaluation report."""
        os.makedirs(output_dir, exist_ok=True)
        
        report_path = os.path.join(output_dir, 'evaluation_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("NEWS CATEGORY CLASSIFICATION - EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            # Summary table
            f.write("MODEL PERFORMANCE SUMMARY\n")
            f.write("-" * 30 + "\n")
            f.write(f"{'Model':<20} {'Accuracy':<10} {'F1-Score':<10} {'Training Time':<15}\n")
            f.write("-" * 60 + "\n")
            
            for model_name, result in results.items():
                accuracy = result['accuracy']
                f1 = result['f1_weighted']
                training_time = result.get('training_time', 'N/A')
                if isinstance(training_time, (int, float)):
                    training_time = f"{training_time:.1f}s"
                
                f.write(f"{model_name:<20} {accuracy:<10.4f} {f1:<10.4f} {training_time:<15}\n")
            
            f.write("\n" + "=" * 60 + "\n\n")
            
            # Detailed results for each model
            for model_name, result in results.items():
                f.write(f"DETAILED RESULTS - {model_name.upper()}\n")
                f.write("-" * 40 + "\n")
                f.write(f"Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"Precision (Weighted): {result['precision_weighted']:.4f}\n")
                f.write(f"Recall (Weighted): {result['recall_weighted']:.4f}\n")
                f.write(f"F1-Score (Weighted): {result['f1_weighted']:.4f}\n")
                f.write(f"Prediction Time: {result['prediction_time']:.4f} seconds\n")
                
                # Per-class metrics
                f.write(f"\nPer-Class F1-Scores:\n")
                for i, label in enumerate(self.unique_labels):
                    f.write(f"  {label}: {result['f1_per_class'][i]:.4f}\n")
                
                f.write("\n" + "=" * 60 + "\n\n")
        
        print(f"Detailed report saved to {report_path}")
        return report_path
    
    def save_results_json(self, results: Dict[str, Dict[str, Any]], 
                         output_dir: str = 'news_category_sorter/results'):
        """Save results to JSON file."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for model_name, result in results.items():
            json_result = {}
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    json_result[key] = value.tolist()
                elif isinstance(value, np.integer):
                    json_result[key] = int(value)
                elif isinstance(value, np.floating):
                    json_result[key] = float(value)
                else:
                    json_result[key] = value
            json_results[model_name] = json_result
        
        json_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to {json_path}")
        return json_path


def main():
    """Test the evaluation module."""
    print("Evaluation module ready!")
    print("Use ModelEvaluator to evaluate and compare models")


if __name__ == "__main__":
    main()

