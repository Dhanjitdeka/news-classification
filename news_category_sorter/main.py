"""
News Category Sorter - Main Pipeline

Orchestrates the complete news classification pipeline:
1. Generate synthetic news headlines
2. Create embeddings using sentence-transformers
3. Train multiple classifiers (traditional ML + neural networks)
4. Evaluate and compare models
5. Generate visualizations and reports
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_generator import NewsDataGenerator
from embeddings import NewsEmbeddings
from classifiers import train_all_classifiers, TraditionalMLClassifier, NeuralNetworkClassifier
from evaluate import ModelEvaluator


def setup_directories():
    """Create necessary directories."""
    directories = [
        'news_category_sorter/data',
        'news_category_sorter/models',
        'news_category_sorter/results'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def generate_data(samples_per_category: int = 300, force_regenerate: bool = False):
    """Generate synthetic news headlines."""
    data_path = "news_category_sorter/data/synthetic_news_data.csv"
    
    if os.path.exists(data_path) and not force_regenerate:
        print(f"Data already exists at {data_path}")
        print("Use --force-regenerate to regenerate data")
        return data_path
    
    print("Generating synthetic news headlines...")
    generator = NewsDataGenerator()
    df = generator.generate_dataset(samples_per_category=samples_per_category)
    generator.save_dataset(df, data_path)
    
    return data_path


def create_embeddings(data_path: str, force_recreate: bool = False):
    """Create embeddings for news headlines using sentence-transformers."""
    embeddings_path = "news_category_sorter/data/embeddings.pkl"
    
    if os.path.exists(embeddings_path) and not force_recreate:
        print(f"Embeddings already exist at {embeddings_path}")
        print("Use --force-recreate-embeddings to recreate embeddings")
        return embeddings_path
    
    print("Creating embeddings...")
    df = pd.read_csv(data_path)
    
    embedder = NewsEmbeddings()
    embeddings, labels, unique_labels = embedder.create_embeddings_for_dataset(df)
    embedder.save_embeddings(embeddings, labels, unique_labels, embeddings_path)
    
    return embeddings_path, unique_labels


def train_models(embeddings_path: str, unique_labels: list, force_retrain: bool = False):
    """Train all classification models."""
    models_dir = "news_category_sorter/models"
    
    # Check if models already exist
    model_files = [
        os.path.join(models_dir, "logistic_regression.pkl"),
        os.path.join(models_dir, "random_forest.pkl"),
        os.path.join(models_dir, "svm.pkl"),
        os.path.join(models_dir, "neural_network.pth")
    ]
    
    if all(os.path.exists(f) for f in model_files) and not force_retrain:
        print("Models already exist. Use --force-retrain to retrain models")
        return models_dir
    
    print("Loading embeddings...")
    embedder = NewsEmbeddings()
    embeddings, labels, _ = embedder.load_embeddings(embeddings_path)
    
    # Split data
    print("Splitting data into train/validation/test sets...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        embeddings, labels, test_size=0.3, random_state=42, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train all models
    print("\nTraining all models...")
    training_results, trained_models = train_all_classifiers(
        X_train, y_train, X_val, y_val, models_dir
    )
    
    # Save test data for evaluation
    test_data = {
        'X_test': X_test,
        'y_test': y_test,
        'unique_labels': unique_labels
    }
    np.save(os.path.join(models_dir, 'test_data.npy'), test_data)
    
    return models_dir, trained_models, X_test, y_test


def evaluate_models(models_dir: str, trained_models: dict, X_test: np.ndarray, 
                   y_test: np.ndarray, unique_labels: list):
    """Evaluate all trained models."""
    print("\nEvaluating models...")
    
    # Initialize evaluator
    evaluator = ModelEvaluator(unique_labels)
    
    # Evaluate all models
    results = evaluator.evaluate_all_models(trained_models, X_test, y_test)
    
    # Create visualizations
    print("Creating visualizations...")
    evaluator.create_comparison_plots(results)
    
    # Generate detailed report
    print("Generating detailed report...")
    report_path = evaluator.generate_detailed_report(results)
    
    # Save results to JSON
    json_path = evaluator.save_results_json(results)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"{'Model':<20} {'Accuracy':<10} {'F1-Score':<10} {'Training Time':<15}")
    print("-"*60)
    
    for model_name, result in results.items():
        accuracy = result['accuracy']
        f1 = result['f1_weighted']
        training_time = result.get('training_time', 'N/A')
        if isinstance(training_time, (int, float)):
            training_time = f"{training_time:.1f}s"
        
        print(f"{model_name:<20} {accuracy:<10.4f} {f1:<10.4f} {training_time:<15}")
    
    print(f"\nDetailed report: {report_path}")
    print(f"Results JSON: {json_path}")
    print(f"Visualizations saved to: news_category_sorter/results/")
    
    return results


def main():
    """Main pipeline execution."""
    parser = argparse.ArgumentParser(description='News Category Sorter Pipeline')
    parser.add_argument('--samples-per-category', type=int, default=300,
                       help='Number of samples per category (default: 300)')
    parser.add_argument('--force-regenerate', action='store_true',
                       help='Force regeneration of synthetic data')
    parser.add_argument('--force-recreate-embeddings', action='store_true',
                       help='Force recreation of embeddings')
    parser.add_argument('--force-retrain', action='store_true',
                       help='Force retraining of models')
    parser.add_argument('--skip-data-generation', action='store_true',
                       help='Skip data generation step')
    parser.add_argument('--skip-embeddings', action='store_true',
                       help='Skip embeddings creation step')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip model training step')
    parser.add_argument('--skip-evaluation', action='store_true',
                       help='Skip model evaluation step')
    
    args = parser.parse_args()
    
    print("NEWS CATEGORY SORTER PIPELINE")
    print("="*50)
    
    # Setup directories
    setup_directories()
    
    # Step 1: Generate data
    if not args.skip_data_generation:
        data_path = generate_data(args.samples_per_category, args.force_regenerate)
    else:
        data_path = "news_category_sorter/data/synthetic_news_data.csv"
        if not os.path.exists(data_path):
            print(f"Error: Data file not found at {data_path}")
            print("Please run without --skip-data-generation first")
            return
    
    # Step 2: Create embeddings
    if not args.skip_embeddings:
        embeddings_path, unique_labels = create_embeddings(data_path, args.force_recreate_embeddings)
    else:
        embeddings_path = "news_category_sorter/data/embeddings.pkl"
        if not os.path.exists(embeddings_path):
            print(f"Error: Embeddings file not found at {embeddings_path}")
            print("Please run without --skip-embeddings first")
            return
        
        # Load unique labels from embeddings
        embedder = NewsEmbeddings()
        _, _, unique_labels = embedder.load_embeddings(embeddings_path)
    
    # Step 3: Train models
    if not args.skip_training:
        models_dir, trained_models, X_test, y_test = train_models(
            embeddings_path, unique_labels, args.force_retrain
        )
    else:
        models_dir = "news_category_sorter/models"
        test_data_path = os.path.join(models_dir, 'test_data.npy')
        if not os.path.exists(test_data_path):
            print(f"Error: Test data not found at {test_data_path}")
            print("Please run without --skip-training first")
            return
        
        # Load test data
        test_data = np.load(test_data_path, allow_pickle=True).item()
        X_test = test_data['X_test']
        y_test = test_data['y_test']
        
        # Load trained models
        trained_models = {}
        model_files = {
            'logistic_regression': os.path.join(models_dir, 'logistic_regression.pkl'),
            'random_forest': os.path.join(models_dir, 'random_forest.pkl'),
            'svm': os.path.join(models_dir, 'svm.pkl'),
            'neural_network': os.path.join(models_dir, 'neural_network.pth')
        }
        
        for model_name, model_path in model_files.items():
            if os.path.exists(model_path):
                if model_name == 'neural_network':
                    model = NeuralNetworkClassifier(
                        input_dim=X_test.shape[1],
                        num_classes=len(unique_labels)
                    )
                    model.load_model(model_path)
                else:
                    model = TraditionalMLClassifier(model_name)
                    model.load_model(model_path)
                
                trained_models[model_name] = model
    
    # Step 4: Evaluate models
    if not args.skip_evaluation:
        results = evaluate_models(models_dir, trained_models, X_test, y_test, unique_labels)
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("Check the following directories for outputs:")
    print("- news_category_sorter/data/     : Generated data and embeddings")
    print("- news_category_sorter/models/    : Trained models")
    print("- news_category_sorter/results/   : Evaluation results and visualizations")


if __name__ == "__main__":
    main()

