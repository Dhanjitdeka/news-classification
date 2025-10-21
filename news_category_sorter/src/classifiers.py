"""
News Classification Models

Implements traditional ML classifiers and neural networks for news category classification.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Tuple, Any
import time
import joblib
import os


class TraditionalMLClassifier:
    """Wrapper for traditional ML classifiers with hyperparameter tuning."""
    
    def __init__(self, classifier_type: str = 'logistic_regression'):
        """
        Initialize the classifier.
        
        Args:
            classifier_type: Type of classifier ('logistic_regression', 'random_forest', 'svm')
        """
        self.classifier_type = classifier_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Define parameter grids for hyperparameter tuning
        self.param_grids = {
            'logistic_regression': {
                'C': [0.1, 1, 10, 100],
                'max_iter': [1000, 2000],
                'solver': ['liblinear', 'lbfgs']
            },
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'svm': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear']
            }
        }
    
    def _get_base_classifier(self):
        """Get the base classifier instance."""
        if self.classifier_type == 'logistic_regression':
            return LogisticRegression(random_state=42)
        elif self.classifier_type == 'random_forest':
            return RandomForestClassifier(random_state=42)
        elif self.classifier_type == 'svm':
            return SVC(random_state=42)
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              use_grid_search: bool = True, cv_folds: int = 5) -> Dict[str, Any]:
        """
        Train the classifier with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training labels
            use_grid_search: Whether to use grid search for hyperparameter tuning
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with training results and metrics
        """
        print(f"Training {self.classifier_type} classifier...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Get base classifier
        base_classifier = self._get_base_classifier()
        
        if use_grid_search:
            print("Performing hyperparameter tuning...")
            grid_search = GridSearchCV(
                base_classifier,
                self.param_grids[self.classifier_type],
                cv=cv_folds,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train_scaled, y_train)
            self.model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
        else:
            self.model = base_classifier
            self.model.fit(X_train_scaled, y_train)
            best_params = None
            best_score = None
        
        self.is_trained = True
        
        # Cross-validation score
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=cv_folds)
        
        results = {
            'best_params': best_params,
            'best_cv_score': best_score,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"Training completed!")
        print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        if best_params:
            print(f"Best parameters: {best_params}")
        
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'classifier_type': self.classifier_type
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.classifier_type = model_data['classifier_type']
        self.is_trained = True
        print(f"Model loaded from {filepath}")


class NeuralNetworkClassifier:
    """PyTorch-based neural network classifier."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [512, 256, 128], 
                 num_classes: int = 6, dropout_rate: float = 0.3):
        """
        Initialize the neural network.
        
        Args:
            input_dim: Input dimension (embedding size)
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of output classes
            dropout_rate: Dropout rate for regularization
        """
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def _build_model(self):
        """Build the neural network architecture."""
        layers = []
        prev_dim = self.input_dim
        
        # Hidden layers
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, self.num_classes))
        
        return nn.Sequential(*layers)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 100, batch_size: int = 32, learning_rate: float = 0.001,
              patience: int = 10) -> Dict[str, Any]:
        """
        Train the neural network.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            patience: Early stopping patience
            
        Returns:
            Dictionary with training results
        """
        print("Training neural network...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        else:
            X_val_scaled = None
            y_val = None
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        
        if X_val_scaled is not None:
            X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
            y_val_tensor = torch.LongTensor(y_val).to(self.device)
        else:
            X_val_tensor = None
            y_val_tensor = None
        
        # Create data loader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Build model
        self.model = self._build_model().to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        train_losses = []
        val_losses = []
        val_accuracies = []
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            epoch_train_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_train_loss += loss.item()
            
            avg_train_loss = epoch_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Validation
            if X_val_tensor is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor).item()
                    val_preds = torch.argmax(val_outputs, dim=1)
                    val_acc = (val_preds == y_val_tensor).float().mean().item()
                    
                    val_losses.append(val_loss)
                    val_accuracies.append(val_acc)
                    
                    # Early stopping
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
            
            if (epoch + 1) % 10 == 0:
                if X_val_tensor is not None:
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, "
                          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}")
        
        self.is_trained = True
        
        results = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'best_val_acc': best_val_acc,
            'epochs_trained': len(train_losses)
        }
        
        print(f"Training completed! Best validation accuracy: {best_val_acc:.4f}")
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1)
        
        return predictions.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
        
        return probabilities.cpu().numpy()
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler,
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'num_classes': self.num_classes,
            'dropout_rate': self.dropout_rate
        }
        
        torch.save(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        model_data = torch.load(filepath, map_location=self.device)
        
        self.input_dim = model_data['input_dim']
        self.hidden_dims = model_data['hidden_dims']
        self.num_classes = model_data['num_classes']
        self.dropout_rate = model_data['dropout_rate']
        self.scaler = model_data['scaler']
        
        self.model = self._build_model().to(self.device)
        self.model.load_state_dict(model_data['model_state_dict'])
        self.is_trained = True
        
        print(f"Model loaded from {filepath}")


def train_all_classifiers(X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray = None, y_val: np.ndarray = None,
                         models_dir: str = 'news_category_sorter/models') -> Dict[str, Any]:
    """
    Train all classifiers and return results.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        models_dir: Directory to save models
        
    Returns:
        Dictionary with all training results
    """
    os.makedirs(models_dir, exist_ok=True)
    
    results = {}
    classifiers = {}
    
    # Traditional ML classifiers
    traditional_models = ['logistic_regression', 'random_forest', 'svm']
    
    for model_type in traditional_models:
        print(f"\n{'='*50}")
        print(f"Training {model_type}")
        print(f"{'='*50}")
        
        start_time = time.time()
        
        classifier = TraditionalMLClassifier(model_type)
        train_results = classifier.train(X_train, y_train, use_grid_search=True)
        
        training_time = time.time() - start_time
        train_results['training_time'] = training_time
        
        # Save model
        model_path = os.path.join(models_dir, f"{model_type}.pkl")
        classifier.save_model(model_path)
        
        results[model_type] = train_results
        classifiers[model_type] = classifier
        
        print(f"Training time: {training_time:.2f} seconds")
    
    # Neural Network
    print(f"\n{'='*50}")
    print("Training Neural Network")
    print(f"{'='*50}")
    
    start_time = time.time()
    
    nn_classifier = NeuralNetworkClassifier(
        input_dim=X_train.shape[1],
        hidden_dims=[512, 256, 128],
        num_classes=len(np.unique(y_train)),
        dropout_rate=0.3
    )
    
    nn_results = nn_classifier.train(
        X_train, y_train, X_val, y_val,
        epochs=100, batch_size=32, learning_rate=0.001, patience=10
    )
    
    training_time = time.time() - start_time
    nn_results['training_time'] = training_time
    
    # Save model
    nn_model_path = os.path.join(models_dir, "neural_network.pth")
    nn_classifier.save_model(nn_model_path)
    
    results['neural_network'] = nn_results
    classifiers['neural_network'] = nn_classifier
    
    print(f"Training time: {training_time:.2f} seconds")
    
    return results, classifiers


def main():
    """Test the classifiers module."""
    # This would typically load embeddings and train models
    print("Classifiers module ready!")
    print("Use train_all_classifiers() to train all models")


if __name__ == "__main__":
    main()

