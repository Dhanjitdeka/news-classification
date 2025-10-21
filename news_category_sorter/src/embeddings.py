"""
Text Embeddings Module

Creates embeddings for news headlines using pre-trained sentence-transformers models.
"""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from typing import List, Tuple, Optional
import pickle
import os
from tqdm import tqdm


class NewsEmbeddings:
    """Handles creation and caching of text embeddings for news headlines."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', cache_dir: str = 'news_category_sorter/data'):
        """
        Initialize the embeddings model.
        
        Args:
            model_name: Name of the sentence-transformers model to use
            cache_dir: Directory to cache embeddings
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.model = None
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2
        
        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
    
    def load_model(self):
        """Load the sentence transformer model."""
        if self.model is None:
            print(f"Loading sentence transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully!")
    
    def get_embeddings(self, texts: List[str], batch_size: int = 32, 
                      use_cache: bool = True) -> np.ndarray:
        """
        Get embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for processing
            use_cache: Whether to use cached embeddings if available
            
        Returns:
            numpy array of embeddings with shape (n_texts, embedding_dim)
        """
        if use_cache:
            cached_embeddings = self._load_cached_embeddings(texts)
            if cached_embeddings is not None:
                print("Using cached embeddings...")
                return cached_embeddings
        
        # Load model if not already loaded
        self.load_model()
        
        print(f"Creating embeddings for {len(texts)} texts...")
        
        # Create embeddings
        embeddings = self.model.encode(
            texts, 
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Cache embeddings if requested
        if use_cache:
            self._cache_embeddings(texts, embeddings)
        
        return embeddings
    
    def _get_cache_path(self, texts_hash: str) -> str:
        """Get the cache file path for a given texts hash."""
        return os.path.join(self.cache_dir, f"embeddings_{texts_hash}.pkl")
    
    def _get_texts_hash(self, texts: List[str]) -> str:
        """Generate a hash for the texts to use as cache key."""
        import hashlib
        texts_str = "|".join(texts)
        return hashlib.md5(texts_str.encode()).hexdigest()[:16]
    
    def _cache_embeddings(self, texts: List[str], embeddings: np.ndarray):
        """Cache embeddings to disk."""
        texts_hash = self._get_texts_hash(texts)
        cache_path = self._get_cache_path(texts_hash)
        
        cache_data = {
            'texts': texts,
            'embeddings': embeddings,
            'model_name': self.model_name
        }
        
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        
        print(f"Embeddings cached to {cache_path}")
    
    def _load_cached_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        """Load cached embeddings if they exist and match the texts."""
        texts_hash = self._get_texts_hash(texts)
        cache_path = self._get_cache_path(texts_hash)
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Check if cached data matches current request
            if (cache_data['texts'] == texts and 
                cache_data['model_name'] == self.model_name):
                return cache_data['embeddings']
            else:
                print("Cached embeddings don't match current request, regenerating...")
                return None
                
        except Exception as e:
            print(f"Error loading cached embeddings: {e}")
            return None
    
    def create_embeddings_for_dataset(self, df: pd.DataFrame, 
                                    text_column: str = 'headline',
                                    use_cache: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create embeddings for a dataset.
        
        Args:
            df: DataFrame containing the text data
            text_column: Name of the column containing text
            use_cache: Whether to use cached embeddings
            
        Returns:
            Tuple of (embeddings, labels) where labels are encoded as integers
        """
        texts = df[text_column].tolist()
        labels = df['category'].tolist()
        
        # Get embeddings
        embeddings = self.get_embeddings(texts, use_cache=use_cache)
        
        # Encode labels as integers
        unique_labels = sorted(list(set(labels)))
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        encoded_labels = np.array([label_to_idx[label] for label in labels])
        
        print(f"Created embeddings with shape: {embeddings.shape}")
        print(f"Number of unique categories: {len(unique_labels)}")
        print(f"Categories: {unique_labels}")
        
        return embeddings, encoded_labels, unique_labels
    
    def save_embeddings(self, embeddings: np.ndarray, labels: np.ndarray, 
                        unique_labels: List[str], filepath: str):
        """Save embeddings and labels to disk."""
        data = {
            'embeddings': embeddings,
            'labels': labels,
            'unique_labels': unique_labels,
            'model_name': self.model_name
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Embeddings saved to {filepath}")
    
    def load_embeddings(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load embeddings and labels from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        print(f"Embeddings loaded from {filepath}")
        print(f"Embeddings shape: {data['embeddings'].shape}")
        print(f"Categories: {data['unique_labels']}")
        
        return data['embeddings'], data['labels'], data['unique_labels']


def main():
    """Test the embeddings module."""
    # Load sample data
    data_path = "news_category_sorter/data/synthetic_news_data.csv"
    if not os.path.exists(data_path):
        print(f"Data file not found: {data_path}")
        print("Please run data_generator.py first")
        return
    
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with {len(df)} samples")
    
    # Create embeddings
    embedder = NewsEmbeddings()
    embeddings, labels, unique_labels = embedder.create_embeddings_for_dataset(df)
    
    # Save embeddings
    output_path = "news_category_sorter/data/embeddings.pkl"
    embedder.save_embeddings(embeddings, labels, unique_labels, output_path)
    
    print(f"\nEmbeddings created successfully!")
    print(f"Shape: {embeddings.shape}")
    print(f"Categories: {unique_labels}")


if __name__ == "__main__":
    main()

