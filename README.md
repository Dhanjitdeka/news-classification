# News Category Sorter

A machine learning project that classifies news headlines into categories using sentence embeddings and various classifiers.

## Features

- **Embeddings**: Uses pre-trained sentence-transformers for high-quality text representations
- **Multiple Classifiers**: Compares traditional ML (Logistic Regression, Random Forest, SVM) and neural networks (MLP)
- **Synthetic Data**: Generates realistic news headlines for reproducible experiments
- **Comprehensive Evaluation**: Detailed metrics, confusion matrices, and performance comparisons

## Setup

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Pipeline

```bash
python main.py
```

## Project Structure

```
news_category_sorter/
├── data/
│   └── synthetic_news_data.csv    # Generated synthetic headlines
├── src/
│   ├── data_generator.py          # Generate synthetic news headlines
│   ├── embeddings.py              # Create embeddings using sentence-transformers
│   ├── classifiers.py             # Train traditional ML + neural classifiers
│   └── evaluate.py                # Compare models with metrics & visualizations
├── requirements.txt
├── README.md
└── main.py                        # Orchestrate the pipeline
```

## Usage

The main pipeline will:
1. Generate synthetic news headlines across 6 categories
2. Create embeddings using sentence-transformers
3. Train multiple classifiers
4. Evaluate and compare performance
5. Generate visualizations and save results

## Categories

- Politics
- Sports  
- Technology
- Entertainment
- Business
- Health

