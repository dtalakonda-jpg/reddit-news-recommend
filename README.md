# Reddit Recommendation System

This project is a **Reddit Recommendation System** that leverages Natural Language Processing (NLP) and Machine Learning techniques to suggest relevant Reddit posts to users based on content similarity.

## Overview

The system processes Reddit post titles, bodies, and tags to understand their content. It then uses **Content-Based Filtering** (TF-IDF Vectorization and Cosine Similarity) to calculate how similar posts are to each other, allowing for intelligent recommendations.

## Features

- **Synthetic Data Generation**: Generates a rich dataset of Reddit posts, subreddits, and user interactions for demonstration.
- **Text Preprocessing**: Includes robust text cleaning, tokenization, and stemming using `nltk`.
- **Recommendation Engine**: Implements a content-based recommendation model using `scikit-learn`.
- **Data Visualization**: Features visual analytics such as:
    - WordClouds for subreddit tags.
    - Distribution plots for upvotes and comments.
    - Correlation heatmaps.
- **Styled Plots**: Uses a "Reddit-inspired" dark theme for all Matplotlib and Seaborn visualizations.

## Requirements

Ensure you have Python installed, then install the required dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `wordcloud`
- `nltk`
- `scipy`

## Usage

1. Open the Jupyter Notebook: `redit new recommdation.ipynb`.
2. Run the cells to:
    - Install and import libraries.
    - Generate the synthetic dataset.
    - Visualize the dataset.
    - Preprocess the text data.
    - Build the TF-IDF matrix and calculate cosine similarity.
    - Get post recommendations.

## How it Works

1. **TF-IDF Vectorization**: Conversts text (tags, titles, and bodies) into numerical vectors, highlighting unique and descriptive words.
2. **Cosine Similarity**: Measures the angle between post vectors; smaller angles indicate higher similarity.
3. **Recommendation**: For a given post ID, the system finds the top-$N$ posts with the highest similarity scores.

---
*Developed for intelligent content discovery on social media platforms.*
