# Yelp Review Rating Prediction Using Transformer-Based Language Models

## Overview

This research investigates the effectiveness of pretrained transformer-based language models, **DistilBERT and XLNet**, in predicting categorical Yelp review ratings directly from customer review text.

The study explores the impact of class imbalance, dataset size, class weighting, and geographic variation on model performance, while comparing transformer-based architectures against a traditional Random Forest baseline.

### Research Information

- **Author:** Ayah Halabi
- **Degree:** Master of Science in Applied Statistics and Data Science
- **Institution:** University of California, Los Angeles (UCLA)
- **Thesis Chair:** Professor Mark S. Handcock
- **Year:** 2026

## Research Objectives

- Evaluate pretrained transformer models for text classification.
- Compare transformer-based models against traditional machine learning approaches.
- Investigate the impact of class imbalance on classification performance.
- Evaluate class weighting as an imbalance mitigation technique.
- Compare binary and multi-class classification performance.
- Assess model performance across geographically distinct datasets.

## Dataset

The data was derived from the [Yelp Open Dataset](https://www.yelp.com/dataset), which contains customer reviews, star ratings, and business information.

Two classification configurations were investigated:

**Multi-Class Classification**

| Category | Rating |
|---|---|
| Low | 1–2 stars |
| Medium | 3 stars |
| High | 4–5 stars |

**Binary Classification**

| Category | Rating |
|---|---|
| Low | 1–3 stars |
| High | 4–5 stars |

Experiments were conducted using individual restaurant reviews, larger imbalanced datasets, and state-level datasets from Pennsylvania and Louisiana.

## Methodology

### 1. Exploratory Data Analysis and Preprocessing

- Text cleaning and missing value handling
- Review length and outlier analysis
- Language detection
- Lexical similarity and adjective analysis
- Class distribution analysis
- Rating label transformation
- Stratified training, validation, and testing splits

### 2. Model Development

Three machine learning architectures were investigated:

| Model | Description |
|---|---|
| Random Forest | Traditional machine learning baseline |
| DistilBERT | Lightweight pretrained bidirectional transformer |
| XLNet | Pretrained transformer utilizing permutation-based language modeling |

The transformer models were fine-tuned using PyTorch and the Hugging Face Transformers library.

### 3. Experimental Design

Multiple experimental configurations were evaluated:

- Unweighted multi-class classification
- Class-weighted multi-class classification
- Binary classification
- Different maximum token lengths
- Larger imbalanced datasets
- Geographically distinct datasets

### 4. Evaluation Metrics

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- Weighted F1-score
- Macro F1-score
- Confusion matrices

## Model Performance

### Selected Restaurant-Level Results

| Model | Configuration | Accuracy | Weighted F1 |
|---|---|---:|---:|
| DistilBERT | Multi-class baseline | 85.77% | 85.75% |
| DistilBERT | Class weighting | 84.33% | 84.66% |
| DistilBERT | Binary | 93.99% | 94.01% |
| XLNet | Multi-class baseline | 88.77% | 88.73% |
| XLNet | Class weighting | 88.25% | 88.60% |
| XLNet | Binary | 93.99% | 93.91% |

### State-Level Binary Classification

| Model | State | Accuracy | Weighted F1 |
|---|---|---:|---:|
| DistilBERT | Pennsylvania | 92.63% | 92.62% |
| DistilBERT | Louisiana | 92.16% | 92.09% |
| XLNet | Pennsylvania | 93.40% | 93.36% |
| XLNet | Louisiana | 93.43% | 93.37% |

## Key Findings

- Transformer-based language models substantially outperformed the traditional Random Forest baseline.
- XLNet demonstrated stronger performance in multi-class classification.
- Binary classification improved predictive performance, with both transformer models achieving approximately 94% accuracy in the restaurant-level experiment.
- Intermediate ratings remained the most difficult to classify due to class imbalance and overlapping linguistic patterns.
- Class weighting provided limited overall performance improvements, although it improved minority-class performance in some experiments.
- Both transformer models demonstrated consistent performance across Pennsylvania and Louisiana datasets.
- Increasing the training dataset size improved DistilBERT's predictive performance.

## Technologies Used

- **Programming:** Python
- **Deep Learning:** PyTorch
- **NLP:** Hugging Face Transformers, DistilBERT, XLNet
- **Machine Learning:** Scikit-learn
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook, Google Colab

## Repository Structure

| File | Description |
|---|---|
| `DistillBert.ipynb` | Exploratory data analysis, Random Forest baseline, DistilBERT fine-tuning, and experimental evaluation |
| `xlnet.ipynb` | XLNet fine-tuning, class weighting, binary classification, and geographic performance analysis |
| Thesis PDF | Complete research methodology, experimental results, discussion, and conclusions |

## Getting Started

Install the primary dependencies:

```bash
pip install pandas numpy torch transformers datasets scikit-learn matplotlib seaborn sentencepiece accelerate
```

Download the Yelp Open Dataset and prepare the required review subsets.

Update the dataset paths within the notebooks before executing them. The original experiments were conducted using Google Colab, and GPU acceleration is recommended for transformer fine-tuning.

## Future Work

- Investigate alternative loss functions for imbalanced classification.
- Explore ordinal classification to account for the inherent ordering of star ratings.
- Evaluate cross-domain and cross-geographic transfer learning.
- Investigate larger pretrained language models.
- Explore additional data augmentation and resampling techniques.

## Author

**Ayah Halabi**

M.S. in Applied Statistics and Data Science  
University of California, Los Angeles

[Portfolio](https://ayahrhalabi.github.io/)
