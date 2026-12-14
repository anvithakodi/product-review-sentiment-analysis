# Product Review Sentiment Analysis

A Python machine-learning project that classifies product reviews as **positive** or
**negative**. It cleans review text, finds frequently used words in each sentiment
group, compares Naive Bayes with Logistic Regression, and saves evaluation reports.

## Features

- Text preprocessing: lowercase conversion, URL and punctuation removal, stop-word
  removal, and Porter stemming.
- Preserves negation words such as `not`, `no`, and `never`.
- TF-IDF feature extraction with unigrams and bigrams.
- Two classifiers: Multinomial Naive Bayes and Logistic Regression.
- Model comparison using held-out test accuracy.
- Confusion-matrix images and classification reports.
- Most frequent positive and negative words saved as CSV files.

## Project structure

```text
product-review-sentiment-analysis/
├── data/
│   └── sample_reviews.csv
├── outputs/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

- Python 3.9 or newer
- pip

## Run locally

1. Clone your repository or download this project.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

   On Windows use `venv\\Scripts\\activate`.

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the analysis:

   ```bash
   python main.py
   ```

The sample dataset is included, so the project can run immediately.

## Use a Kaggle dataset

Download a labelled Amazon or IMDb review CSV and make sure it has:
- one text column named `review`, `reviews`, `text`, or `content`
- one label column named `sentiment` or `label`
- labels represented as `positive` and `negative`

Then run:

```bash
python main.py --data path/to/your_reviews.csv
```

For a five-star dataset, convert ratings into labels first (for example, 4–5 stars
as positive and 1–2 stars as negative). Decide how to handle 3-star neutral reviews
before training.

## Output files

The program creates these files inside `outputs/`:

- `model_accuracy.csv` – accuracy comparison.
- `model_comparison.txt` – text summary of the models.
- `naive_bayes_confusion_matrix.png`
- `logistic_regression_confusion_matrix.png`
- `top_positive_words.csv`
- `top_negative_words.csv`

## How it works

1. **Cleaning:** text is lowercased, URLs and punctuation are removed, common
   stop words are filtered, and remaining words are stemmed.
2. **Vectorization:** TF-IDF converts the cleaned text into numeric features.
3. **Training:** both classifiers learn from the training portion of the dataset.
4. **Evaluation:** predictions are compared with test labels using accuracy,
   precision, recall, F1-score, and confusion matrices.
5. **Word analysis:** token counts are calculated separately for positive and
   negative training reviews.

## DSA connection

- **Strings:** text normalization, tokenization, and string processing.
- **Hashing:** Python's `Counter`/dictionary-based frequency counting uses
  hash-based lookup to count words efficiently.

## Important note

The included CSV is a small demonstration dataset created for this repository.
Its accuracy is only a demonstration of the pipeline and is not evidence of
real-world model performance. For meaningful evaluation, use a larger,
representative Kaggle dataset and keep a separate test set.
