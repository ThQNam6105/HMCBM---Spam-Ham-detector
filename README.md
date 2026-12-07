# Spam Email Classification Using Machine Learning - University Thesis Demonstration

A full-stack, localhost demonstration web application for classifying email messages (`.eml`) as **SPAM** or **HAM** using machine learning models trained on the **SpamAssassin Public Corpus**.

The application loads four pre-trained model artifacts directly from the `models/` directory, executes the pre-processing pipeline, extracts TF-IDF sparse features, and computes real-time predictions with probability scores.

> **Important Note:** This application is designed exclusively for **inference and demonstration**. It does **NOT** retrain models, fit new TF-IDF vectorizers, or alter any weights.

---

## 1. System Architecture

```
                                  [ Uploaded .eml Files ]
                                             │
                                             ▼
                             [ MIME Email Parser (email.parser) ]
                                 Extract Subject & Body Text
                                             │
                                             ▼
                          [ Preprocessing Pipeline (TextPreprocessor) ]
                      • Lowercase
                      • HTML Tag Removal
                      • URL & Email Address Removal
                      • Special Character Cleaning
                      • Whitespace Normalization
                      • NLTK English Stopwords Removal
                      • Word Tokenization
                                             │
                                             ▼
                        [ Sparse TF-IDF Vectorizer Transform ]
                         tfidf_vectorizer.transform([processed_text])
                        (~168,495 vocabulary features - Sparse Matrix)
                                             │
                                             ▼
                            [ Machine Learning Classifiers ]
                  ┌──────────────────────────┼──────────────────────────┐
                  ▼                          ▼                          ▼
          [ Naive Bayes ]                 [ KNN ]                [ Decision Tree ]
         MultinomialNB              KNeighborsClassifier       EvidenceFeatures +
                                                             DecisionTreeClassifier
                  │                          │                          │
                  └──────────────────────────┼──────────────────────────┘
                                             ▼
                                  [ Results Dashboard UI ]
```

---

## 2. Project Folder Structure

```
demo/
│
├── models/
│   ├── naive_bayes_model.pkl    # Multinomial Naive Bayes trained model
│   ├── knn_model.pkl            # K-Nearest Neighbors trained model
│   ├── decision_tree_improved.pkl # Improved Decision Tree (EvidenceFeatures -> DecisionTree), used by the app
│   ├── decision_tree_model.pkl  # Original Decision Tree (kept for reference, not loaded)
│   ├── tfidf_vectorizer.pkl     # TF-IDF vectorizer (vocabulary: ~168,495)
│   └── model_report.json        # Test-set evaluation for "Phân tích nâng cao" (tools/build_model_report.py)
│
├── preprocessing/
│   ├── __init__.py
│   └── text_preprocessor.py     # Preprocessing pipeline matching training
│
├── email_parser/
│   ├── __init__.py
│   └── parser.py                # EML parser (Subject, Body, Plain/HTML)
│
├── classifier/
│   ├── __init__.py
│   ├── evidence_features.py     # EvidenceFeatures transformer for the improved Decision Tree
│   ├── explain.py               # Per-email explanations (NB word log-odds, KNN neighbours, DT path)
│   └── predictor.py             # Model loader & inference predictor
│
├── templates/
│   └── index.html               # Thesis Demonstration UI
│
├── static/
│   ├── css/
│   │   └── style.css            # Responsive dashboard styling & theme
│   └── js/
│       ├── app.js               # Interactive frontend JS logic
│       └── advanced.js          # "Phân tích nâng cao" section (Chart.js charts)
│
├── sample_emails/               # Sample .eml files for quick demo
│   ├── spam_offer.eml
│   ├── ham_meeting.eml
│   └── spam_lottery.eml
│
├── tools/
│   └── build_model_report.py    # Rebuilds models/model_report.json from the dataset
│
├── uploads/
│   └── .gitkeep                 # Upload directory placeholder
│
├── app.py                       # Main Flask web application backend
├── run.py                       # Alternative entrypoint script
├── test_app.py                  # Integration verification script
├── requirements.txt             # Python dependencies
├── README.md                    # Documentation
└── .gitignore                   # Git ignore settings
```

---

## 3. Environment & Prerequisites

- **Python Version:** `Python 3.10+` (Tested on Python 3.14)
- **OS:** Windows / macOS / Linux

---

## 4. Installation & Setup

### Step 1: Clone or navigate to project directory
```bash
cd demo
```

### Step 2: Create a Virtual Environment (Recommended)
**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 5. NLTK Setup

The preprocessing module automatically downloads required NLTK resources (`stopwords`, `punkt`, `punkt_tab`) on startup. If you are operating in an offline environment, you can pre-download them via Python:

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')
```

---

## 6. Model File Placement

Ensure the following 4 `.pkl` files exist in the `models/` folder:
- `models/naive_bayes_model.pkl`
- `models/knn_model.pkl`
- `models/decision_tree_improved.pkl`
- `models/tfidf_vectorizer.pkl`

Do **NOT** rename or overwrite these files.

### About the improved Decision Tree

The original Decision Tree (`decision_tree_model.pkl`) split directly on the ~168k sparse TF-IDF columns. It recognised ham only through mailing-list traces of the 2002 SpamAssassin corpus (`2002`, `wrote`, `list`, ...), so short modern emails without those traces fell into a 100% spam leaf (even an empty email was predicted as spam).

`decision_tree_improved.pkl` is a scikit-learn `Pipeline`: the TF-IDF vector is first summarised into 4 length-invariant evidence features (`spam_evidence`, `ham_evidence`, `net_evidence`, `spam_word_share`, see `classifier/evidence_features.py`), then a small Decision Tree (depth 3, 6 leaves) classifies them. Cross-validated macro-F1 on the training set: 0.926 -> 0.980.

The pickle was saved from a notebook and refers to `__main__.EvidenceFeatures`; `ModelPredictor` calls `register_for_unpickling()` before loading so it works with any entry point.

---

## 7. How to Run the Application

Start the Flask development server:

```bash
python app.py
```
*or:*
```bash
python run.py
```

The application will start on:
```
http://127.0.0.1:5000
```

Open your web browser and navigate to `http://127.0.0.1:5000`.

---

## 8. Classification Workflow & Demonstration Flow

1. **Open Application:** Navigate to `http://127.0.0.1:5000`.
2. **Select Email Files:**
   - Drag & drop `.eml` files into the drop zone, or click **Browse Files**.
   - You can also use the sample emails in `sample_emails/`.
3. **Choose Classification Model(s):**
   - Select individual models (`Naive Bayes`, `KNN`, `Decision Tree`) or choose `All Models` to run an ensemble comparison.
4. **Click "Analyze Emails":**
   - View batch statistics (Total Emails, Total Spam, Total Ham, Model Agreement).
   - Inspect individual predictions and confidence percentages.
5. **Inspect Detailed Pipeline:**
   - Click any email row to open the **Email Detail View**.
   - Expand **View Processed Text** to demonstrate the preprocessed output string before vectorization.
6. **Phân tích nâng cao (advanced analysis):** one tab per model plus a comparison tab.
   - **A. Emails just analysed:** P(spam) and confidence per email, timing (preprocessing, TF-IDF, prediction), text statistics, Accuracy / Precision / Recall / F1 / Specificity and a confusion matrix against the actual labels (auto-detected from file names starting with `ham`/`spam`, editable), and a per-email explanation: Naive Bayes word log-odds, the 5 nearest KNN neighbours, the Decision Tree evidence features and path.
   - **B. Test set (1,235 emails):** Accuracy, Precision, Recall, F1, Specificity, Balanced accuracy, MCC, ROC-AUC, PR-AUC, FPR/FNR, confusion matrix, per-class report, ROC and Precision-Recall curves, probability distribution by class, threshold trade-off, model parameters and model-specific charts.
   - Every chart can be downloaded as PNG; the whole analysis can be exported as CSV or JSON.
   - Charts use Chart.js from a CDN (internet connection required, like the fonts and icons).

---

## 9. Running Tests

`models/model_report.json` (test-set metrics for the advanced analysis) is generated from the preprocessed dataset; rebuild it after replacing a model:

```bash
python tools/build_model_report.py ../dataset/spamassassin_preprocessed.csv
```

The script reproduces the original 80/20 split and checks it against the training matrix stored in `knn_model.pkl` before computing any metric.

To run the automated integration test suite:

```bash
python test_app.py
```

---

## 10. Troubleshooting

- **ModuleNotFoundError:** Ensure your virtual environment is active and run `pip install -r requirements.txt`.
- **Model Load Errors:** Verify all 4 `.pkl` files listed in Section 6 exist in `demo/models/`.
- **NLTK Download Warning:** If NLTK fail to download automatically due to proxy settings, run the explicit Python download commands in Section 5.
