# 🎬 IMDB Sentiment Analysis: SimpleRNN vs LSTM vs GRU

A Deep Learning practical (PR 5) that classifies IMDB movie reviews as positive or negative using recurrent neural networks built in TensorFlow/Keras. It compares **SimpleRNN, LSTM, Stacked LSTM and GRU** against an order-blind ANN baseline, and examines *why* gated cells perform better through gradient-flow experiments.

## 📌 Highlights

- End-to-end NLP pipeline: deduplication, HTML/punctuation cleaning, tokenisation and pre-padding, with no train/test leakage
- Manual **NumPy implementations** of RNN and LSTM forward passes, checked against Keras layers
- **Parameter-count derivations** by formula for SimpleRNN, LSTM and GRU
- **Vanishing/exploding gradient analysis** using `tf.GradientTape`, plus gradient clipping (`clipnorm=1.0`)
- Accuracy vs review-length analysis (short, medium, long reviews)
- Full model comparison: metrics table, combined ROC curves, error analysis
- Reusable `predict_sentiment()` inference function tested on edge cases (negation, sarcasm, double negation)

## 📊 Dataset

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Maas et al., 2011, Stanford AI Lab): 50,000 labelled reviews, positive/negative.

Download `IMDB Dataset.csv` from Kaggle and place it in the project root (or update the path in the notebook).

## 🧠 Models & Results

| Rank | Model | Accuracy | F1 | ROC-AUC |
|------|-------|----------|----|---------|
| 1 | **GRU (64 units)** | **0.8970** | **0.8946** | **0.9603** |
| 2 | LSTM (64 units) | 0.8861 | 0.8844 | 0.9504 |
| 3 | Stacked LSTM (64 → 32) | 0.8818 | 0.8818 | 0.9503 |
| 4 | ANN baseline | 0.8579 | 0.8585 | 0.9323 |
| 5 | SimpleRNN (64 units) | 0.8459 | 0.8453 | 0.9135 |

**Architecture:** `Embedding(10000, 32)` trained from scratch → recurrent layer → `Dense(sigmoid)`, with `EarlyStopping`, a fixed seed (42), and a sequence length of 450.

### Key Findings

- **GRU is the recommended model**: best accuracy, F1 and ROC-AUC, with about 24% fewer recurrent parameters than LSTM.
- **SimpleRNN suffers from vanishing gradients**: its gradient norm collapses by over 10 orders of magnitude, and accuracy drops from 0.871 on short reviews to 0.816 on long ones.
- **GRU keeps accuracy at 0.887 on long reviews** (>250 words), and LSTM and GRU both preserve gradient flow.
- **Stacked LSTM** adds cost (about 189s/epoch) with no accuracy gain.
- **Order-blind ANN** needs about 1.24M parameters, roughly 3.6× more than LSTM/GRU.

## 🗂️ Notebook Structure

| Task | Topic |
|------|-------|
| 1 | Loading, cleaning, tokenisation, padding, length analysis |
| 2 | RNN intuition, ANN baseline, manual forward propagation in NumPy |
| 3 | RNN types and SimpleRNN sentiment model, embedding inspection |
| 4 | BPTT, vanishing/exploding gradients, gradient clipping |
| 5 | LSTM theory, gate equations, manual step, stacked LSTM |
| 6 | GRU theory, GRU vs LSTM, hidden-unit sensitivity (32/64/128) |
| 7 | Final comparison, ROC curves, error analysis, inference, recommendation |

## 🔍 Custom Inference Examples

| Category | Result |
|----------|--------|
| Clearly positive / negative | ✅ Correct, high confidence |
| Very short ("Masterpiece.") | ✅ Positive (0.9989) |
| Simple negation | ✅ Negative (0.4651, near boundary) |
| Sarcasm | ✅ Negative (explicit negative keywords) |
| Double negation | ❌ Misclassified (0.2483) |

## ⚠️ Limitations

1. **No pretrained embeddings:** embeddings are learned from scratch on about 40K reviews, so rare words and irony lack semantic priors.
2. **Unidirectional reading:** the models read left to right only, so compositional syntax such as double negation is hard to handle.

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-username>/imdb-sentiment-rnn-lstm-gru.git
cd imdb-sentiment-rnn-lstm-gru

# Install dependencies
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn jupyter

# Add IMDB Dataset.csv to the project root, then run
jupyter notebook DL_pr5.ipynb
```

Generated plots are saved to the `plots/` folder.

## 🛠️ Tech Stack

Python 3.13 · TensorFlow 2.20 / Keras · NumPy · Pandas · scikit-learn · Matplotlib · Seaborn

## 📚 Reference

Maas, A. L., et al. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL.

## 📄 License

MIT License. Feel free to use and adapt this project.
