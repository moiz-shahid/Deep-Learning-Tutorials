# Tutorial 15 — Long Short-Term Memory (LSTM) using PyTorch

## Objective

Implement and evaluate Long Short-Term Memory (LSTM) neural networks using PyTorch for **stock price prediction** and **sentiment analysis**.

The tutorial focuses on understanding LSTM architectures, processing sequential data, comparing LSTM with Simple RNN, and evaluating model performance.

## Introduction

Long Short-Term Memory (LSTM) is a type of Recurrent Neural Network (RNN) designed to capture long-term dependencies in sequential data.

Unlike Simple RNNs, LSTMs use three gates:

- **Forget Gate:** Determines which information should be removed from the cell state.
- **Input Gate:** Controls which new information is stored.
- **Output Gate:** Determines which information is passed to the next hidden state.

This tutorial demonstrates two major applications:

- **Stock Price Prediction:** Using historical Google stock prices to predict future closing prices.
- **Sentiment Analysis:** Classifying IMDb movie reviews as positive or negative.

## Experiments

### Part 1 — Google Stock Price Prediction using LSTM

A two-layer LSTM model was implemented using PyTorch to predict Google's historical stock closing prices.

Historical data was downloaded from Yahoo Finance for January 2010 to November 2024, containing **3,753 trading-day observations**.

The dataset was divided chronologically into:

- Training: 70%
- Validation: 10%
- Testing: 20%

A MinMaxScaler was fitted only on training data to prevent data leakage.

Sequences of 60 previous trading-day closing prices were used to predict the next closing price.

#### Model Architecture

- First LSTM layer: 50 hidden units
- Second LSTM layer: 50 hidden units
- Fully connected layer: 25 units
- Output layer: 1 unit
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Squared Error
- Training epochs: 10

**Training Results:**

| Metric | Result |
|---|---:|
| Total Observations | 3,753 |
| Sequence Length | 60 |
| Trainable Parameters | 32,301 |
| Initial Training MSE | 0.035245 |
| Final Training MSE | 0.000462 |
| Best Validation MSE | **0.091701** |
| Best Checkpoint Epoch | 9 |

#### Test Results

| Metric | LSTM | Persistence Baseline |
|---|---:|---:|
| MAE (USD) | 28.1504 | **1.8837** |
| RMSE (USD) | 32.9491 | **2.5529** |
| MAPE | 19.91% | 1.50% |

The persistence baseline predicted that the next closing price would equal the previous trading day's closing price.

Although the LSTM reduced its training loss, it performed substantially worse than the persistence baseline on unseen historical data.

This suggests difficulty generalizing to later stock-price levels, potentially due to distribution shift between training and testing periods.

#### Historical Next-Day Prediction

The final historical observation was dated November 29, 2024, with a closing price of approximately **$167.64**.

The LSTM predicted the next closing price as **$113.78**.

This was a historical one-step-ahead prediction, not a real-time stock forecast.

### Task 1 — Comparison of Simple RNN and LSTM

A Simple RNN model was implemented to compare its performance against the LSTM using the same Google stock-price dataset.

Both architectures used:

- Two recurrent layers
- 50 hidden units per layer
- Fully connected layer with 25 neurons
- Sequence length of 60 trading days
- Adam optimizer
- Learning rate of 0.001
- Training for 10 epochs
- MSE loss function

The models were evaluated using identical training, validation, and testing splits.

#### Architecture Comparison

| Configuration | Simple RNN | LSTM |
|---|---:|---:|
| Recurrent Layers | 2 | 2 |
| Hidden Units | 50 + 50 | 50 + 50 |
| Dense Units | 25 | 25 |
| Trainable Parameters | 9,051 | 32,301 |
| Epochs | 10 | 10 |
| Learning Rate | 0.001 | 0.001 |

#### Training Results

| Metric | Simple RNN | LSTM |
|---|---:|---:|
| Initial Training MSE | **0.013398** | 0.035245 |
| Final Training MSE | **0.000257** | 0.000462 |
| Best Validation MSE | **0.085044** | 0.091701 |
| Best Checkpoint Epoch | 9 | 9 |

#### Test Performance Comparison

| Metric | Simple RNN | LSTM | Persistence Baseline |
|---|---:|---:|---:|
| MAE (USD) | 27.3419 | 28.1504 | **1.8837** |
| RMSE (USD) | 31.6398 | 32.9491 | **2.5529** |
| MAPE | 19.44% | 19.91% | **1.50%** |

The Simple RNN achieved approximately **2.87% lower MAE** than the LSTM despite containing significantly fewer trainable parameters.

However, both neural networks performed substantially worse than the persistence baseline.

These findings demonstrate that greater architectural complexity does not always produce better predictions, particularly when model generalization is limited.

The experiment represents a single training comparison rather than a general conclusion that Simple RNNs outperform LSTMs.

### Task 2 — Sentiment Analysis using LSTM

An LSTM-based binary sentiment classifier was implemented using PyTorch and the IMDb movie review dataset.

The model classified reviews into:

- **Negative (0)**
- **Positive (1)**

The dataset was divided into:

- Training: 10,000 reviews
- Validation: 2,000 reviews
- Testing: 2,000 reviews

Reviews were tokenized, converted to integer sequences, and processed using word embeddings.

#### Model Architecture

- Vocabulary size: 15,000
- Maximum sequence length: 200 tokens
- Embedding layer: 128 dimensions
- LSTM: 128 hidden units
- Dropout: 0.3
- Fully connected output layer: 1 neuron
- Loss: Binary Cross-Entropy with Logits
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 5
- Trainable parameters: 2,052,225

Variable-length review sequences were handled using PyTorch's packed sequences.

#### Training Results

| Metric | Epoch 1 | Epoch 5 |
|---|---:|---:|
| Training Loss | 0.6827 | **0.3260** |
| Training Accuracy | 55.44% | **86.48%** |
| Validation Loss | 0.6611 | 0.5236 |
| Validation Accuracy | 61.15% | 78.25% |
| Validation F1 | 54.32% | 75.27% |

The best validation checkpoint occurred at **epoch 4**, achieving:

- Validation loss: **0.4821**
- Validation accuracy: **78.55%**
- Validation F1: **79.08%**

Validation loss increased during epoch 5 while training loss continued decreasing, indicating the beginning of overfitting.

#### Final Test Results

| Metric | Result |
|---|---:|
| Test Samples | 2,000 |
| Test Loss | 0.5371 |
| Accuracy | **76.50%** |
| Precision | 74.63% |
| Recall | 80.30% |
| F1 Score | **77.36%** |

The model correctly classified **1,530 out of 2,000 test reviews**.

#### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 727 | 273 |
| Positive | 197 | 803 |

The model correctly identified 727 negative reviews and 803 positive reviews.

It misclassified 273 negative reviews as positive and 197 positive reviews as negative.

The model achieved higher recall for positive reviews than negative reviews.

#### Predictions on New Sentences

| Review | Predicted Sentiment |
|---|---|
| The movie was amazing and the acting was excellent. | Positive |
| I absolutely loved this film and its beautiful story. | Positive |
| This was the worst movie I have ever watched. | Negative |
| The film was boring and the acting was terrible. | Negative |
| The story was interesting but the ending was disappointing. | Negative |
| The visuals were good although the plot was weak. | Negative |

The classifier successfully identified clearly positive and negative reviews while demonstrating the additional difficulty of handling mixed sentiment.

## Overall Analysis

The experiments demonstrated how recurrent neural networks can be applied to both numerical time-series prediction and natural language processing.

For stock-price prediction, the LSTM successfully learned training patterns but struggled to generalize to the later historical data. The Simple RNN slightly outperformed the LSTM, although neither model matched the persistence baseline.

The comparison demonstrated that additional LSTM gates and greater model complexity do not guarantee improved forecasting accuracy.

For sentiment analysis, the LSTM learned useful word-sequence representations and achieved **76.50% test accuracy** and **77.36% F1 score**.

The sentiment classifier showed stronger results on positive reviews, while some negative reviews were incorrectly classified as positive.

The experiments also highlighted the importance of preventing data leakage, selecting checkpoints using validation data, handling variable-length sequences, and evaluating performance on unseen data.

## Conclusion

Tutorial 15 was successfully completed using PyTorch, including the original tutorial and both instructor-assigned tasks:

1. **Google Stock Price Prediction using LSTM**
2. **Comparison of Simple RNN and LSTM**
3. **Sentiment Analysis using LSTM**

The Simple RNN achieved **$27.3419 test MAE**, slightly outperforming the LSTM's **$28.1504 test MAE**. However, the persistence baseline achieved the lowest forecasting error at **$1.8837 MAE**.

For IMDb sentiment classification, the LSTM achieved **76.50% test accuracy**, **74.63% precision**, **80.30% recall**, and **77.36% F1 score**.

Overall, the tutorial demonstrated both the capabilities and limitations of LSTM networks for sequence modeling, regression, and text classification.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Yahoo Finance (`yfinance`)
- Hugging Face Datasets
- Google Colab

**Moiz Shahid**

GitHub: [@moiz-shahid](https://github.com/moiz-shahid)
