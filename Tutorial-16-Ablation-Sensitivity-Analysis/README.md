# Tutorial 16 — Ablation and Sensitivity Analysis (Neural Network Classifier)

## Objective

Implement and evaluate **Ablation Studies** and **Sensitivity Analysis** techniques to understand the importance of neural network components, hyperparameters, and input features.

The tutorial focuses on investigating model performance, identifying important components, analyzing hyperparameter sensitivity, and evaluating robustness.

The experiments are performed using:

- **Multi-Layer Perceptron (MLP):** Breast Cancer classification using scikit-learn.
- **Long Short-Term Memory (LSTM):** IMDb sentiment classification using PyTorch.

## Introduction

### Ablation Study

An ablation study evaluates the contribution of individual model components by removing or modifying one component at a time while keeping the remaining configuration unchanged.

The difference in performance is calculated as:

\[
\Delta A = A_{\text{modified}} - A_{\text{baseline}}
\]

A negative difference indicates that the modification decreased accuracy, while a positive difference indicates improved performance.

### Sensitivity Analysis

Sensitivity analysis evaluates how model performance changes when hyperparameters or input conditions are modified.

In this tutorial, sensitivity analysis is performed on:

- Learning rate
- L2 regularization
- Number of neurons
- Random initialization
- Input noise
- LSTM hidden units
- Word embedding dimensions

## Experiments

### Part 1 — Ablation and Sensitivity Analysis using MLP

The Wisconsin Breast Cancer dataset from scikit-learn was used to train and evaluate a Multi-Layer Perceptron classifier.

The dataset contained:

- **569 samples**
- **30 numerical features**
- **2 classification classes**

The MLP architecture contained two hidden layers with 32 and 16 neurons.

The model was evaluated using stratified 5-fold cross-validation.

#### Baseline Configuration

| Parameter | Value |
|---|---|
| Dataset | Wisconsin Breast Cancer |
| Hidden Layers | (32, 16) |
| Feature Scaling | StandardScaler |
| Learning Rate | 0.001 |
| L2 Regularization | 0.001 |
| Maximum Iterations | 1000 |
| Cross-Validation | Stratified 5-Fold |
| Baseline Accuracy | **97.54%** |
| Cross-Validation Std | **1.02 pp** |

### Part 2 — Original Ablation Study

Different components were removed individually to evaluate their contribution to classification accuracy.

#### Ablation Results

| Removed Component | Accuracy | Change vs. Baseline |
|---|---:|---:|
| None (Full Model) | **97.54%** | 0.00 pp |
| Feature Scaling | 92.80% | −4.74 pp |
| Second Hidden Layer | 97.54% | 0.00 pp |
| L2 Regularization | 97.54% | 0.00 pp |
| Mean Features | 97.36% | −0.18 pp |
| Error Features | 97.54% | 0.00 pp |
| Worst Features | 96.31% | −1.23 pp |

#### Analysis

Removing feature scaling caused the largest performance reduction of **4.74 percentage points**, demonstrating the importance of normalizing numerical features before training an MLP.

Removing the worst-feature group reduced accuracy by 1.23 percentage points.

However, removing the second hidden layer or L2 regularization did not change the mean cross-validation accuracy.

These results indicate that feature preprocessing had a stronger observed effect on model performance than some of the tested architectural components.

### Part 3 — Hyperparameter Sensitivity Analysis

The effects of learning rate and L2 regularization were investigated using a one-at-a-time approach.

#### Learning Rate Sensitivity

| Learning Rate | Accuracy |
|---|---:|
| 0.0001 | **97.89%** |
| 0.0003 | 97.54% |
| 0.001 | 97.54% |
| 0.003 | 97.19% |
| 0.01 | 97.19% |
| 0.03 | 97.01% |

The highest accuracy of **97.89%** was obtained using a learning rate of 0.0001.

However, accuracy varied by only 0.88 percentage points across all tested learning rates.

For L2 regularization, accuracy remained between **97.36% and 97.71%**, indicating relatively low sensitivity to the tested regularization values.

### Part 4 — Robustness to Random Seeds and Input Noise

The model was evaluated under different random initializations and Gaussian noise levels.

#### Random Seed Robustness

| Metric | Result |
|---|---:|
| Random Seeds Tested | 5 |
| Mean Accuracy | **97.50%** |
| Standard Deviation Across Seeds | **0.13 pp** |

The model demonstrated stable classification performance across different random initializations.

#### Input Noise Sensitivity

| Input Noise Level | Accuracy |
|---|---:|
| 0% | **97.54%** |
| 5% | 97.54% |
| 10% | 97.01% |
| 20% | 96.49% |

Increasing input noise gradually reduced classification accuracy.

At 20% noise, accuracy decreased by **1.05 percentage points** compared with the original dataset.

In this experiment, noise was applied before cross-validation, so both training and validation observations contained the specified perturbations.

### Part 5 — Input Sensitivity using Permutation Importance

Permutation importance was used to determine the contribution of individual input features.

Each feature was randomly shuffled, and the resulting decrease in accuracy was measured.

The fitted classifier achieved **95.80% held-out accuracy**.

#### Most Important Features

| Feature | Mean Accuracy Drop |
|---|---:|
| Radius Error | **1.503 pp** |
| Worst Texture | 0.909 pp |
| Perimeter Error | 0.874 pp |
| Mean Concave Points | 0.524 pp |
| Worst Smoothness | 0.455 pp |

Radius error had the highest observed permutation importance.

The results indicate that the classifier was particularly sensitive to information provided by this feature.

However, correlated features can share information, so low individual permutation importance does not necessarily mean a feature is irrelevant.

---

## Task 1 — Remove the First Hidden Layer

### Objective

Investigate the effect of removing the first hidden layer instead of the second and compare the resulting classification performance.

### Experimental Setup

Three architectures were evaluated:

- Full MLP: `(32, 16)`
- Remove first hidden layer: `(16,)`
- Remove second hidden layer: `(32,)`

The dataset, preprocessing, regularization, learning rate, and stratified 5-fold cross-validation settings remained unchanged.

### Results

| Architecture | Accuracy | Std | Change vs. Baseline |
|---|---:|---:|---:|
| Full MLP (32, 16) | 97.539% | 1.024 pp | 0.000 pp |
| Remove First Layer (16) | **98.418%** | 1.608 pp | **+0.879 pp** |
| Remove Second Layer (32) | 97.539% | 1.164 pp | 0.000 pp |

### Analysis

Removing the first hidden layer improved mean cross-validation accuracy from 97.539% to 98.418%.

Removing the second hidden layer produced no change in mean accuracy.

The highest observed accuracy was achieved using a simpler network containing only 16 hidden neurons.

However, the improvement was relatively small compared with the cross-validation variability.

### Conclusion

Removing the first hidden layer produced the highest accuracy of **98.418%**.

The results demonstrate that reducing model complexity can sometimes maintain or improve predictive performance.

---

## Task 2 — Sensitivity Analysis on the Number of Neurons

### Objective

Evaluate the sensitivity of MLP classification performance to different numbers of neurons.

### Experimental Setup

The first hidden layer was varied across:

**8, 16, 32, 64, and 128 neurons.**

The second hidden layer remained fixed at 16 neurons.

All other model settings remained unchanged.

### Results

| First-Layer Neurons | Architecture | Accuracy | Change vs. Baseline |
|---|---|---:|---:|
| 8 | (8, 16) | 97.538% | −0.002 pp |
| 16 | (16, 16) | 97.187% | −0.352 pp |
| 32 | (32, 16) | 97.539% | 0.000 pp |
| 64 | (64, 16) | 97.364% | −0.175 pp |
| 128 | (128, 16) | **97.715%** | **+0.175 pp** |

### Analysis

The highest accuracy of 97.715% was achieved with 128 neurons in the first hidden layer.

However, the difference between the highest and lowest accuracies was only approximately **0.528 percentage points**.

Increasing the number of neurons did not consistently improve accuracy.

For example, the model with 64 neurons achieved lower accuracy than the 32-neuron baseline.

### Conclusion

The MLP demonstrated relatively low sensitivity to the tested neuron counts.

The `(128, 16)` architecture achieved the highest observed mean accuracy, but the smaller models also produced comparable results.

---

## Task 3 — Ablation and Sensitivity Analysis on LSTM Sentiment Classification

### Objective

Apply ablation and sensitivity analysis to an existing Deep Learning course case study: **IMDb movie-review sentiment classification using LSTM**.

The objective was to determine the importance of Dropout and trainable embeddings and investigate the effects of changing hidden units and embedding dimensions.

### Experimental Setup

The IMDb movie review dataset was divided into:

- Training: 5,000 reviews
- Validation: 1,000 reviews
- Testing: 1,000 reviews

The baseline model consisted of:

- Vocabulary size: 12,000
- Maximum sequence length: 200 tokens
- Embedding dimensions: 128
- LSTM hidden units: 128
- Dropout: 0.3
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 4
- Trainable parameters: 1,668,225

Seven unique model configurations were evaluated.

### Complete Experimental Results

| Configuration | Trainable Parameters | Validation Accuracy | Validation F1 |
|---|---:|---:|---:|
| **Full LSTM** | 1,668,225 | **76.30%** | 76.13% |
| No Dropout | 1,668,225 | 70.50% | 67.19% |
| Frozen Embeddings | 132,225 | 74.60% | 73.21% |
| Hidden Units: 64 | 1,585,729 | 73.80% | **76.81%** |
| Hidden Units: 256 | 1,931,521 | 74.50% | 74.58% |
| Embedding Dimensions: 64 | 867,457 | 67.00% | 67.20% |
| Embedding Dimensions: 256 | 3,269,761 | 74.30% | 73.31% |

### Ablation Study

Two modifications were tested:

1. Removing Dropout
2. Freezing word embedding weights

#### Ablation Results

| Configuration | Accuracy | Change vs. Baseline | F1 Change |
|---|---:|---:|---:|
| Full LSTM | **76.30%** | 0.00 pp | 0.00 pp |
| No Dropout | 70.50% | **−5.80 pp** | −8.95 pp |
| Frozen Embeddings | 74.60% | −1.70 pp | −2.93 pp |

Removing Dropout caused the largest reduction in validation accuracy.

The 5.80 percentage-point decrease suggests that Dropout regularization was beneficial for this sentiment-classification experiment.

Freezing word embeddings reduced validation accuracy by 1.70 percentage points, indicating that learning task-specific embeddings contributed to classification performance.

### Sensitivity to LSTM Hidden Units

| Hidden Units | Validation Accuracy | Validation F1 |
|---|---:|---:|
| 64 | 73.80% | **76.81%** |
| 128 | **76.30%** | 76.13% |
| 256 | 74.50% | 74.58% |

The baseline with 128 hidden units achieved the highest validation accuracy.

However, the 64-unit configuration achieved the highest validation F1 score.

Increasing hidden units to 256 did not improve classification performance.

### Sensitivity to Embedding Dimensions

| Embedding Dimensions | Validation Accuracy | Validation F1 |
|---|---:|---:|
| 64 | 67.00% | 67.20% |
| 128 | **76.30%** | **76.13%** |
| 256 | 74.30% | 73.31% |

Increasing embedding dimensions from 64 to 128 improved validation accuracy by **9.30 percentage points**.

Increasing embedding dimensions further to 256 did not produce additional improvements.

The results demonstrate that increasing model capacity does not always result in higher accuracy.

### Selected Model

The full LSTM achieved the lowest validation loss of **0.5222** and was selected for final testing.

Its configuration included:

- 128 embedding dimensions
- 128 hidden units
- Dropout of 0.3
- Trainable embedding weights
- 1,668,225 trainable parameters
- Best checkpoint: Epoch 4

### Final Test Results

| Metric | Result |
|---|---:|
| Test Samples | 1,000 |
| Test Loss | 0.5373 |
| Accuracy | **75.20%** |
| Precision | 76.81% |
| Recall | 72.20% |
| F1 Score | **74.43%** |

The selected model correctly classified **752 out of 1,000 test reviews**.

The results indicate that the model learned useful sentiment representations while retaining some difficulty distinguishing positive and negative reviews.

### Task 3 Analysis

The LSTM experiments demonstrated that Dropout and trainable word embeddings contributed to improved validation performance.

Removing Dropout caused a larger performance decrease than freezing embedding weights.

For sensitivity analysis, the baseline architecture achieved the highest validation accuracy, while the 64-hidden-unit configuration achieved slightly higher validation F1.

Increasing hidden units or embedding dimensions beyond 128 did not improve validation accuracy.

These results highlight the importance of systematic evaluation when selecting model complexity and regularization settings.

The comparison was based on single runs for each configuration, so additional experiments across random seeds would be needed to establish the stability of these findings.

---

## Overall Analysis

The experiments demonstrated how ablation and sensitivity analysis can improve the understanding of neural network behavior.

In the MLP experiments, feature scaling was the most influential tested preprocessing component, causing a 4.74 percentage-point accuracy reduction when removed.

The MLP was relatively insensitive to learning rate, L2 regularization, random initialization, and first-layer neuron counts within the tested ranges.

Removing the first hidden layer improved mean cross-validation accuracy, suggesting that the full architecture was not necessary to achieve strong performance.

In the LSTM case study, Dropout and trainable embeddings were important for validation performance.

The original LSTM configuration with 128 embedding dimensions and 128 hidden units achieved the highest validation accuracy and the lowest validation loss.

The experiments demonstrated that model complexity should be selected through controlled evaluation rather than assuming that larger architectures will always produce better results.

## Conclusion

Tutorial 16 was successfully completed using scikit-learn and PyTorch, including the original tutorial and all three instructor-assigned tasks:

1. **Remove the First Hidden Layer and Compare Results**
2. **Perform Sensitivity Analysis on Neuron Counts**
3. **Apply Ablation and Sensitivity Analysis to an LSTM Sentiment-Classification Case Study**

The full MLP achieved **97.54% cross-validation accuracy**, while removing the first hidden layer increased accuracy to **98.42%**.

For neuron sensitivity, the `(128, 16)` configuration achieved the highest observed accuracy of **97.715%**.

In the LSTM case study, removing Dropout reduced validation accuracy by **5.80 percentage points**, demonstrating the importance of regularization.

The selected LSTM achieved **75.20% test accuracy**, **76.81% precision**, **72.20% recall**, and **74.43% F1 score**.

Overall, the tutorial demonstrated how ablation and sensitivity analysis provide insight into the contributions of model components, the effects of hyperparameters, and the trade-offs between complexity and performance.

## Technologies Used

- Python
- Scikit-learn
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Hugging Face Datasets
- Google Colab


**Moiz Shahid**

GitHub: [@moiz-shahid](https://github.com/moiz-shahid)
