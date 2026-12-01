# Tutorial 14-B — English-to-Urdu Translation and Baby Name Generation using RNN (PyTorch)

## Objective

Implement and evaluate Recurrent Neural Networks (RNNs) using PyTorch for **English-to-Urdu machine translation** and **baby name generation**.

The tutorial focuses on encoder-decoder sequence-to-sequence learning, custom dataset preparation, hyperparameter experiments, and character-level sequence generation.

## Introduction

Recurrent Neural Networks (RNNs) are designed to process sequential data by maintaining a hidden state that captures information from previous time steps.

This tutorial demonstrates two RNN applications:

- **English-to-Urdu Translation:** A sequence-to-sequence encoder-decoder RNN translates English sentences into Urdu.
- **Baby Name Generation:** A character-level RNN generates baby names by predicting one character at a time.

## Experiments

### Part 1 — English-to-Urdu Translation using Simple RNN

A Simple RNN encoder-decoder architecture was implemented using PyTorch.

A small parallel corpus containing **12 English–Urdu sentence pairs** was prepared and tokenized.

The architecture consisted of:

- English word embedding layer
- Simple RNN encoder
- Urdu word embedding layer
- Simple RNN decoder
- Fully connected output layer
- Teacher forcing during training
- Autoregressive decoding during translation generation

The model was trained for 100 epochs using Adam with a learning rate of 0.001 and Cross-Entropy loss.

**Results:**

| Metric | Result |
|---|---:|
| Sentence Pairs | 12 |
| Embedding Dimensions | 128 |
| Hidden Units | 128 |
| Trainable Parameters | 77,856 |
| Epochs | 100 |
| Learning Rate | 0.001 |
| Final Training Loss | **0.0270** |
| Training Token Accuracy | **100.00%** |

The model successfully reproduced the expected Urdu translations for the selected training sentences.

However, the 100% accuracy represents teacher-forced training performance rather than translation accuracy on unseen data.

### Task 1 — Custom English-to-Urdu Translation Dataset

A custom dataset containing **48 English–Urdu sentence pairs** was created.

The dataset was divided into:

- Training: 33 sentence pairs
- Validation: 7 sentence pairs
- Testing: 8 sentence pairs

The encoder-decoder Simple RNN was trained for 120 epochs using Adam with a learning rate of 0.001.

The checkpoint with the lowest validation loss was selected.

**Experimental Results:**

| Metric | Result |
|---|---:|
| Initial Training Loss | 4.2648 |
| Final Training Loss | 0.0093 |
| Best Validation Loss | **2.7125** |
| Best Checkpoint Epoch | 15 |
| Test Loss | 3.0969 |
| Test Token Accuracy | **36.11%** |
| Generated Sentence Exact Match | **0.00%** |

The model achieved a very low training loss but struggled to translate unseen sentences.

A major limitation was the high unknown-word rate in the test dataset:

- English unknown-word rate: 41.67%
- Urdu unknown-word rate: 42.86%

The model frequently generated memorized Urdu phrases rather than accurate translations of the English inputs.

### Task 2 — RNN Hyperparameter Experiments

The effects of three hyperparameters were investigated:

1. **Hidden units:** 64, 128, 256
2. **Training epochs:** 40, 80, 120
3. **Learning rates:** 0.0003, 0.001, 0.003

Seven unique configurations were evaluated using the same training and validation datasets.

#### Effect of Hidden Units

| Hidden Units | Validation Loss | Validation Token Accuracy |
|---|---:|---:|
| 64 | 3.0709 | 39.47% |
| 128 | **2.7381** | **44.74%** |
| 256 | 2.9044 | 42.11% |

The model with 128 hidden units achieved the best validation performance among the tested hidden sizes.

#### Effect of Training Epochs

| Epoch Budget | Best Checkpoint | Validation Loss |
|---|---:|---:|
| 40 | 14 | 2.7381 |
| 80 | 14 | 2.7381 |
| 120 | 14 | 2.7381 |

All configurations selected the same checkpoint at epoch 14, showing that additional training did not improve validation performance.

#### Effect of Learning Rate

| Learning Rate | Best Checkpoint | Validation Loss |
|---|---:|---:|
| 0.0003 | 43 | **2.7361** |
| 0.001 | 14 | 2.7381 |
| 0.003 | 5 | 2.7579 |

A learning rate of 0.0003 achieved the lowest validation loss.

#### Final Model Comparison

| Metric | Task 1 RNN | Selected Task 2 RNN |
|---|---:|---:|
| Hidden Units | 128 | 128 |
| Learning Rate | 0.001 | 0.0003 |
| Test Loss | **3.0969** | 3.1033 |
| Test Token Accuracy | 36.11% | 36.11% |
| Generated Sentence Exact Match | 0.00% | 0.00% |

Hyperparameter tuning slightly improved validation loss but did not improve test translation accuracy.

The results demonstrate that better optimization alone cannot overcome the limitations of an insufficient dataset and restricted vocabulary.

### Task 3 — Baby Name Generation using One-to-Many RNN

A character-level Simple RNN was implemented to generate baby names sequentially.

A dataset containing **100 unique baby names** was prepared.

Each name was encoded as a sequence of characters using special start, end, and padding tokens.

The architecture consisted of:

- Character embedding layer with 32 dimensions
- Simple RNN with 128 hidden units
- Fully connected character prediction layer
- Autoregressive name generation
- Temperature-based sampling

The model was trained for 150 epochs using Adam with a learning rate of 0.003 and Cross-Entropy loss.

**Experimental Results:**

| Metric | Result |
|---|---:|
| Training Names | 100 |
| Character Vocabulary | 24 |
| Trainable Parameters | 24,600 |
| Embedding Dimensions | 32 |
| Hidden Units | 128 |
| Epochs | 150 |
| Learning Rate | 0.003 |
| Initial Training Loss | 2.8794 |
| Final Training Loss | **0.7848** |
| Initial Character Accuracy | 22.68% |
| Final Character Accuracy | **70.64%** |

#### Generated Baby Names

At a sampling temperature of 0.8, the model generated names including:

**Ali, Rabia, Ismail, Junaid, Hania, Aleena, Zara, Ibrahim, Mahnoor, Sumaya, Huzaifa, Sobia, Ammar, Yusra, Zoya, Aiza, Rayyan, and Iqra.**

The model generated recognizable baby names, demonstrating successful character-level sequence generation.

However, all generated names were already present in the training dataset.

#### Effect of Sampling Temperature

| Temperature | Samples | Unique Names | Training Matches | Novel Sample Rate |
|---|---:|---:|---:|---:|
| 0.5 | 20 | 18 | 20 | 0% |
| 0.8 | 20 | 18 | 20 | 0% |
| 1.2 | 20 | **20** | 20 | 0% |

Increasing sampling temperature to 1.2 produced the highest diversity among the generated samples.

However, none of the 60 generated samples were novel relative to the training dataset.

## Overall Analysis

The experiments demonstrated the application of Simple RNN architectures to two different sequence-learning tasks.

For English-to-Urdu translation, the encoder-decoder model successfully learned the small original training corpus, reaching 100% teacher-forced training accuracy.

However, the custom translation model struggled with unseen sentences, achieving only 36.11% test token accuracy and 0% generated sentence exact match.

Hyperparameter tuning improved validation loss slightly but did not resolve the translation model's generalization problem.

For baby-name generation, the character-level RNN learned useful character patterns and achieved 70.64% training character accuracy.

Temperature-based sampling enabled the model to generate multiple recognizable names, but all generated samples were already present in the training dataset.

These findings demonstrate the importance of dataset size, vocabulary coverage, model architecture, and sampling strategies in sequence-learning tasks.

## Conclusion

Tutorial 14-B was successfully completed using PyTorch, including all three instructor-assigned tasks:

- Creation and evaluation of a custom English–Urdu translation dataset
- Investigation of RNN hidden units, training epochs, and learning rates
- Implementation of a one-to-many character-level RNN for baby-name generation

The custom translation model achieved **36.11% test token accuracy** and **0% generated sentence exact match**, highlighting the difficulty of generalizing from limited training data.

The baby-name generator achieved **70.64% character-level training accuracy** and successfully generated recognizable names through autoregressive decoding.

Overall, the experiments demonstrated the strengths and limitations of Simple RNN architectures for sequence-to-sequence translation and character-level text generation.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
