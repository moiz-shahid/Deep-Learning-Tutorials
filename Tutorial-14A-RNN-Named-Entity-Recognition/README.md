# Tutorial 14-A — Named Entity Recognition using Simple RNN (PyTorch)

## Objective

Implement and evaluate a Simple Recurrent Neural Network (RNN) for **Named Entity Recognition (NER)** using PyTorch.

The tutorial focuses on classifying words in sentences into named entity categories, creating a custom annotated dataset, and analyzing the effects of different RNN hyperparameters on model performance.

## Named Entity Recognition (NER)

Named Entity Recognition is a Natural Language Processing (NLP) task that identifies and classifies named entities in text.

The following entity categories were considered:

- **PERSON:** Names of individuals
- **LOCATION:** Geographical locations
- **ORGANIZATION:** Companies and institutions
- **O:** Words that do not represent named entities

For the custom dataset, **BIO tagging** was implemented to identify the beginning (`B-`) and continuation (`I-`) of entities.

## Experiments

### Part 1 — Basic Simple RNN Implementation

A Simple RNN was implemented using PyTorch to perform word-level NER on a small dataset containing two sentences.

The architecture consisted of:

- Word embedding layer with 50 dimensions
- Simple RNN with 50 hidden units
- Dropout of 0.1
- Fully connected classification layer

The model was trained using Adam and Cross-Entropy loss for 3 epochs.

**Results:**

| Metric | Result |
|---|---:|
| Training Sentences | 2 |
| Epochs | 3 |
| Learning Rate | 0.001 |
| Final Training Loss | 1.3056 |
| Final Training Token Accuracy | 50.00% |

The model correctly identified some person and location entities but struggled with unfamiliar words due to the limited training dataset.

### Task 1 — Custom NER Dataset

A custom dataset containing **48 annotated sentences** was developed, covering persons, organizations, and locations.

The dataset was divided into:

- Training: 33 sentences
- Validation: 7 sentences
- Testing: 8 sentences

BIO tagging was used with seven output classes: `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, and `I-LOC`.

A Simple RNN with 64 hidden units and 50-dimensional word embeddings was trained for 50 epochs using Adam with a learning rate of 0.001.

**Results:**

| Metric | Result |
|---|---:|
| Training Loss | 0.0299 |
| Validation Loss | 0.1103 |
| Validation Token Accuracy | 97.30% |
| Validation Entity F1 | 96.55% |
| Test Token Accuracy | **93.33%** |
| Test Entity Precision | 100.00% |
| Test Entity Recall | 84.21% |
| Test Entity F1 | **91.43%** |

The model successfully identified person names, organizations, and locations in the tested example sentences.

### Task 2 — RNN Hyperparameter Optimization

The effects of three hyperparameters were investigated:

1. **Hidden units:** 32, 64, 128
2. **Training epochs:** 20, 50, 100
3. **Learning rates:** 0.0001, 0.001, 0.01

Seven unique model configurations were evaluated using the same training and validation splits.

#### Effect of Hidden Units

| Hidden Units | Validation F1 | Validation Loss |
|---|---:|---:|
| 32 | 96.55% | 0.2244 |
| 64 | 96.55% | 0.1103 |
| 128 | 96.55% | **0.0739** |

Increasing the number of hidden units reduced validation loss but did not improve entity-level F1.

#### Effect of Training Epochs

| Epochs | Validation F1 | Validation Loss |
|---|---:|---:|
| 20 | 85.71% | 0.4653 |
| 50 | 96.55% | 0.1103 |
| 100 | 96.55% | **0.0615** |

Increasing training from 20 to 50 epochs improved entity recognition. Additional training reduced validation loss without increasing entity F1.

#### Effect of Learning Rate

| Learning Rate | Validation F1 | Validation Loss |
|---|---:|---:|
| 0.0001 | 40.00% | 1.4380 |
| 0.001 | 96.55% | 0.1103 |
| 0.01 | 96.55% | **0.0486** |

A learning rate of 0.01 achieved the lowest validation loss and was selected using the predefined validation criteria.

## Final Model Comparison

| Metric | Original Custom RNN | Selected Hyperparameter RNN |
|---|---:|---:|
| Hidden Units | 64 | 64 |
| Epoch Budget | 50 | 50 |
| Learning Rate | 0.001 | 0.01 |
| Test Token Accuracy | **93.33%** | 91.11% |
| Test Entity Precision | **100.00%** | 94.12% |
| Test Entity Recall | 84.21% | 84.21% |
| Test Entity F1 | **91.43%** | 88.89% |
| Test Loss | **0.2332** | 0.2920 |

Although hyperparameter tuning reduced validation loss, the original custom RNN achieved slightly better test performance.

## Analysis

The experiments demonstrated the importance of dataset size and hyperparameter selection in RNN-based Named Entity Recognition.

The original two-sentence model achieved only 50% training token accuracy after three epochs, highlighting the limitations of insufficient training data.

Expanding the dataset to 48 annotated sentences and training for 50 epochs improved performance substantially. The custom RNN achieved **93.33% test token accuracy** and **91.43% entity-level F1**.

Hyperparameter experiments showed that increasing hidden units and training epochs could reduce validation loss. Learning rate also had a significant effect on convergence.

However, the configuration with the lowest validation loss did not achieve the highest test F1.

The small dataset and repeated entity patterns limit how broadly these results can be generalized to real-world NER tasks.

## Conclusion

A Simple RNN-based Named Entity Recognition system was successfully implemented using PyTorch.

Both instructor-assigned tasks were completed:

- Creation and evaluation of a custom NER dataset
- Analysis of RNN hidden units, training epochs, and learning rates

The original custom RNN achieved the highest test entity F1 of **91.43%**, while the selected hyperparameter configuration achieved **88.89%**.

The experiments demonstrated how recurrent neural networks perform sequence labeling and how dataset quality and model hyperparameters influence NER performance.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

## Notebook

`DL_Tutorial_14A.ipynb`

## Author

**Moiz Shahid**

GitHub: [@moiz-shahid](https://github.com/moiz-shahid)
