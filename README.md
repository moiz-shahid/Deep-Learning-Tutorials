# Deep-Learning-Tutorials

This repository contains implementations of tutorials and practical exercises completed as part of the **Deep Learning** course.

The repository is organized tutorial-wise, with each folder containing the code and related material for a specific tutorial.

## Tutorials

### Tutorial 01 - Understanding a Perceptron

This tutorial covers the basic implementation and working of a Perceptron, including:

- Perceptron architecture
- Weights and bias
- Weighted sum
- Activation functions
- Training and testing
- Iris dataset classification
- Manual input and prediction
- Sigmoid activation function

### Tutorial 02 - MLP Classifier

Implementation and analysis of a Multi-Layer Perceptron classifier using the Iris dataset, including experiments with different network architectures and learning rates.

### Tutorial 03 - ANN for MNIST Digit Classification

Implementation and evaluation of an Artificial Neural Network for MNIST handwritten digit classification, including architecture and activation experiments, optimizer comparison, overfitting analysis, Early Stopping, and Dropout regularization.

### Tutorial 04 - Data Augmentation using PyTorch

Implementation of image data augmentation using PyTorch and torchvision. A single JPEG image is transformed using rotation, shear, zoom, horizontal flipping, and brightness adjustment to generate 40 augmented images.

### Tutorial 05 — Convolutional Neural Network (CNN) using PyTorch

Implementation and evaluation of CNN architectures for CIFAR-10 image classification using PyTorch.

Experiments include kernel size comparison, convolutional layers and filters, fully connected architectures, model accuracy improvement, and overfitting reduction using data augmentation and regularization.

The improved CNN achieved **80.31% test accuracy**.

### Tutorial 06 — Transfer Learning using PyTorch

Implementation of image classification using pretrained VGG16, ResNet50, AlexNet, ResNet101, and MobileNetV2 models.

The tutorial includes top-five ImageNet predictions and a transfer-learning experiment using pretrained ResNet18 on the MNIST dataset.

The transfer-learning model achieved **92.30% test accuracy** after five epochs.

### Tutorial 07 — Feature Extraction vs. Fine-Tuning using PyTorch

Comparison of feature extraction and fine-tuning using pretrained VGG16 and ResNet50 models on the Hymenoptera ants-versus-bees dataset.

The tutorial also includes a custom CNN trained from scratch and experiments with improving fine-tuning through learning-rate adjustment, Dropout, weight decay, and Early Stopping.

The highest validation accuracy achieved was **96.73%** using improved ResNet50 fine-tuning.

### Tutorial 08 — Object Detection using Faster R-CNN (PyTorch)

Implementation and evaluation of a custom Faster R-CNN object detection model using PyTorch.

The tutorial covers CNN backbone construction, Region Proposal Networks (RPN), ROI Pooling, bounding-box regression, IoU, precision, recall, and mAP.

Experiments include comparing different numbers of convolutional layers, testing object detection on real images, and training a custom Faster R-CNN model using a 150-image bottle dataset.

The final model achieved **79.21% test mAP@0.5** and **35.70% test mAP@0.5:0.95**.

### Tutorial 08-A — Object Detection using Pretrained Faster R-CNN (PyTorch)

Implementation and evaluation of pretrained Faster R-CNN object detection models using PyTorch and Torchvision.

Experiments include testing object detection on a custom image, comparing ResNet50-FPN, MobileNetV3-FPN, and ResNet50-FPN V2 models, and evaluating detection performance on a 150-image bottle dataset using mAP.

ResNet50-FPN V2 achieved the highest detection performance with **97.99% mAP@0.5** and **87.45% mAP@0.5:0.95**, while MobileNetV3-FPN achieved the fastest inference time.

### Tutorial 09 — Object Detection using SSD and YOLO (PyTorch)

Implementation and evaluation of custom and pretrained SSD and YOLO object detection models using PyTorch.

Experiments include constructing SSD and YOLO architectures from scratch, training both models on a 150-image bottle dataset, and fine-tuning pretrained SSD300-VGG16 and YOLOv8 Nano models.

The pretrained YOLOv8 Nano achieved the highest detection performance with **94.79% test mAP@0.5** and **85.89% test mAP@0.5:0.95**, outperforming the custom models and pretrained SSD.

### Tutorial 10 — Image Segmentation using U-Net (PyTorch)

Implementation and evaluation of a custom U-Net architecture for binary image segmentation using PyTorch.

Experiments include training U-Net on synthetic images and the Oxford-IIIT Pet dataset, comparing original and deeper U-Net architectures, and analyzing the effect of different learning rates on segmentation performance.

The deeper U-Net achieved **70.03% validation Dice** and **54.63% validation IoU** in the architecture comparison. The final selected model achieved **64.71% test Dice** and **50.15% test IoU** using a learning rate of 0.0001.

### Tutorial 11 — Semantic Segmentation using DeepLabV3 and Mask R-CNN (PyTorch)

Implementation and evaluation of pretrained DeepLabV3-ResNet101 and Mask R-CNN ResNet50-FPN models using PyTorch and Torchvision.

Experiments include semantic segmentation using DeepLabV3, instance segmentation using Mask R-CNN, visualization of segmentation masks, and performance comparison on the Oxford-IIIT Pet dataset using pixel accuracy, Dice, and IoU.

DeepLabV3-ResNet101 achieved the highest segmentation performance with **86.54% test Dice** and **80.18% test IoU**, outperforming Mask R-CNN on the evaluated dataset.

### Tutorial 12 — Basic Autoencoders using PyTorch

Implementation and evaluation of convolutional autoencoders for MNIST handwritten digit reconstruction using PyTorch.

Experiments include building a basic encoder-decoder architecture, training for 50 epochs, visualizing reconstructed images, and improving the architecture using additional convolutional layers, Batch Normalization, and transposed convolutions.

The improved autoencoder achieved **0.059357 test BCE loss** and **0.000296 test MSE**, reducing reconstruction errors by **4.41%** and **67.55%**, respectively, compared with the original model.

### Tutorial 13 — Denoising Autoencoders using PyTorch

Implementation and evaluation of denoising autoencoders for reconstructing clean MNIST handwritten digits from images corrupted with Gaussian noise using PyTorch.

Experiments include implementing a basic denoising autoencoder, developing a deeper architecture using additional convolutional layers and Batch Normalization, and implementing a Variational Autoencoder (VAE) with reparameterization, KL-divergence loss, and latent-space image generation.

The deep denoising autoencoder achieved the best reconstruction performance with **0.088734 test BCE loss** and **0.008836 test MSE**, reducing reconstruction errors by **7.49%** and **19.89%**, respectively, compared with the basic model.

### Tutorial 14-A — Named Entity Recognition using Simple RNN (PyTorch)

Implementation and evaluation of a Simple Recurrent Neural Network (RNN) for Named Entity Recognition (NER) using PyTorch.

Experiments include implementing a basic RNN for word-level entity classification, creating a custom dataset containing 48 BIO-annotated sentences, and evaluating entity recognition using token accuracy, entity precision, recall, and F1 score.

The tutorial also investigates the effects of changing RNN hidden units, training epochs, and learning rates across seven model configurations.

The original custom RNN achieved **93.33% test token accuracy** and **91.43% entity-level F1**. The selected hyperparameter configuration achieved **91.11% test token accuracy** and **88.89% entity-level F1**, demonstrating that improved validation loss does not always result in better test performance.

### Tutorial 14-B — English-to-Urdu Translation and Baby Name Generation using RNN (PyTorch)

Implementation and evaluation of Recurrent Neural Networks for English-to-Urdu machine translation and character-level baby name generation using PyTorch.

Experiments include implementing a Simple RNN encoder-decoder architecture, creating a custom dataset containing 48 English–Urdu sentence pairs, and investigating the effects of hidden units, training epochs, and learning rates across seven model configurations.

The tutorial also includes developing a character-level, one-to-many RNN for baby name generation using a dataset of 100 unique names and evaluating temperature-based sampling.

The original translation model achieved **100% teacher-forced training token accuracy** on 12 sentence pairs. However, the custom translation model achieved **36.11% test token accuracy** and **0% generated sentence exact match**, highlighting the challenges of limited training data and vocabulary coverage.

The baby name generator achieved **70.64% training character accuracy** and successfully generated recognizable names. Increasing sampling temperature improved output diversity, although all generated names were present in the training dataset.

### Tutorial 15 — Long Short-Term Memory (LSTM) using PyTorch

Implementation and evaluation of Long Short-Term Memory (LSTM) networks for Google stock-price forecasting and IMDb movie-review sentiment classification using PyTorch.

Experiments include predicting Google closing prices from 60-day historical sequences, comparing a two-layer LSTM with a Simple RNN and a persistence baseline, and training an LSTM sentiment classifier on 10,000 IMDb training reviews with 2,000 validation and 2,000 test reviews.

For stock-price forecasting, the Simple RNN achieved **$27.3419 test MAE** compared with the LSTM's **$28.1504 test MAE**. The persistence baseline performed best with **$1.8837 test MAE**, highlighting the difficulty both neural models had generalizing to later stock-price levels.

For sentiment analysis, the LSTM achieved **76.50% test accuracy**, **74.63% precision**, **80.30% recall**, and **77.36% F1 score** on held-out IMDb reviews.

### Tutorial 16 — Ablation and Sensitivity Analysis (Neural Network Classifier)

Implementation of ablation studies and sensitivity analyses to evaluate the importance of model components, hyperparameters, and input features using scikit-learn and PyTorch.

The original experiments use an MLP classifier on the Wisconsin Breast Cancer dataset, including component-removal studies, learning-rate and regularization sweeps, random-seed and input-noise robustness, and permutation importance. The full MLP achieved **97.54% mean 5-fold cross-validation accuracy**. Removing feature scaling decreased accuracy by **4.74 percentage points**.

Instructor Task 1 compares removing the first and second hidden layers: the single-layer **(16,)** MLP achieved **98.418% CV accuracy**, compared with **97.539%** for the full **(32, 16)** model. Task 2 varies first-layer neurons across 8, 16, 32, 64, and 128, with **(128, 16)** achieving the highest observed mean accuracy of **97.715%**.

Task 3 applies ablation and sensitivity analysis to the IMDb sentiment-classification LSTM from Tutorial 15. Removing Dropout decreased validation accuracy by **5.80 percentage points**, and freezing embeddings decreased it by **1.70 points**. The selected full LSTM achieved **75.20% test accuracy**, **76.81% precision**, **72.20% recall**, and **74.43% F1 score** on 1,000 held-out reviews.

## Repository Structure

```text
Deep-Learning-Tutorials/
│
├── Tutorial-01-Perceptron/
│   ├── Perceptron.py
│   └── README.md
│
├── Tutorial-02-MLP/
│   ├── DL_Tutorial_2.ipynb
│   └── README.md
│
├── Tutorial-03-ANN-MNIST/
│   ├── DL_Tutorial_3.ipynb
│   └── README.md
│
├── Tutorial-04-Data-Augmentation/
│   ├── DL_Tutorial_4.ipynb
│   └── README.md
│
├── Tutorial-05-CNN/
│   ├── DL_Tutorial_5.ipynb
│   └── README.md
│
├── Tutorial-06-Transfer-Learning/
│   ├── DL_Tutorial_6.ipynb
│   └── README.md
│
├── Tutorial-07-Feature-Extraction-Fine-Tuning/
│   ├── DL_Tutorial_7.ipynb
│   └── README.md
│
├── Tutorial-08-Faster-RCNN-Object-Detection/
│   ├── DL_Tutorial_8.ipynb
│   └── README.md
│
├── Tutorial-08A-Pretrained-Faster-RCNN/
│   ├── DL_Tutorial_8A.ipynb
│   └── README.md
│
├── Tutorial-09-SSD-YOLO-Object-Detection/
│   ├── DL_Tutorial_9.ipynb
│   └── README.md
│
├── Tutorial-10-UNet-Image-Segmentation/
│   ├── DL_Tutorial_10.ipynb
│   └── README.md
│
├── Tutorial-11-DeepLabV3-Mask-RCNN-Segmentation/
│   ├── DL_Tutorial_11.ipynb
│   └── README.md
│
├── Tutorial-12-Basic-Autoencoders/
│   ├── DL_Tutorial_12.ipynb
│   └── README.md
│
├── Tutorial-13-Denoising-Autoencoders/
│   ├── DL_Tutorial_13.ipynb
│   └── README.md
│
├── Tutorial-14A-RNN-Named-Entity-Recognition/
│   ├── DL_Tutorial_14A.ipynb
│   └── README.md
│
├── Tutorial-14B-RNN-English-Urdu-Translation/
│   ├── DL_Tutorial_14B.ipynb
│   └── README.md
├── Tutorial-14B-RNN-English-Urdu-Translation/
│   ├── DL_Tutorial_14B.ipynb
│   └── README.md
│
├── Tutorial-15-LSTM/
│   ├── DL_Tutorial_15.ipynb
│   └── README.md
│
├── Tutorial-16-Ablation-Sensitivity-Analysis/
│   ├── DL_Tutorial_16.ipynb
│   └── README.md
│
└── README.md
```
