Deep Learning-Based Building Damage Classification from Post-Disaster Satellite Imagery

Project Overview

An image classification project that leverages deep learning to automate building damage assessment using post-disaster satellite imagery.

The system extracts individual building regions from annotated satellite images and classifies them into four damage categories:

* No Damage
* Minor Damage
* Major Damage
* Destroyed

The project investigates how different deep learning architectures perform under varying dataset distributions, with particular emphasis on the impact of class imbalance.

Objectives

* Automate building-level damage classification using satellite imagery.
* Transform polygon-based annotations into individual building image samples.
* Investigate the effects of class imbalance on classification performance.
* Compare conventional CNNs, transfer learning, and hybrid deep learning architectures.

Methodology

The project follows a modular workflow consisting of data preparation, model development, and performance evaluation.

1. Data Preprocessing

* Processed JSON annotation files and corresponding satellite images.
* Extracted building regions using polygon coordinates and bounding-box-based cropping.
* Resized and organized extracted images into four damage categories.

2. Dataset Preparation

Created two dataset variants for comparative experimentation:

* Imbalanced Dataset: Preserves the original distribution of damage categories.
* Balanced Dataset: Uses random undersampling to achieve equal representation across all four classes.

Both datasets were divided into training and validation sets using an 80:20 split.

3. Model Development

Implemented and evaluated three deep learning architectures:

* Custom CNN: A convolutional neural network designed for building image classification.
* ResNet50: A pretrained residual network leveraging transfer learning.
* Hybrid CNN + ResNet50: A combined architecture exploring the integration of custom convolutional feature learning with ResNet50.

4. Model Evaluation

Model performance was assessed using:

* Accuracy
* Precision
* Recall
* Macro F1-score
* Classification Reports
* Confusion Matrices

Dataset Information

Source: xView2 / xBD-style post-disaster satellite imagery.

Damage Category	Original Samples
No Damage	5,258
Minor Damage	845
Major Damage	1,091
Destroyed	646
Total	7,840

The balanced dataset contains 646 samples per category, resulting in 2,584 building images.

Note: The preprocessing pipeline currently processes the first 200 post-disaster annotation files. The raw dataset is not included in this repository.

Technology Stack

Category	Technologies
Programming Language	Python
Deep Learning	PyTorch, Torchvision
Image Processing	OpenCV, Shapely
Data Processing	NumPy, Pandas
Model Evaluation	Scikit-learn
Progress Tracking	tqdm
Development Environment	Jupyter Notebook, Google Colab

Repository Structure

Building-Damage-Classification/
│
├── 01_dataset_preparation_and_balancing.ipynb
├── 02_cnn_imbalanced.ipynb
├── 03_cnn_balanced.ipynb
├── 04_resnet50_imbalanced.ipynb
├── 05_resnet50_balanced.ipynb
├── 06_hybrid_cnn_resnet_imbalanced.ipynb
├── 07_hybrid_cnn_resnet_balanced.ipynb
│
├── requirements.txt
├── README.md
├── report/
└── workflow_diagram/

Getting Started

Prerequisites

* Python 3.x
* Jupyter Notebook or Google Colab
* PyTorch and Torchvision
* Required Python dependencies

Installation

Clone the repository:

git clone YOUR_REPOSITORY_URL
cd Building-Damage-Classification

Install dependencies:

pip install -r requirements.txt

Launch Jupyter Notebook:

jupyter notebook

Execution Order

1. Run 01_dataset_preparation_and_balancing.ipynb.
2. Generate the balanced and imbalanced datasets.
3. Execute the desired model notebooks.
4. Compare the recorded evaluation results.

Dataset Setup

The project expects an xView2/xBD-style dataset organized as follows:

train/
├── images/
└── labels/

The annotation files must be in JSON format, with corresponding satellite images in PNG format.

Environment Note: The notebooks were originally developed in Google Colab and use Google Drive mounting and /content/ directory paths. For local execution, update the relevant paths and remove or replace Google Drive mounting cells.

Results & Evaluation

The experiments compare the performance of three deep learning architectures across balanced and imbalanced datasets.

The evaluation highlights the influence of class distribution on model performance and explores the effectiveness of transfer learning and hybrid architectures for multi-class building damage classification.

Previously recorded notebook outputs include training progress, classification reports, and confusion matrices. These results have not been independently reproduced.

Project Significance

Automated building damage classification can contribute to faster post-disaster infrastructure assessment by reducing the need for entirely manual image inspection.

This project explores the potential of deep learning-based computer vision as a tool for supporting disaster response, infrastructure evaluation, and damage assessment.

Future Scope

* Extend training to the complete xBD dataset.
* Explore advanced architectures such as Vision Transformers.
* Improve minority-class recognition through augmentation and class-weighted learning.
* Investigate building-level damage localization and severity mapping.
* Develop an interactive interface for visualizing classification predictions.
