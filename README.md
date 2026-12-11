Deep Learning-Based Building Damage Classification from Post-Disaster Satellite Imagery

Project Overview

Developed a deep learning-based image classification system to assess building damage from post-disaster satellite imagery. The project focuses on automating building-level damage assessment by extracting individual structures from annotated satellite images and classifying them into four damage categories: No Damage, Minor Damage, Major Damage, and Destroyed.

A key objective was to investigate the impact of class imbalance on model performance by evaluating multiple deep learning architectures across both naturally distributed and balanced datasets.

Technical Approach

The project follows a structured machine learning pipeline:

1. Data Preprocessing & Building Extraction: Processed xView2/xBD-style JSON annotations to extract building regions using polygon coordinates and bounding-box-based image cropping.
2. Dataset Preparation: Generated two dataset variants — an imbalanced dataset preserving the original class distribution and a balanced dataset using random undersampling.
3. Data Splitting: Created stratified 80:20 training and validation splits for model development and evaluation.
4. Model Development: Implemented and compared three architectures:
    * Custom Convolutional Neural Network (CNN)
    * Transfer Learning using pretrained ResNet50
    * Hybrid CNN + ResNet50 architecture
5. Performance Evaluation: Assessed model performance using accuracy, precision, recall, macro F1-score, classification reports, and confusion matrices.

Dataset Statistics

The preprocessing pipeline extracted 7,840 building images across four damage categories.

MODEL PERFORMANCE COMPARISON

Model                  Dataset       Accuracy   Precision   Recall    Macro F1

CNN                    Imbalanced    70.45%     45.72%      41.06%    38.02%
CNN                    Balanced      54.04%     61.85%      54.04%    51.26%

ResNet50               Imbalanced    84.78%     76.13%      78.08%    77.03%
ResNet50               Balanced      70.58%     70.43%      70.58%    70.00%

Hybrid CNN + ResNet50  Imbalanced    84.78%     75.79%      77.92%    76.61%
Hybrid CNN + ResNet50  Balanced      72.12%     72.33%      72.12%    71.93%
The balanced dataset was created through random undersampling to ensure equal representation of all four classes.

Model Performance

Recorded validation results from previous notebook executions:

Model	Dataset	Accuracy	Macro F1
CNN	Imbalanced	70.45%	38.02%
CNN	Balanced	54.04%	51.26%
ResNet50	Imbalanced	84.78%	77.03%
ResNet50	Balanced	70.58%	70.00%
Hybrid CNN + ResNet50	Imbalanced	84.78%	76.61%
Hybrid CNN + ResNet50	Balanced	72.12%	71.93%

Key Findings

* ResNet50 achieved the strongest overall performance on the imbalanced dataset, with 84.78% validation accuracy and a 77.03% macro F1-score.
* The Hybrid CNN + ResNet50 architecture achieved the best performance on the balanced dataset, with 72.12% accuracy and a 71.93% macro F1-score.
* Class balancing improved the macro F1-score across all three architectures, highlighting the importance of addressing class imbalance when evaluating multi-class damage classification tasks.
* The comparison demonstrates how dataset distribution and model architecture influence classification performance.

Technology Stack

Programming: Python

Deep Learning: PyTorch, Torchvision

Image Processing: OpenCV, Shapely

Data Analysis & Evaluation: NumPy, Pandas, Scikit-learn

Environment: Jupyter Notebook, Google Colab

Repository Structure & Execution

The project is organized into eight notebooks, covering dataset preparation, balancing, model training, and comparative evaluation.

Run the dataset preparation notebook first, followed by the desired model training notebooks.

Note: The raw satellite imagery dataset is not included in the repository. Previously recorded model outputs are retained in the notebooks and have not been independently reproduced.
