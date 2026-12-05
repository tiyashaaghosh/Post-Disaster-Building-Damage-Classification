# Deep Learning-Based Building Damage Classification from Post-Disaster Satellite Images


## Problem Statement

After a disaster, manually checking building damage from satellite imagery is slow and difficult to scale. This project studies whether deep learning models can classify cropped building images into four damage levels:

- `destroyed`
- `major-damage`
- `minor-damage`
- `no-damage`

The project also examines how class imbalance affects model performance by comparing results on both imbalanced and balanced versions of the dataset.

## Core Concepts Used

- Image preprocessing from labeled annotation files
- Bounding-box extraction from polygon annotations
- Class-wise dataset balancing by random undersampling
- Train and validation split creation
- Deep learning model training with PyTorch
- Transfer learning with ResNet50
- Model comparison using accuracy, precision, recall, macro F1 score, classification report, and confusion matrix

## Approach / Workflow

The project is organized as a sequence of notebooks:

1. A preprocessing notebook reads post-disaster annotation files and satellite images, extracts building regions using polygon coordinates, resizes the cropped images, and stores them class-wise.
2. The same notebook creates:
   - an imbalanced dataset that keeps the natural class distribution
   - a balanced dataset created by undersampling all classes to the minimum class count
3. Both datasets are split into `train` and `val` folders using an 80:20 split.
4. Separate model notebooks train and evaluate:
   - a custom CNN
   - a pretrained ResNet50 model
   - a hybrid CNN + ResNet50 model
5. The notebooks print epoch-wise training progress and final validation metrics.



### Recorded Dataset Preparation Details

The preprocessing notebook shows the following assumptions and outputs:

- Source folders expected: `train/images` and `train/labels`
- Only the first `200` `post_disaster` label files are processed
- Damage classes used: `no-damage`, `minor-damage`, `major-damage`, `destroyed`
- Original cropped image counts:
  - `no-damage`: `5258`
  - `minor-damage`: `845`
  - `major-damage`: `1091`
  - `destroyed`: `646`
- Balanced dataset count per class after undersampling: `646`
- Balanced train/validation split:
  - train: `516` images per class
  - val: `130` images per class
- Imbalanced train/validation split:
  - train: `4206`, `676`, `872`, `516`
  - val: `1052`, `169`, `219`, `130`

## Key Features

- Converts annotation-based disaster imagery into cropped building-level classification data
- Preserves both imbalanced and balanced dataset versions for comparison
- Compares three model families: CNN, ResNet50, and hybrid CNN + ResNet50
- Stores recorded notebook outputs including classification reports and confusion matrices
- Includes report and workflow diagram files for academic documentation

## Tech Stack

- Python
- Jupyter Notebook / Google Colab
- PyTorch
- Torchvision
- scikit-learn
- OpenCV
- Shapely
- tqdm

## Project Structure

```text
post-disaster-building-damage-classification/
│── notebooks/
│   ├── 01_dataset_preparation_and_balancing.ipynb
│   ├── 02_cnn_imbalanced.ipynb
│   ├── 03_cnn_balanced.ipynb
│   ├── 04_resnet50_imbalanced.ipynb
│   ├── 05_resnet50_balanced.ipynb
│   ├── 06_hybrid_cnn_resnet_imbalanced.ipynb
│   ├── 07_hybrid_cnn_resnet_balanced.ipynb
│   └── archive/
│       └── phase2_resnet_workbook.ipynb
│── docs/
│   ├── final-report-source.docx
│   ├── project-report.pdf
│   ├── workflow-diagram.drawio
│   ├── workflow-diagram.png
│   └── workflow-diagram.svg
│── README.md
│── requirements.txt
│── .gitignore
```

## How to Run

### Recommended Environment

The notebooks were originally created in Google Colab and use Google Drive mounting plus `/content/...` paths. Running in Colab is the closest match to the original setup.

### Option 1: Run in Google Colab

1. Upload the repository to Google Drive or GitHub.
2. Open the required notebook in Colab.
3. Mount Google Drive when prompted by the notebook.
4. Place the input dataset in the folder structure expected by the notebook.
5. Run the notebooks in this order:
   - `01_dataset_preparation_and_balancing.ipynb`
   - any one or more of the model notebooks

### Option 2: Run Locally

1. Create a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Jupyter:

```bash
jupyter notebook
```

4. Open the notebook you want to run.
5. Replace Google Drive mount cells and `/content/...` paths with local paths before execution.

### Notebook Execution Order

- `01_dataset_preparation_and_balancing.ipynb`
- `02_cnn_imbalanced.ipynb`
- `03_cnn_balanced.ipynb`
- `04_resnet50_imbalanced.ipynb`
- `05_resnet50_balanced.ipynb`
- `06_hybrid_cnn_resnet_imbalanced.ipynb`
- `07_hybrid_cnn_resnet_balanced.ipynb`

## Dataset / Input

The project expects an xView2 or xBD-style post-disaster dataset layout with image and label files. The raw dataset is **not included** in this repository.

Expected source structure used by the preprocessing notebook:

```text
train/
├── images/
└── labels/
```

Important notes:

- The preprocessing notebook reads JSON labels and corresponding PNG images.
- It only processes the first `200` `post_disaster` label files found in the label directory.
- The generated dataset is then organized into class-wise folders for model training.

## Output / Results

The notebooks contain recorded results from earlier executions. These results were preserved from the original project files and were **not re-run during repository cleanup** because the dataset is not bundled with the project.

### Recorded Final Metrics from Notebook Outputs

| Model Notebook | Data Version | Accuracy | Precision | Recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| CNN | Imbalanced | 0.7045 | 0.4572 | 0.4106 | 0.3802 |
| CNN | Balanced | 0.5404 | 0.6185 | 0.5404 | 0.5126 |
| ResNet50 | Imbalanced | 0.8478 | 0.7613 | 0.7808 | 0.7703 |
| ResNet50 | Balanced | 0.7058 | 0.7043 | 0.7058 | 0.7000 |
| Hybrid CNN + ResNet50 | Imbalanced | 0.8478 | 0.7579 | 0.7792 | 0.7661 |
| Hybrid CNN + ResNet50 | Balanced | 0.7212 | 0.7233 | 0.7212 | 0.7193 |

