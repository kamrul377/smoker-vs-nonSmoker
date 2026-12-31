







# Smoker vs Non-Smoker Image Classification using CNN

Digital Image Processing group project: binary classification of visible smoking activity in images.

Two models are compared: a custom CNN and MobileNetV2 transfer learning. **MobileNetV2** was selected as the best model (by validation loss).

## Objective
To classify whether an image shows visible smoking activity, and to compare a CNN trained from scratch with a pretrained model on the same data.

## Workflow
```mermaid
flowchart LR
    A[Dataset] --> B[Cleaning and deduplication]
    B --> C[70/15/15 split]
    C --> D[Augmentation]
    D --> E[Custom CNN / MobileNetV2]
    E --> F[Test evaluation]
    F --> G[Streamlit app]
```

## Tools and technologies
Python, TensorFlow/Keras, NumPy, Pillow, Matplotlib, scikit-learn, Streamlit, Google Colab.

## Dataset
Ali Khan (2020), *Dataset containing smoking and not-smoking images*, Mendeley Data, CC BY 4.0.

- Original source: https://doi.org/10.17632/7b52hhzs3r.1
- Copy used: https://drive.google.com/file/d/1ZmVydQMew3zbTl8wDN-8ajQ3ntYowRHx/view

1960 usable images (1003 NotSmoking, 957 Smoking). 2060 duplicate files and 400 files without a class label were skipped.

| Split | NotSmoking | Smoking | Total |
|---|---|---|---|
| Train | 702 | 670 | 1372 |
| Validation | 150 | 144 | 294 |
| Test | 151 | 143 | 294 |

## Preprocessing
- Unreadable images and exact duplicates (SHA-256) removed
- Converted to RGB, resized to 224x224
- Stratified 70/15/15 split
- Augmentation on training data only: horizontal flip, rotation, zoom, contrast

## Model architecture
1. **Custom CNN** (422,113 parameters): Conv2D blocks (32, 64, 128) with BatchNorm, ReLU and max pooling, then Conv2D 256, global average pooling, Dense 128, dropout 0.45, sigmoid output.
2. **MobileNetV2:** frozen ImageNet weights, global average pooling, dropout 0.30, sigmoid output.

## Training
Adam (learning rate 0.001), binary cross-entropy, batch size 32, early stopping and learning-rate reduction on validation loss. Maximum epochs: 25 (Custom CNN), 15 (MobileNetV2).

## Results (test set, macro average)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Custom CNN | 73.47% | 73.52% | 73.52% | 73.47% |
| MobileNetV2 | TODO | TODO | TODO | TODO |

## Output preview
### Sample predictions
![Sample predictions 1](assets/predictions1.png)
![Sample predictions 2](assets/predictions2.png)

### Accuracy and loss curves
![Accuracy](assets/accuracy.png)
![Loss](assets/loss.png)

### Confusion matrices
![Custom CNN](assets/Custom_CNN_confusion.png)
![MobileNetV2](assets/MobileNetV2_confusion.png)

## Result analysis (Custom CNN)
| | Predicted NotSmoking | Predicted Smoking |
|---|---|---|
| **Actual NotSmoking** | 108 | 43 |
| **Actual Smoking** | 35 | 108 |

- 216 of 294 test images were classified correctly.
- There were more false positives (43) than false negatives (35).
- Training and validation accuracy stayed close by the end, showing no clear sign of overfitting.

## Why MobileNetV2?
It starts with features learned from ImageNet, so it needs less data than a network trained from scratch. In this project its validation accuracy and loss were clearly better than those of the custom CNN.

## Future work
- Fine-tune the last layers of MobileNetV2
- Collect more varied images, including difficult cases such as pens or straws near the mouth
- Use Grad-CAM to show which image regions affect a prediction
- Remove near-duplicate images before splitting

## Setup and run
Dependencies:

    pip install -r requirements.txt

**Train in Google Colab:** download the dataset, zip it as `smoker_dataset.zip`, put it in Google Drive (My Drive), open `notebooks/Smoker_vs_NonSmoker_CNN.ipynb`, select a T4 GPU and choose Run all.

**Train locally:**

    python src/train.py smoker_dataset.zip

**Run the app:**

    streamlit run src/app.py

## Project structure
- `assets/`: plots and reports
- `models/`: saved best model and metadata
- `notebooks/`: Colab notebook
- `src/`: training script and Streamlit app

## Limitations
- The model classifies visible image content, not a person's real smoking status.
- Near-identical (not byte-identical) images may appear in different splits.

## Team members
| Name | ID |
|---|---|
| Md Kamrul islam | 243000922E |
| Zannatul Mawa | 243000222E |

## References
1. Ali Khan (2020). Dataset containing smoking and not-smoking images. Mendeley Data. https://doi.org/10.17632/7b52hhzs3r.1
2. Sandler et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.