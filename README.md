# ChromoPredict Pipeline: From Molecule Names to Color Prediction

**Author:** Tejas Kulkarni, Syed Ali  
**Date:** February 23, 2025

## Abstract

This document presents a comprehensive overview of the ChromoPredict challenge pipeline. Our objective is to predict the color class of dye molecules based solely on their names. The pipeline integrates cheminformatics tools to generate molecular structure images and leverages a convolutional neural network (CNN) for classification. Detailed discussions cover data organization, model architecture, training procedures, and evaluation metrics, highlighting the synergy between chemical informatics and deep learning.

## 1. Pipeline Overview

The ChromoPredict pipeline is designed to convert textual molecular names into chemical structure images and subsequently classify these images into one of six color categories (violet, blue, green, yellow, orange, and red). The process is divided into two main parts:

### Image Generation & Data Organization:
- **Cheminformatics Processing**: Using libraries such as PubChemPy and RDKit, molecular names are converted into SMILES strings, which are then used to generate chemical structure images.
- **Data Structuring**: Generated images are organized into folders based on their associated color labels. This hierarchical structure facilitates easy loading and processing of image data.

### Deep Learning Model:
- **Data Preprocessing**: The images are normalized using an ImageDataGenerator, ensuring that pixel values are scaled to the range [0,1].
- **Model Training**: A convolutional neural network (CNN) is built to extract visual features from the images and classify them into the correct color class. Special care is taken to compute class weights to address any imbalances in the dataset.

## 2. Model Architecture

The CNN is the core component of our pipeline. It is designed to capture the intricate patterns in chemical structure images that are indicative of the underlying chromophore characteristics. The following layers are used in the network:

### Model Layers Summary

```python
InputLayer(input_shape=(256, 256, 3)),
Conv2D(64, (3,3), activation='relu', padding='same'),
Conv2D(32, (3,3), activation='relu', padding='same'),
Flatten(),
Dense(128, activation='relu', kernel_initializer='he_normal'),
Dropout(0.2),
Dense(64, activation='relu', kernel_initializer='he_normal'),
Dropout(0.2),
Dense(32, activation='relu', kernel_initializer='he_normal'),
Dropout(0.2),
Dense(6, activation='softmax', kernel_initializer='he_normal')
```

### Key Architectural Choices:

- **Convolutional Layers**: Two convolutional layers with 64 and 32 filters respectively help capture both low- and mid-level visual features. The use of ReLU activation enhances non-linearity.
- **Flattening and Dense Layers**: After feature extraction, the data is flattened and passed through dense layers, allowing the network to learn complex relationships between features.
- **Dropout Regularization**: Dropout layers with a rate of 20% are used to mitigate overfitting, ensuring that the model generalizes well on unseen data.
- **Output Layer**: A softmax activation function in the final layer produces probability distributions over the six color classes.

## 3. Training, Evaluation, and Discussion

### 3.1 Data Loading and Preprocessing

Images are organized into directories by color label. TensorFlow's ImageDataGenerator is employed to rescale image pixel values. A portion of the training data is set aside for validation, and class weights are calculated to adjust for class imbalances. This structured approach ensures that the model receives consistent and normalized input during training.

### 3.2 Training Strategy

The model is compiled using the Adam optimizer with a learning rate of 1 × 10⁻⁴, and the loss function used is sparse categorical cross-entropy, suitable for multi-class classification problems. Training is conducted over several epochs with a small batch size, ensuring careful updates and convergence. The pipeline also includes support for TPU acceleration if available.

### 3.3 Evaluation and Performance

Post-training, the model's performance is evaluated on a separate test dataset. Predictions are converted from numerical labels to the corresponding color names via a mapping dictionary. This end-to-end process—from molecular name to image to color prediction—demonstrates the effectiveness of combining cheminformatics with deep learning.

### 3.4 Discussion

The integration of RDKit and PubChemPy allows for automated generation of molecular structure images, which serve as a rich source of visual features. The CNN effectively learns to identify patterns that correlate with specific chromophore-induced color properties. Although the model is relatively compact, the careful design of the network layers and the use of dropout for regularization are critical in achieving robust performance. Future improvements could explore more advanced architectures or incorporate additional chemical descriptors extracted from the molecular names.

## 4. Conclusion

The ChromoPredict pipeline represents a novel approach to predict dye molecule color classes using their names. By converting textual information into visual data through cheminformatics techniques, and then applying a CNN for classification, the pipeline bridges two distinct domains—chemistry and deep learning. This document has detailed the methodology, model architecture, training strategy, and evaluation processes, providing a comprehensive overview of the project.

Future work may focus on enhancing feature extraction and exploring more complex network architectures to further improve prediction accuracy.

## Dependencies

```bash
pip install tensorflow
pip install rdkit
pip install pubchempy
pip install numpy
pip install pandas
pip install matplotlib
```

## Usage

```python
# Example usage
from chromopredict import ChromoPredict

# Initialize the pipeline
predictor = ChromoPredict()

# Predict color from molecular name
color = predictor.predict("methyl orange")
print(f"Predicted color: {color}")
```

## License

This project is licensed under the MIT License.


---
