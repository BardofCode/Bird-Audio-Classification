# Bird Song Classifier using Machine Learning

An **end-to-end machine learning pipeline for bird species
classification from audio recordings**.

This project processes raw bird song recordings, extracts meaningful
acoustic features, and trains multiple machine learning and deep
learning models to classify bird species.

The repository demonstrates a complete machine learning workflow
including preprocessing, feature extraction, model training, and
inference.

------------------------------------------------------------------------

# Project Overview

Bird songs contain unique acoustic patterns that can be used to identify
species.

This project builds a classification system that:

1.  Processes raw bird audio recordings
2.  Extracts acoustic features from the audio
3.  Trains multiple machine learning and deep learning models
4.  Predicts bird species from unseen audio clips

The project compares traditional machine learning algorithms with deep
learning architectures to analyze performance differences.

------------------------------------------------------------------------

# Key Features

-   Complete machine learning pipeline
-   Audio preprocessing and cleaning
-   Feature extraction using MFCC and spectrograms
-   Data augmentation for improved model robustness

Models implemented:

-   Random Forest
-   XGBoost
-   Support Vector Machine
-   Logistic Regression
-   Feed Forward Neural Network
-   1D CNN
-   2D CNN
-   LSTM
-   GRU

Additional features:

-   Audio segmentation (3s / 5s / 8s windows)
-   Model evaluation and comparison
-   Inference pipeline for predictions

------------------------------------------------------------------------

# Project Pipeline

Raw Audio Dataset → Audio Preprocessing → Data Cleaning → Feature
Extraction (MFCC, Spectrograms) → Exploratory Data Analysis → Data
Augmentation → Model Training (ML + Deep Learning) → Model Evaluation →
Inference Pipeline

------------------------------------------------------------------------

# Project Structure

Bird-Song-Classifier

0.dataset\
- csv_raw\
- csv_train_test_split\
- csv_train_test_clean\
- csv_train_val\
- audio\
- audio_train_npy\
- audio_test_npy\
- audio_train_val_features_pkl

1.preprocessing\
- preprocessing notebooks\
- data cleaning notebooks\
- feature extraction notebooks

2.EDA\
- exploratory data analysis\
- audio feature visualization\
- augmentation experiments

3.model_prep\
- train validation split\
- helper classes\
- framed audio extraction\
- feature + label generation

4.training\
- random forest models\
- xgboost models\
- svm models\
- logistic regression\
- feedforward neural networks\
- cnn models\
- lstm models\
- gru models

5.inference\
- data preparation\
- cnn inference\
- gru inference

------------------------------------------------------------------------

# Audio Feature Extraction

The system extracts several acoustic features commonly used in audio
classification.

Features include:

-   MFCC (Mel-Frequency Cepstral Coefficients)
-   Mel Spectrogram
-   Chroma Features
-   Spectral Centroid
-   Spectral Bandwidth
-   Zero Crossing Rate

These features capture both frequency and temporal characteristics of
bird vocalizations.

------------------------------------------------------------------------

# Data Augmentation

To improve model generalization, the following augmentation techniques
are applied:

-   Time stretching
-   Pitch shifting
-   Noise injection
-   Time shifting
-   Random cropping

These techniques simulate real-world recording conditions and increase
dataset diversity.

------------------------------------------------------------------------

# Models Implemented

Classical Machine Learning:

-   Random Forest
-   XGBoost
-   Support Vector Machine
-   Logistic Regression

Deep Learning Models:

-   Feed Forward Neural Network
-   1D CNN
-   2D CNN
-   LSTM
-   GRU

These models allow comparison between feature-based machine learning
approaches and deep learning architectures.

------------------------------------------------------------------------

# Technologies Used

-   Python
-   NumPy
-   Pandas
-   Librosa
-   Scikit-learn
-   XGBoost
-   TensorFlow / Keras
-   Jupyter Notebook
-   Matplotlib
-   Seaborn

------------------------------------------------------------------------

# Future Improvements

Possible improvements include:

-   Using transformer-based audio models
-   Integrating pretrained audio embeddings
-   Creating a real-time prediction API
-   Deploying the model as a web application
-   Adding experiment tracking tools (MLflow / Weights & Biases)

------------------------------------------------------------------------

# How to Run

Clone the repository

git clone https://github.com/yourusername/bird-song-classifier.git

cd bird-song-classifier

Install dependencies

pip install -r requirements.txt

Run notebooks in this order:

1.preprocessing\
2.EDA\
3.model_prep\
4.training\
5.inference

------------------------------------------------------------------------

# Applications

Bird sound classification systems can be used in:

-   Wildlife monitoring
-   Biodiversity research
-   Environmental conservation
-   Automated ecological surveys
-   Smart environmental sensing systems

------------------------------------------------------------------------

# License

This project is open-source and available under the MIT License.

------------------------------------------------------------------------

# Author

Debargha Paul

Machine Learning • Data Science • Audio AI
