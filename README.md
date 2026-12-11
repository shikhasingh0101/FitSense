# FitSense — Human Activity Recognition

## Project Overview

FitSense is a machine-learning project that recognises human physical activities using sensor-derived features from the UCI Human Activity Recognition Using Smartphones dataset.

The project uses 561 engineered features to classify six activities: walking, walking upstairs, walking downstairs, sitting, standing and lying down.

## Main Features

- Dataset exploration and visualisation.
- PCA-based dimensionality reduction.
- Subject-wise cross-validation for PCA component selection.
- Linear SVM, RBF SVM and MLP model comparison.
- Accuracy, macro-F1 and inference-time evaluation.
- Confusion matrix and sitting-versus-standing error analysis.
- Sample activity prediction through a Streamlit application.
- Privacy and GDPR considerations.

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Jupyter Notebook
- Pytest

## Dataset

The project uses the UCI Human Activity Recognition Using Smartphones dataset.

The dataset contains 10,299 observations, 561 engineered features and six activity classes.

The official training and testing partitions are retained to evaluate performance on participants not used for training.

The dataset is prepared locally by the project and is not included in the submission ZIP.

## Model Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Linear SVM | 96.13% | 96.19% |
| RBF SVM | 95.42% | 95.33% |
| Neural Network (MLP) | 94.23% | 94.23% |

Linear SVM achieved the strongest overall results among the evaluated configurations.

## PCA Results

The PCA experiment selected 400 components from the original 561 features based on subject-wise cross-validation among the tested candidates.

- Mean cross-validation accuracy: 93.35%
- Cross-validation standard deviation: 3.69 percentage points
- Final official test accuracy: 96.03%
- Feature reduction: 28.70%

The PCA experiment is separate from the three-model comparison on the original 561 features.

## Running the Application

Create and activate a virtual environment, install dependencies and launch Streamlit:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

If the virtual environment already exists, activate it instead of creating it again.

## Running Tests

```bash
python -m py_compile app.py src/*.py
python -m pytest -v
```

## Prediction Input

The prediction page accepts a CSV containing 561 engineered feature values. It does not currently accept raw live sensor readings.

## Project Limitations

- The application uses a prepared UCI HAR dataset.
- Live wearable or smartphone sensor integration is not implemented.
- The project is an academic demonstration, not a medical diagnostic product.
- The reported inference time is a local model-level measurement.

## Documentation

See the `docs/` folder for methodology, privacy considerations and activity-classification error analysis.