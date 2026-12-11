# Sensor Data Sources and Feature Engineering

## 1. Sensor data sources

Human activity recognition uses motion measurements collected from sensors. The UCI Human Activity Recognition (HAR) dataset uses two main sensor types:

### Accelerometer

An accelerometer measures acceleration along three perpendicular axes:

- X-axis: movement in one direction.
- Y-axis: movement in a second direction.
- Z-axis: movement in a third direction.

It captures changes associated with body movement, posture and gravity.

### Gyroscope

A gyroscope measures angular velocity around three axes. It helps identify rotational movement and changes in body or device orientation.

Combining accelerometer and gyroscope measurements provides information about both linear movement and rotation.

## 2. From sensor readings to feature vectors

The UCI HAR data-processing workflow can be understood as:

1. **Sensor recording:** Motion signals are recorded using a smartphone's accelerometer and gyroscope.
2. **Signal preprocessing:** Sensor signals are separated into relevant components and prepared for analysis.
3. **Window segmentation:** The continuous signal is divided into fixed-size windows of 128 readings, with 50% overlap between consecutive windows.
4. **Feature extraction:** Time-domain and frequency-domain characteristics are calculated from the windowed signals.
5. **Feature representation:** The extracted measurements are combined into a 561-dimensional feature vector.
6. **Activity classification:** A machine-learning model uses the feature vector to predict the activity.

The dataset provides the engineered 561 features. This project uses those prepared features rather than independently implementing the complete raw-sensor signal-processing pipeline.

## 3. Dataset characteristics

| Characteristic | Description |
|---|---|
| Dataset | UCI Human Activity Recognition Using Smartphones |
| Total observations | 10,299 |
| Input features | 561 |
| Training observations | 7,352 |
| Testing observations | 2,947 |
| Training participants | 21 |
| Testing participants | 9 different participants |
| Window size | 128 readings |
| Window overlap | 50% |
| Activity classes | 6 |

## 4. Activity classes

The dataset contains six labels:

1. WALKING
2. WALKING_UPSTAIRS
3. WALKING_DOWNSTAIRS
4. SITTING
5. STANDING
6. LAYING

The case-study description mentions five broad activity categories, but the UCI HAR dataset represents upstairs and downstairs walking as two separate classes. Therefore, the implementation evaluates all six dataset labels.

## 5. Why windowing is useful

A single sensor reading does not provide enough information to reliably identify an activity. A window contains a sequence of readings, allowing the system to analyse movement patterns over a short period.

The 50% overlap allows consecutive windows to share some readings. This can provide a more continuous representation of activity transitions.

## 6. Why 561 features are used

The engineered features summarise different characteristics of the sensor signals. These can include statistical measurements and frequency-related characteristics.

Using these features allows classical machine-learning algorithms to learn activity patterns without processing every raw sensor reading directly.

## 7. Project limitation

FitSense currently accepts a prepared feature vector containing 561 values for prediction. It does not directly connect to a live smartphone or fitness band, perform real-time sensor recording, or independently extract all 561 features from raw sensor streams.

A future version could add a sensor-data collection module and implement the preprocessing and feature-extraction pipeline before passing data to the trained classifier.


# Integration of Academic Subjects

The FitSense project integrates concepts from Foundations of AI, ML and Data Science and Machine Learning and Model Building.

## 1. Foundations of AI, ML and Data Science

This subject is reflected in:

- Understanding accelerometer and gyroscope sensor data.
- Explaining how sensor readings are converted into windowed feature representations.
- Exploring the UCI HAR dataset and its six activity classes.
- Performing exploratory data analysis and visualisation.
- Studying feature distributions and relationships.
- Applying PCA for dimensionality reduction.
- Discussing consent, data minimisation, privacy and surveillance risks.

## 2. Machine Learning and Model Building

This subject is reflected in:

- Preparing training and testing data.
- Applying feature standardisation.
- Implementing Linear SVM and RBF SVM classifiers.
- Developing a feedforward neural network using MLPClassifier.
- Training and comparing machine-learning models.
- Evaluating models using accuracy, macro-F1 and confusion matrices.
- Measuring local model inference time.
- Investigating sitting-versus-standing classification errors.
- Saving trained models and using them for sample predictions.

## 3. Integration outcome

The project follows a complete machine-learning workflow, beginning with understanding sensor-derived data and ending with activity prediction and evaluation.

It combines data exploration, dimensionality reduction, model development, error analysis, application development and privacy considerations in one practical academic project.