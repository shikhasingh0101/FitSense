# FitSense — Model Error Analysis

## 1. Introduction

Error analysis is an important part of evaluating a machine-learning model. It helps identify which activity classes are predicted correctly and which activities are confused with one another.

In the FitSense project, three classification models are evaluated:

1. Linear Support Vector Machine (Linear SVM)
2. Radial Basis Function Support Vector Machine (RBF SVM)
3. Neural Network (Multi-Layer Perceptron)

The models classify six human activities using 561 engineered sensor features from the UCI Human Activity Recognition (HAR) dataset.

This analysis focuses on the RBF SVM confusion matrix to investigate the classification errors, particularly between SITTING and STANDING.

## 2. Dataset and Evaluation Setup

The evaluation uses the official UCI HAR training and testing partitions.

| Parameter | Description |
|---|---|
| Total observations | 10,299 |
| Training observations | 7,352 |
| Testing observations | 2,947 |
| Input features | 561 |
| Activity classes | 6 |
| Training participants | 21 |
| Testing participants | 9 different participants |
| Evaluation approach | Official subject-wise train/test split |

The testing participants are different from the training participants. This helps evaluate whether the model can recognise activities for previously unseen participants.

## 3. Overall Model Performance

The following table compares the three evaluated models.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Linear SVM | 96.13% | 96.19% |
| RBF SVM | 95.42% | 95.33% |
| Neural Network (MLP) | 94.23% | 94.23% |

Linear SVM achieved the highest accuracy and macro-F1 score among the three tested configurations.

The RBF SVM was selected for the detailed confusion-matrix analysis because its saved classification results were used to examine individual activity-class errors.

## 4. RBF SVM Confusion Matrix

The confusion matrix evaluates actual activity labels against predicted activity labels.

The rows represent actual activities, and the columns represent predicted activities.

### Confusion Matrix Values

| Actual / Predicted | LAYING | SITTING | STANDING | WALKING | WALKING_DOWNSTAIRS | WALKING_UPSTAIRS |
|---|---:|---:|---:|---:|---:|---:|
| LAYING | 537 | 0 | 0 | 0 | 0 | 0 |
| SITTING | 4 | 438 | 48 | 0 | 0 | 1 |
| STANDING | 0 | 17 | 515 | 0 | 0 | 0 |
| WALKING | 0 | 0 | 0 | 483 | 8 | 5 |
| WALKING_DOWNSTAIRS | 0 | 0 | 0 | 8 | 385 | 27 |
| WALKING_UPSTAIRS | 0 | 0 | 0 | 15 | 2 | 454 |

### Interpretation

- LAYING was classified correctly in all 537 test examples.
- WALKING achieved 483 correct predictions out of 496.
- SITTING achieved 438 correct predictions out of 491.
- STANDING achieved 515 correct predictions out of 532.
- Some confusion occurred between walking upstairs and walking downstairs.
- The largest mutual confusion between two activities occurred between SITTING and STANDING.

## 5. Detailed Sitting vs Standing Error Analysis

SITTING and STANDING are two relatively static activities. Their sensor measurements can have similar characteristics because both may involve limited movement during a sensor window.

### Confusion between the two activities

| Actual Activity | Predicted SITTING | Predicted STANDING |
|---|---:|---:|
| SITTING | 438 | 48 |
| STANDING | 17 | 515 |

The model produced the following errors:

- 48 actual SITTING windows were incorrectly classified as STANDING.
- 17 actual STANDING windows were incorrectly classified as SITTING.
- Total mutual confusion was 65 windows.

The model confused SITTING as STANDING more frequently than the reverse.

### Class-wise Performance

| Metric | SITTING | STANDING |
|---|---:|---:|
| Precision | 96.26% | 91.47% |
| Recall | 89.21% | 96.80% |
| F1-score | 92.60% | 94.06% |
| Support | 491 | 532 |

### Interpretation of Results

**SITTING:**

The recall of SITTING is 89.21%. This means that the model correctly identified approximately 89 out of every 100 actual sitting windows.

Its precision is 96.26%, indicating that most windows predicted as sitting were actually sitting.

**STANDING:**

The recall of STANDING is 96.80%. The model correctly identified approximately 97 out of every 100 actual standing windows.

Its precision is 91.47%.

The lower sitting recall indicates that SITTING is more difficult for this model to recognise reliably than STANDING.

## 6. Possible Reasons for Classification Errors

The following factors may contribute to confusion between SITTING and STANDING:

### 6.1 Similar Sensor Patterns

Both activities can involve relatively little movement. Their acceleration and gyroscope measurements may therefore have similar characteristics.

### 6.2 Smartphone Orientation

The orientation and placement of a smartphone can affect sensor measurements. Different placements may produce different patterns even when a person performs the same activity.

### 6.3 Individual Posture Differences

People may sit or stand in different ways. Differences in body posture can influence the sensor measurements.

### 6.4 Activity Transitions

A sensor window may contain part of a transition between sitting and standing. Such windows may contain movement patterns that are less representative of either activity.

### 6.5 Feature Overlap

Some of the 561 engineered features may have similar values for sitting and standing observations. This can make the two classes harder to separate.

These are possible explanations based on the nature of the activities and sensor data. The confusion matrix identifies the errors but does not independently establish their exact causes.

## 7. Proposed Improvements

The following improvements could be explored in future versions of FitSense.

| Improvement | Expected benefit |
|---|---|
| Study orientation-sensitive accelerometer features | Help distinguish sitting from standing posture |
| Add temporal and posture-related features | Capture differences across consecutive sensor windows |
| Collect more participant examples | Improve generalisation across different people |
| Investigate class weighting | Give additional importance to difficult classes |
| Tune model hyperparameters | Explore alternative classification boundaries |
| Examine misclassified windows | Identify recurring patterns behind incorrect predictions |
| Validate using subject-wise cross-validation | Check whether improvements generalise to unseen participants |

These improvements are proposed future work. They are not claimed to be implemented in the current version.

## 8. Limitations of the Error Analysis

1. The analysis uses the prepared UCI HAR dataset rather than newly collected live fitness-band data.
2. The model receives 561 engineered features instead of raw sensor readings.
3. The analysis identifies patterns in classification errors but does not prove the exact physical cause of each error.
4. Results may vary with different participants, device placements and data collection conditions.
5. The reported inference time represents local model-level measurement, not end-to-end wearable-device response time.

## 9. Conclusion

The RBF SVM achieved 95.42% accuracy and a 95.33% macro-F1 score on the official test partition.

The confusion matrix shows that the model performs particularly well on LAYING and STANDING, while SITTING has a comparatively lower recall of 89.21%.

A total of 65 mutual classification errors occurred between SITTING and STANDING. This demonstrates that similar low-movement activities can be difficult to distinguish using sensor-derived features.

The analysis also shows why evaluating a model using accuracy alone is insufficient. Confusion matrices, precision, recall and F1-scores provide a more detailed understanding of model performance.

Future improvements could focus on orientation-sensitive features, additional posture information, more diverse participant data and further model evaluation.

Overall, this analysis identifies the main classification weakness in FitSense and provides practical directions for improving human activity recognition.