# FitSense — Privacy Notice

**Project:** Fitness Band Activity Recognition  
**Dataset:** UCI Human Activity Recognition Using Smartphones  
**Project Type:** Academic Machine Learning Prototype

---

## 1. What Data Is Used?

FitSense uses motion-related information collected through smartphone sensors, mainly:

- **Accelerometer:** Measures acceleration and movement along three axes (X, Y and Z).
- **Gyroscope:** Measures rotational movement around three axes.

The UCI Human Activity Recognition (HAR) dataset used in this project contains 561 engineered features calculated from smartphone sensor readings. These features are used to recognise six physical activities:

- Walking
- Walking upstairs
- Walking downstairs
- Sitting
- Standing
- Laying

This academic prototype uses the prepared UCI HAR dataset and feature-vector CSV files. It does not directly collect live sensor data from a person's smartphone or fitness band.

## 2. Why Is the Data Used?

The data is used for academic learning, experimentation and demonstration of Human Activity Recognition using machine learning.

The system processes a sensor-feature window and predicts an activity category. It demonstrates data preprocessing, dimensionality reduction, model training, evaluation and activity prediction.

The project is intended for educational and demonstration purposes only. It is not a medical diagnostic system and should not be used to make medical, employment, insurance or other high-impact decisions.

### 2.1 Prediction Accuracy and Automated Decisions

Machine learning predictions may contain errors. FitSense may occasionally classify an activity incorrectly, particularly when different activities produce similar sensor patterns, such as sitting and standing.

Predictions should be treated as estimates rather than confirmed facts about an individual's behaviour or health.

They should not be used as the sole basis for decisions that significantly affect an individual.

## 3. Consent and User Choice

In a real-world fitness application, users should receive a clear explanation before any personal sensor data is collected.

The application should:

- Request appropriate permission before accessing motion sensors.
- Explain what information is collected and why it is needed.
- Provide meaningful choices about optional data collection.
- Allow users to withdraw consent where consent is the legal basis for processing.
- Avoid unfair treatment of individuals who refuse optional data collection.

Consent should be informed, freely given and specific to the relevant processing activity.

**Current prototype:** FitSense uses an existing academic dataset and sample feature files. It does not request sensor permissions or collect live personal sensor data from users.

## 4. Data Minimisation and Purpose Limitation

Only the information necessary for activity recognition should be collected and processed.

A real-world implementation should avoid collecting unrelated personal information, such as:

- Contacts
- Messages
- Personal communications
- Location history
- Other information unrelated to activity recognition

Sensor data collected for fitness activity recognition should not be reused for unrelated purposes without an appropriate legal basis and clear information for users.

The purpose of data processing should be clearly communicated and limited to the purpose for which the information was collected.

## 5. Storage, Security and Data Retention

A real-world deployment should protect sensor data and prediction records using appropriate security measures, including:

- Access controls to prevent unauthorised access.
- Encryption of sensitive information where appropriate.
- Secure data transmission.
- Restricted access for authorised personnel.
- Regular security reviews and appropriate safeguards.

Personal data should not be stored longer than necessary. A suitable retention period should be established, and information should be securely deleted when it is no longer required.

The security measures described in this notice are recommended safeguards for a future real-world deployment. They should not be interpreted as a claim that every measure is currently implemented in this academic prototype.

## 6. Data Sharing and Surveillance Risks

Continuous activity data can reveal information about a person's daily routine, sleep-related behaviour, movement patterns and periods of inactivity.

Misuse of this information may create privacy, surveillance and discrimination risks.

### 6.1 Insurance Companies

An insurance company might attempt to use activity patterns to:

- Change insurance premiums.
- Assess customer eligibility.
- Create behavioural profiles.
- Make decisions about customers based on activity levels.

Such practices could unfairly disadvantage individuals whose activity is affected by disability, illness, age, occupation or working conditions.

### 6.2 Employers

An employer might use activity data to:

- Monitor employees' movement patterns.
- Infer productivity from physical activity.
- Monitor breaks or periods of inactivity.
- Create behavioural profiles of employees.

Such practices could result in workplace surveillance and pressure employees to share personal information.

### 6.3 FitSense Data-Sharing Commitment

FitSense is an academic prototype and does not operate a service that shares users' live activity records with insurers or employers.

A future deployment should not share individual activity records with insurers, employers or other third parties for profiling, surveillance or discriminatory purposes without an appropriate legal basis, transparency and safeguards.

## 7. User Rights and Transparency

Where applicable under data-protection laws, including the General Data Protection Regulation (GDPR), individuals may have rights concerning their personal data.

Depending on the applicable law and legal basis for processing, these rights may include:

- **Right to access:** Request access to personal data.
- **Right to rectification:** Request correction of inaccurate information.
- **Right to erasure:** Request deletion of personal data in applicable circumstances.
- **Right to restriction:** Request restriction of certain processing activities.
- **Right to object:** Object to certain types of data processing.
- **Right to data portability:** Receive or transfer certain personal data in a structured format.
- **Right to withdraw consent:** Withdraw consent where consent is the legal basis for processing.

Organisations deploying a real-world system should provide clear privacy information, publish an appropriate contact point and explain how individuals can exercise their rights.

The exact rights available depend on the applicable law, circumstances and legal basis for processing. Discussing GDPR principles in this project does not mean that the prototype has been legally certified or independently verified as GDPR-compliant.

For this academic prototype, no separate user-data collection or privacy-support service is provided. A real-world deployment should publish a responsible contact point for privacy-related questions and requests.

## 8. Important Limitations

FitSense is an academic Human Activity Recognition prototype using the UCI HAR dataset.

The current implementation:

- Uses prepared observations containing 561 engineered features.
- Demonstrates activity classification using machine learning models.
- Includes dimensionality reduction using Principal Component Analysis.
- Provides an interactive Streamlit application for visualisation and sample CSV-based prediction.
- Does not directly collect live sensor data from a smartphone or fitness band.
- Does not implement a complete raw-sensor-to-feature extraction pipeline.
- Does not provide medical diagnosis or treatment recommendations.

The application should therefore be understood as an educational demonstration rather than a production-ready fitness monitoring service.

## 9. Privacy and Ethical Commitment

FitSense recognises that activity and sensor information can reveal personal behavioural patterns.

Any future real-world implementation should follow responsible data-handling practices, including transparency, appropriate consent, purpose limitation, data minimisation, security and respect for individual rights.

Activity data should be collected transparently, used only for a clearly explained purpose, protected against unauthorised access and never used to unfairly monitor, profile or discriminate against people.

---

**Document:** Privacy Notice  
**Project:** FitSense — Fitness Band Activity Recognition  
**Dataset:** UCI Human Activity Recognition Using Smartphones  
**Purpose:** Academic submission and project documentation