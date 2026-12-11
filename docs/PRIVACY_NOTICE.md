# FitSense — Privacy Notice

**Project:** Fitness Band Activity Recognition  
**Dataset:** UCI Human Activity Recognition Using Smartphones

## 1. What data is used?

FitSense uses motion-related information collected through smartphone sensors, mainly:

- **Accelerometer:** Measures acceleration and movement along three axes.
- **Gyroscope:** Measures rotational movement around three axes.

The UCI HAR dataset used in this project contains 561 engineered features calculated from sensor readings. These features are used to recognise activities such as walking, walking upstairs, walking downstairs, sitting, standing and lying down.

This academic prototype uses the prepared dataset and feature-vector CSV files. It does not directly collect live sensor data from a person's phone or fitness band.

## 2. Why is the data used?

The data is used only to study and demonstrate human activity recognition through machine learning. The system predicts an activity category from a sensor-feature window.

The project is intended for academic learning and demonstration. It is not a medical diagnostic system and should not be used to make medical, employment, insurance or other high-impact decisions.

## 3. Consent and user choice

In a real fitness application, users should receive a clear explanation before sensor data is collected. The application should request permission before accessing motion sensors and explain why the data is needed.

Users should be able to refuse optional data collection and withdraw consent where consent is the legal basis for processing. Refusing should not result in unfair treatment.

## 4. Data minimisation and purpose limitation

Only the information necessary for activity recognition should be collected. The application should avoid collecting unrelated information such as contacts, messages, location history or personal communications.

Sensor data collected for fitness activity recognition should not be reused for unrelated purposes without an appropriate legal basis and clear information for users.

## 5. Storage and security

A real deployment should protect sensor data and prediction records using appropriate security measures, such as access controls, encryption, secure transmission and restricted staff access.

Data should not be kept longer than necessary. A retention period should be defined, and data should be securely deleted when it is no longer required.

## 6. Sharing and surveillance risks

Continuous activity data can reveal a person's daily routine, sleep-related behaviour, movement patterns and periods of inactivity.

- **Insurance companies:** An insurer might attempt to use activity patterns to change premiums, assess eligibility or make decisions about a customer. Such use could create unfair discrimination or penalise people whose activity is affected by disability, illness, age or working conditions.
- **Employers:** An employer might use activity data to monitor workers, infer productivity or judge breaks and movement. This could create workplace surveillance and pressure employees to share personal information.

FitSense should not share individual activity records with insurers, employers or other third parties for these purposes.

## 7. User rights and transparency

Where applicable under data-protection law, including the GDPR, individuals may have rights to access their personal data, correct inaccurate information, request deletion, restrict or object to certain processing, and withdraw consent.

Organisations deploying a real system should provide a contact point for privacy questions and explain how users can exercise their rights. The exact rights available depend on the applicable law and legal basis for processing.

## 8. Important limitation

FitSense is an academic prototype using the UCI HAR dataset. It does not currently operate as a live fitness-band monitoring service or collect personal sensor data from users. This notice describes the privacy safeguards that should be followed if a real-world version is developed.

**Our commitment:** Activity data should be collected transparently, used only for a clearly explained purpose, protected against unauthorised access and never used to unfairly monitor or discriminate against people.