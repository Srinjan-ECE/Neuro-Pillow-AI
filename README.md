# AI Stroke Detection Pillow

AI Stroke Detection Pillow is an intelligent healthcare monitoring system designed to detect potential stroke symptoms during sleep through continuous physiological monitoring, machine learning, and IoT-based communication. The system aims to provide early warnings and real-time emergency alerts, enabling faster medical intervention and improving patient outcomes.

---

## Overview

Stroke is one of the leading causes of death and disability worldwide. A significant number of stroke incidents occur during sleep or when patients are alone, resulting in delayed medical assistance.

This project proposes a smart pillow embedded with sensors capable of monitoring vital physiological parameters and identifying abnormal patterns associated with stroke risk. Upon detecting potential warning signs, the system can notify caregivers and emergency contacts through connected devices and cloud services.

---

## Objectives

- Continuously monitor physiological parameters during sleep.
- Detect abnormal health patterns using machine learning algorithms.
- Provide early warnings for possible stroke events.
- Enable real-time caregiver notifications.
- Support remote patient monitoring through IoT integration.
- Develop an affordable and scalable healthcare solution.

---

## Key Features

- Heart Rate Monitoring
- Blood Oxygen (SpO₂) Monitoring
- Head Movement Detection
- Posture Change Detection
- Physiological Data Analysis
- AI-Based Stroke Risk Assessment
- Real-Time Alert Generation
- Cloud Connectivity
- Mobile Application Support
- Emergency Notification System

---

## System Architecture

```text
Physiological Sensors
        │
        ▼
      ESP32
        │
        ▼
 AI Processing Layer
        │
 ┌──────┴──────┐
 ▼             ▼
Cloud       Mobile App
Server      Dashboard
 │
 ▼
Emergency Alert System
```

---

## Hardware Components

| Component | Purpose |
|------------|----------|
| ESP32 | Main Processing Unit |
| MAX30102 | Heart Rate and SpO₂ Monitoring |
| MPU6050 | Motion and Head Movement Detection |
| Pressure Sensors | Pressure Variation Monitoring |
| Temperature Sensor | Temperature Measurement |
| Buzzer | Local Emergency Alert |
| Rechargeable Battery | Portable Power Source |

---

## Software Stack

### Embedded Systems
- Arduino IDE
- ESP32 Firmware

### Machine Learning
- Python
- Scikit-Learn
- XGBoost
- TensorFlow Lite

### Cloud Services
- Firebase
- AWS IoT
- MongoDB

### Mobile Application
- React Native

---

## Machine Learning Pipeline

The system uses anomaly detection and classification techniques to identify physiological patterns associated with elevated stroke risk.

### Monitored Parameters

- Heart Rate
- Blood Oxygen Saturation (SpO₂)
- Head Movement
- Motion Irregularities
- Temperature Changes
- Stress Indicators
- Sensor Fusion Data

### Models

- Random Forest
- Gradient Boosting
- XGBoost
- Ensemble Learning Techniques

---

## Repository Structure

```text
AI-Stroke-Detection-Pillow
│
├── README.md
├── LICENSE
├── .gitignore
│
├── docs/
│   ├── Project_Report.pdf
│   ├── Architecture_Diagram.png
│   ├── Circuit_Diagram.png
│
├── hardware/
│   ├── ESP32_Circuit/
│   ├── Sensor_Connections/
│   └── Fritzing_Files/
│
├── firmware/
│   ├── esp32_code/
│   └── sensor_reading/
│
├── ai-model/
│   ├── train_stroke_model.py
│   ├── datasets/
│   ├── trained_models/
│   └── notebooks/
│
├── mobile-app/
│   ├── frontend/
│   └── backend/
│
└── assets/
    ├── images/
    └── presentations/
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/AI-Stroke-Detection-Pillow.git
cd AI-Stroke-Detection-Pillow
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Training Pipeline

```bash
python train_stroke_model.py
```

---

## Workflow

1. Sensors collect physiological data from the user.
2. ESP32 processes and transmits sensor readings.
3. Data is analyzed using machine learning models.
4. The system evaluates stroke risk indicators.
5. Abnormal events trigger alerts and notifications.
6. Caregivers and emergency contacts receive alerts.
7. Data is stored for monitoring and analysis.

---

## Applications

- Hospitals
- Home Healthcare Monitoring
- Elderly Care Facilities
- Rehabilitation Centers
- Remote Patient Monitoring
- Healthcare Research

---

## Project Status

- Research and System Design Completed
- Hardware Architecture Designed
- Machine Learning Pipeline Developed
- Prototype Development in Progress
- Sensor Integration in Progress
- Mobile Application Development in Progress

---

## Future Scope

- EEG Sensor Integration
- Advanced Predictive Analytics
- Clinical Validation Studies
- Smart Hospital Integration
- Enhanced Remote Monitoring
- Automated Emergency Service Connectivity

---

## Team

### Project Lead

**Srinjan Deb**
- Project Management
- Research and Documentation
- System Architecture
- Machine Learning Development

### Team Members

**Mr. Sounak Ghosh**
- Embedded Systems Development
- Hardware Integration

**Miss Sohini Bandopadhyay**
- Mobile Application Development
- Cloud and Backend Integration

---

## Contribution Guidelines

1. Fork the repository.
2. Create a feature branch.
3. Commit changes with clear messages.
4. Submit a pull request for review.

---

## License

This project is currently under active research and development. Licensing terms will be finalized based on future development and intellectual property considerations.

---

## Disclaimer

This project is intended for research, educational, and prototype development purposes only. It is not a certified medical device and should not be used as a substitute for professional medical diagnosis or treatment.

---

## Contact

For project discussions, collaborations, or research inquiries, please contact the project team through GitHub Issues or repository discussions.

© 2026 Srinjan Deb and Contributors. All rights reserved.
