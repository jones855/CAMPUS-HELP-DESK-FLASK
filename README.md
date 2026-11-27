# Babcrew – Campus Help Desk Sorter

An intelligent campus complaint management system built with Python, Flask, and Machine Learning. Babcrew helps students submit complaints and automatically classifies them into the appropriate categories and departments.

## About the Project

Babcrew is designed to make complaint management easier within a university environment.

Instead of students having to figure out which department should handle their complaints, the system uses a machine learning model to analyse the complaint, predict its category, and recommend the responsible department.

The goal is to make complaint submission and routing faster, easier, and more organised.

## Features

- **Automatic Complaint Classification:** Uses machine learning to identify the category of a complaint.
- **Department Recommendation:** Automatically suggests the appropriate department.
- **Priority Assignment:** Assigns complaint priorities based on keywords and urgency indicators.
- **Ticket Management:** Stores submitted complaints in an SQLite database.
- **Ticket Tracking:** Supports checking complaints and updating their status.
- **Input Validation:** Requests more information when a complaint is too vague.
- **REST API:** Provides endpoints for complaint classification and ticket management.

## Complaint Categories

The system currently supports seven categories:

| Category | Assigned Department |
|---|---|
| IT and Network Support | IT Support |
| Student Portal Issues | IT Support |
| Finance and Payment Issues | Finance Office |
| Hostel and Maintenance Issues | Accommodation / Maintenance |
| Electricity and Utilities | Works and Utilities |
| Health and Medical Services | Campus Health Centre |
| Other Complaints | Student Affairs |

## Technologies Used

- **Python** – Main programming language.
- **Flask** – Backend web framework.
- **Scikit-learn** – Machine learning and classification.
- **TF-IDF Vectorizer** – Converts complaint text into numerical features.
- **Linear Support Vector Machine (LinearSVC)** – Classifies complaints.
- **Pandas** – Dataset preparation and processing.
- **SQLite** – Stores complaint tickets.
- **HTML, CSS and JavaScript** – Frontend interface.
- **Joblib** – Saves and loads the trained machine learning model.

## Machine Learning Approach

Babcrew uses Natural Language Processing (NLP) to understand complaint descriptions.

The classification process follows these steps:

1. Collect complaint descriptions and their categories.
2. Clean and prepare the dataset.
3. Convert text into numerical features using TF-IDF.
4. Train and evaluate different machine learning algorithms.
5. Select the best-performing model.
6. Save the trained model using Joblib.
7. Use the model to classify new complaints.

Three algorithms were evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (LinearSVC)

LinearSVC achieved the best test accuracy of **86.67%** during the current experiment.

*Note: This result comes from a test set of 30 complaints and does not guarantee the same accuracy on new, real-world complaints.*

## Project Structure

```text
CAMPUS-HELP-DESK-FLASK/
│
├── app.py
├── data/
│   ├── complaints.csv
│   └── tickets.db
│
├── models/
│   └── ticket_classifier.joblib
│
├── src/
│   └── train_model.py
│
├── templates/
│   └── index.html
│
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate into the Project

```bash
cd CAMPUS-HELP-DESK-FLASK
```

### 3. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 4. Activate the Virtual Environment

For macOS and Linux:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install flask flask-cors pandas numpy scikit-learn joblib
```

### 6. Train the Machine Learning Model

```bash
python src/train_model.py
```

This generates the trained model inside the `models` directory.

### 7. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Loads the application |
| GET | `/api/health` | Checks API status |
| GET | `/api/categories` | Returns complaint categories |
| POST | `/predict` | Predicts complaint category |
| POST | `/api/predict` | Predicts complaint category |
| POST | `/api/tickets` | Creates a complaint ticket |
| GET | `/api/tickets` | Retrieves complaint tickets |
| GET | `/api/tickets/<id>` | Retrieves a specific ticket |
| PATCH | `/api/tickets/<id>/status` | Updates ticket status |

## Future Improvements

- Improve classification accuracy with a larger and more diverse dataset.
- Introduce user authentication.
- Build an administrative dashboard.
- Add email notifications for complaint updates.
- Improve complaint priority detection.
- Introduce more advanced Natural Language Processing techniques.

## Project Goal

The goal of Babcrew is to use technology and machine learning to improve how student complaints are organised, classified, and directed to the appropriate departments.

---

**Babcrew – Campus Help Desk Sorter**

Built with Python, Flask and Machine Learning.
