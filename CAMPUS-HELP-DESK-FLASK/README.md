# Babcrew — Campus Help Desk Sorter

A Flask web application combining the supplied Babcrew chat interface with the supplied complaint-classification backend.

## Project structure

```text
CAMPUS-HELP-DESK-FLASK/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── complaints.csv
│   └── tickets.db              # created automatically on first run
├── models/
│   └── ticket_classifier.joblib
├── src/
│   └── train_model.py
└── templates/
    └── index.html              # supplied HTML, CSS and JavaScript
```

## Run on macOS

Open Terminal, move into this project folder, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The supplied trained model is included. If you need to rebuild it with your installed Python/scikit-learn environment, run:

```bash
python src/train_model.py
```

Then start the web application:

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Keep the Terminal window open while using the app. Stop the server with `Ctrl + C`.

Use Python 3.10–3.12 for the smoothest compatibility with the pinned dependency ranges. If `python3` points to a different version, install and use Python 3.12.

## How the frontend works

The home page serves `templates/index.html`. Its chat form sends the complaint text to `POST /api/predict` as JSON:

```json
{"description": "I cannot connect to the campus Wi-Fi"}
```

The response contains `category`, `department`, `priority`, and `confidence`. The chat displays the category, suggested department, and priority. The original `/predict` URL and `complaint` request field are also supported for compatibility with the original frontend.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serve the web interface |
| GET | `/api/health` | Check API status |
| GET | `/api/categories` | List categories and departments |
| POST | `/api/predict` | Classify a complaint (does not save a ticket) |
| POST | `/predict` | Compatibility alias for prediction |
| POST | `/api/tickets` | Create and store a ticket |
| GET | `/api/tickets` | List tickets; optional `status` and `category` filters |
| GET | `/api/tickets/<id>` | Get one ticket |
| PATCH | `/api/tickets/<id>/status` | Change a ticket's status |

### Create a ticket

Ticket creation is available through the API and requires a student name, subject, and description of at least five characters:

```json
{
  "student_name": "Ada Student",
  "student_email": "ada@example.com",
  "student_id": "24/0001",
  "subject": "Wi-Fi connection problem",
  "description": "The campus Wi-Fi keeps disconnecting in the library"
}
```

New tickets are stored in `data/tickets.db` with status `Pending`. The current chat interface only performs classification; it does not yet collect student details or create a database ticket. A ticket-submission form and admin dashboard can be added when those frontend screens are ready.

Allowed ticket statuses are `Pending`, `In Progress`, and `Resolved`.

## Classification and limitations

- Text classification uses the supplied TF-IDF + Multinomial Naive Bayes model.
- The supplied dataset contains only 60 labelled complaint examples across six categories. Predictions are a prototype and should be evaluated with a larger, representative dataset before real campus use.
- Priority is assigned by transparent keyword rules; it is not learned by the ML model.
- Department assignment follows the category-to-department mapping in `app.py`.

## Before deployment

This is a development prototype. Add authentication and authorization for administrative ticket endpoints, restrict CORS to the actual frontend origin (or remove CORS if the frontend remains served by this same Flask app), use HTTPS, and define student-data privacy and retention rules before public deployment. Do not expose ticket listing or status updates publicly without access control.
