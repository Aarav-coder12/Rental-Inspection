# RentInspect AI

AI-assisted rental property inspection: upload room photos, review automated observations,
compare inspections, chat with an assistant grounded in saved records, and export PDF reports.
Built with Flask, SQLite, OpenCV, ReportLab and Bootstrap.

## Architecture
```
Browser (Bootstrap + Chart.js) -> Flask routes (routes/) -> SQLite (db.py)
                                      |-> cv/detector.py   (OpenCV heuristics + optional YOLO weights)
                                      |-> cv/compare.py    (ORB alignment + image differencing)
                                      |-> nlp/             (report text, text analysis, chatbot)
                                      '-> reports/pdf.py   (ReportLab)
```
```
rentinspect/
  app.py  config.py  db.py  requirements.txt
  routes/ (auth.py, main.py)   cv/ (detector.py, compare.py)
  nlp/ (report.py, text_analysis.py, chatbot.py)   reports/pdf.py
  templates/  static/css  static/js   uploads/  generated_reports/  models_weights/  tests/
```

## Setup (Windows)
```
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
set SECRET_KEY=pick-a-long-random-string
python app.py
```
Open http://127.0.0.1:5000. The SQLite database is created automatically in `instance/`.
Run tests: `python -m unittest discover tests`

## Usage
1. Register a landlord and a tenant (different browsers/profiles).
2. Landlord: Properties -> add property, enter the tenant's email to assign them.
3. Either user: New inspection -> choose property, room, upload JPG/PNG.
4. Open the result, Confirm/Reject each observation, then Generate PDF report.
5. Upload a second image of the same room -> Compare. Ask questions in Assistant.

## What the detection actually does (limitations)
- **No damage-trained model is bundled.** Out of the box, detection is *classical OpenCV
  image processing*: black-hat morphology finds thin dark lines (possible cracks) and a
  local-background difference finds large dark patches (possible stains/damp). Scores are
  heuristic, not calibrated probabilities. Shadows, cables, furniture edges, grout lines and
  lighting cause false positives; faint damage causes misses. Every result needs human review.
- **Scratches, damaged furniture and broken doors/windows are NOT detected** unless you supply
  a YOLO model trained for them. The UI states this on every result page.
- **Using your own YOLO model:** `pip install ultralytics`, train on a labelled damage dataset
  (e.g. from Roboflow Universe), save weights as `models_weights/damage.pt` (or set `YOLO_WEIGHTS`).
  Class names should be `crack`, `stain`, `scratch`, `damaged_furniture`, `damaged_door_window`;
  other classes are shown as `other:<name>`. This path was **not tested** in development
  because no trained weights were available.
- **Comparison** aligns images with ORB+homography and highlights pixel differences. It
  cannot tell damage from lighting/camera/moved objects, and never states when or by whom
  a change happened.
- **NLP:** report text is template-based (deterministic, neutral). Keywords/categories use
  rules; summaries are extractive. Set `USE_TRANSFORMERS=1` (after `pip install transformers torch`)
  for a Hugging Face summarizer (downloads a model on first use; not tested here).
  The chatbot is intent/keyword based over SQL queries on your records, not a general LLM.
- "Request inspection" for tenants is covered by tenants uploading an inspection; there is no
  separate request/approval workflow.
- Demo-grade security: CSRF tokens, hashed passwords, per-property access checks. Use a real
  `SECRET_KEY`, HTTPS and a production server (e.g. waitress) before any real deployment.
- Bootstrap, Chart.js and Google Fonts load from CDNs, so the browser needs internet access.

## Tested
Automated end-to-end test (`tests/test_app.py`) on synthetic images covers registration
validation, CSRF, access control, upload validation, detection, review, comparison, PDF
creation and chatbot answers. Not tested: real-world photos at scale, YOLO, transformers,
and a Windows machine (developed and tested on Linux, Python 3.12).
