# BanjirAI

AI-verified citizen flood reporting and flood risk prediction for Malaysia.

**Live website:** https://hamzafarooq89.github.io/banjirai/

The website has separate pages for Home, Live map, Forecast, Report a flood, Officer review, and About (problem, how it works, SDGs, roadmap). The live map offers street, light, dark and satellite base maps, clustered pins, a heatmap, risk zones and a 12-hour replay. Without a server it runs in demo mode: reports stay in the visitor's browser and the photo AI is off. Connect it to the BanjirAI server (section 12) for shared live reports checked by the FloodNet model.

**Main SDG:** SDG 11, Target 11.5 (reduce deaths and economic losses from disasters).
**Supporting SDGs:** SDG 13.1 (climate resilience), SDG 9.c (ICT access).

## 1. Problem

During floods, residents post photos and messages online. Responders cannot quickly tell which posts are real, recent or urgent. Official warnings cover river basins and districts, not streets. Platforms like PetaBencana.id (Indonesia) collect citizen reports, but they confirm reports by asking the user. They do not check the photo itself.

## 2. Users

- **Residents** in flood-prone areas (Kelantan, Terengganu, Pahang, Klang Valley).
- **Responders** (NADMA, APM, BOMBA, state disaster committees).
- **Volunteers and NGOs** who deliver aid.

## 3. What BanjirAI does

1. A resident sends a flood photo and a short message (Malay or English) to a Telegram bot, then shares location.
2. The AI checks the report:
   - **Severity:** a CNN classifies the photo as no_flood, ankle, knee, waist or above_waist.
   - **Uncertainty:** Monte Carlo dropout and temperature scaling give a calibrated confidence score.
   - **Explanation:** Grad-CAM shows which part of the photo the model used.
   - **Text:** urgency words (terperangkap, tolong, trapped) and depth words (paras lutut, waist) are read from the message.
   - **Forensics:** perceptual hash finds reshared photos. EXIF time finds old photos. An optional plug-in detector flags AI-generated images.
3. Each report gets a status: `verified`, `needs_review` or `rejected`.
4. Verified reports close to each other form **risk areas**. The risk score uses severity, confidence, report age and the next-24-hour rainfall forecast (Open-Meteo).
5. A **next-day flood forecast** model predicts flood probability per river station from rainfall and river level history.
6. Responders see everything on a **live map dashboard** with a review queue.

## 4. Folder structure

```
BanjirAI/
  banjirai/                core library
    config.py              all settings and thresholds
    model.py               FloodNet (timm CNN + dropout head)
    uncertainty.py         MC dropout, temperature scaling, ECE
    gradcam.py             Grad-CAM heatmaps
    forensics.py           reshared, old and AI-generated photo checks
    text_analysis.py       Malay/English urgency and depth hints
    verifier.py            combines all checks into one decision
    risk.py                area risk clustering and alert messages
    weather.py             Open-Meteo rainfall forecast
    forecast.py            next-day flood prediction per station
    db.py                  SQLite storage
  scripts/
    train_classifier.py    train + calibrate + test the photo model
    train_forecast.py      train + test the station forecast model
    seed_demo.py           add sample reports for a demo
    smoke_test.py          offline test of every part
  docs/
    index.html             public website (GitHub Pages)
  app/
    api.py                 FastAPI REST API
    bot.py                 Telegram bot
    dashboard.py           Streamlit map dashboard
    service.py             shared logic for api, bot, dashboard
```

## 5. Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py                       # checks that everything runs
```

The smoke test uses synthetic images and an untrained model. It only checks that the code runs. Its numbers say nothing about accuracy.

## 6. Data for the photo model

Put images in this layout:

```
data/images/train/{no_flood,ankle,knee,waist,above_waist}/*.jpg
data/images/val/...
data/images/test/...
```

Suggested sources (check each licence first):

- **CrisisMMD:** disaster tweets with images. Use flood images for flood vs no_flood.
- **MediaEval 2017 Multimedia Satellite task:** social media flood images.
- **European Flood 2013 dataset:** flood photos with water-level annotations.
- **Malaysian set:** public photos from Kelantan, Terengganu and Klang Valley floods. Label them yourself. This set is the most important for testing.

Labelling guide (use visible reference objects):

| Class | Rule |
|---|---|
| no_flood | No standing water, or normal river |
| ankle | Water below a car tyre's mid-point or a person's ankle |
| knee | Water around a car tyre top or a person's knee |
| waist | Water at car door or bonnet level, or a person's waist |
| above_waist | Water above car windows or a person's chest, or roofs visible above water |

Split by **flood event**, not by random image, so the test set has events the model has never seen.

## 7. Train

**Photo model** (GPU recommended, works in Google Colab):

```bash
python scripts/train_classifier.py --data data/images --epochs 15 --backbone convnext_tiny
```

It saves `models/floodnet.pt` and `models/floodnet.metrics.json` with test accuracy, macro-F1, confusion matrix, and ECE before and after calibration.

**Station forecast model.** Prepare `data/stations.csv` with columns `date, station, rain_mm, river_level_m, flood`. Station history can be requested from JPS (Public InfoBanjir). Flood labels can come from NADMA event records.

```bash
python scripts/train_forecast.py --csv data/stations.csv
```

It uses a time-based split (last 20% of dates as test) and reports ROC-AUC, PR-AUC, F1 and Brier score.

## 8. Run

```bash
uvicorn app.api:app --port 8000              # API, docs at http://localhost:8000/docs
streamlit run app/dashboard.py               # dashboard at http://localhost:8501
export TELEGRAM_BOT_TOKEN=xxxx && python app/bot.py   # bot (token from @BotFather)
```

To show the dashboard before you have real data:

```bash
python scripts/seed_demo.py        # adds sample reports in Kota Bharu (marked DEMO)
python scripts/seed_demo.py --clear
```

## 9. Evaluation plan

| Part | Metric |
|---|---|
| Severity classifier | Accuracy, macro-F1, confusion matrix |
| Trust | ECE before and after temperature scaling, accuracy of auto-verified reports |
| Uncertainty | AUROC of normalised entropy for catching wrong predictions |
| Forensics | Recall on reshared and AI-generated flood photos |
| Forecast | ROC-AUC, PR-AUC, Brier score on later years |
| System | Time from report to map |

## 10. Limits

- Rain thresholds in `weather.py` and risk levels in `risk.py` are starting values. Set them with MetMalaysia and JPS criteria.
- Most social apps remove EXIF data, so the old-photo check often returns "unknown".
- The AI-generated image check needs your own detector file at `models/ai_detector.pt`.
- Text analysis is rule-based. Replace it with a fine-tuned XLM-R model once you have labelled Malaysian messages.
- Human review stays in the loop for every uncertain report.

## 11. Next steps

- Collect and label a Malaysian flood photo set.
- Add WhatsApp intake (WhatsApp Business API).
- Move storage to PostgreSQL with PostGIS.
- Pilot with one district disaster committee during the monsoon season.

## 12. Put it online

**Website (GitHub Pages).** The website source is `docs/index.html`. Every push to `main` that changes `docs/` runs the "Deploy website" GitHub Action (`.github/workflows/pages.yml`), which publishes `docs/` to the `gh-pages` branch. The live site at https://hamzafarooq89.github.io/banjirai/ updates about a minute later. You can also run the action by hand from the Actions tab.

**Server (for live shared reports and the FloodNet model).** One free option is a Hugging Face Space with the Docker SDK:

1. Train the model and put it at `models/floodnet.pt`.
2. Create a new Space, choose Docker, and push this repository to it (the `Dockerfile` runs the API on port 7860).
3. In the Space settings add two secrets:
   - `BANJIRAI_ALLOWED_ORIGINS` = `https://hamzafarooq89.github.io`
   - `BANJIRAI_OFFICER_KEY` = a long random password for officers
4. In `docs/index.html`, find `window.BANJIRAI_API`, set it to the Space URL (for example `https://hamzafarooq89-banjirai.hf.space`), commit and push.

The website then shows "Live server connected". Reports go to the server, FloodNet checks each photo, and officers verify or reject reports with the officer key.

Notes:
- SQLite and uploaded photos on a free Space are lost when it restarts. For a pilot, move to PostgreSQL and object storage.
- The map uses the public OpenStreetMap tile server, which is fine for a demo with attribution. For heavy public use, switch to a tile provider or your own tiles.

## Photos

The website's background photos are in the public domain: FEMA photos (works of the U.S. federal government, via Wikimedia Commons) and NASA photos taken from the International Space Station. The deploy workflow downloads them with `scripts/fetch_site_images.py`. Credits are listed on the website's Roadmap page.

## Author

© 2026 Hamza Farooq, School of Computing and Artificial Intelligence, Faculty of Engineering and Technology (FET), Sunway University, No. 5, Jalan Universiti, Bandar Sunway, 47500 Selangor Darul Ehsan, Malaysia.

Contact: [LinkedIn](https://www.linkedin.com/in/muhammad-hamza-farooq-86b902197/) · [GitHub](https://github.com/hamzafarooq89)

The source code is released under the Apache License 2.0 (see `LICENSE`).
