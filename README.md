# SKINORA

A web app that compares a skin photo with 17 skin conditions, grades acne, counts spots, explains what the models looked at, and tracks change over time. B.E. Computer Engineering major project, Group 36, TSEC, University of Mumbai.

> Educational student project. It is not a medical device and does not diagnose.

## Run it

You need Python 3.10 or newer. The zip includes the built web app. If you cloned the code from GitHub instead, install Node.js 22 and run `npm ci && npm run build` in `frontend` first.

- **Windows:** double-click `start.bat`
- **Linux or macOS:** `./start.sh`

The first start downloads about 1 GB of Python packages. Then open <http://127.0.0.1:8000>. API documentation is at `/docs`.

**Docker with PostgreSQL:** copy `.env.example` to `.env`, set both secrets, then run `docker compose up --build`.

**Development:** run `uvicorn app.main:app --reload` in `backend` and `npm install && npm run dev` in `frontend`. The Vite server on port 5173 forwards `/api` to port 8000.

**Tests:** `pip install -r requirements-dev.txt`, then `python -m pytest` in `backend`.

## Models

| Task | Models | Test result |
|---|---|---|
| 17 skin conditions | ResNet50, EfficientNetV2-S, TinyViT-21M, ensembled | 72.3% accuracy, 91.1% top 3, 640 photos |
| Acne severity, 4 grades | the same three, ordinal loss | 76.3% accuracy, 100% within one grade, 114 photos |
| Acne spots | YOLO26n | 54% mAP at 50% overlap, 78 photos |
| Face detection | YuNet (pre-trained) | not evaluated separately |

Skin measurements (redness, dark spots, tone, texture, shine, pores, lines, under-eye) are classical image analysis, not trained models. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for full results and weak points.

## Features beyond the prediction

- **Dermatologists near you:** ranked by type of practice, distance, contact details and urgency, with the reason for each. Hospitals come first when help is needed today.
- **Model votes:** the answer, weight and run time of each network beside the combined result.
- **Second opinion:** a private link for a doctor, who answers before seeing the result of the models.
- **Ingredient checker:** flags risks for pregnancy, sensitive skin and acne, and creams that contain a potent steroid, hydroquinone or mercury.
- **Dark by default**, with a light mode.

A second-opinion link opens on other devices only when SKINORA is hosted on a server. On a laptop it works on that laptop.

## Layout

```
backend/app/          API, accounts, guidance, PDF report, photo pipeline
backend/models/skin/  trained models, thresholds, results
backend/training/skin Term 2 training pipeline and GPU notebook
backend/training/     Term 1 ResNet50 pipeline (experiments E1 to E4)
backend/tests/        test suite
frontend/             React web app
docs/                 model card, datasets, viva guide, diagrams, Term 1 documents
```

![Architecture](docs/architecture.png)

## Privacy

Photos are analysed in memory and dropped, unless a signed-in user ticks "Keep this photo". Users can download or delete all their data. Guests store nothing. Dermatologist searches send only the typed place or a rounded location to OpenStreetMap. A second-opinion link shows the photo and answers, without a name, to anyone who has it. It works for seven days and can be switched off.

## Licences to know about

ACNE04 is for academic use. DermNet images are copyrighted. The models trained on them are for academic, non-commercial use, and no training image is included here. Ultralytics YOLO is AGPL-3.0, which matters if you ever publish this as a service.
