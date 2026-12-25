# Viva guide

Practise these in your own words, and open the code while you do.

## The project in 30 seconds

SKINORA takes a skin photo and a short questionnaire. Three neural networks vote on 17 conditions, a second set grades acne, and a detector counts spots. The app shows where the CNN models looked, names a match only when it is confident, and says when to see a doctor. Check-ins are saved so the user can see change.

## Questions to expect

**Why three models?** They make different mistakes. ResNet50 is our Term 1 baseline, EfficientNetV2-S is a modern CNN, and TinyViT mixes convolution with attention. Alone they reach 57.8%, 65.6% and 70.8%. Together they reach 72.3%.

**Why is 72% good enough?** There are 17 look-alike classes, so guessing gives about 6%. The right answer is in the top three 91% of the time. When the model is confident enough to name a match, it is right 85% of the time. It is still not good enough for diagnosis, and we say so.

**How did you stop data leakage?** We linked near-duplicate photos by image hash and by deep features, then gave whole groups to one split. A test in the suite checks that no group crosses splits. We cannot link different photos of the same patient, because DermNet gives no patient identifiers.

**Why is there no "healthy" class?** The only healthy photos we had were hands without the DermNet watermark. The model would have learned "no watermark means healthy", which could falsely reassure someone. We use a confidence threshold instead. Healthy hands still get a named match 19% of the time, and that is our main weakness.

**How is acne severity different from normal classification?** The grades are ordered. We use soft labels over neighbouring grades and a squared earth-mover term, so a two-grade error costs more than a one-grade error. No ensemble prediction on the test set was more than one grade off.

**TinyViT beat your ensemble on acne. Why not use it alone?** We only saw that on test data. Picking a model by its test score makes the test score meaningless. With 114 photos, the 95% intervals overlap.

**Your acne accuracy is below published results.** Yes. Recent papers report about 81% to 87% on ACNE04. They train on about 1,050 to 1,165 images. We had 525 for training, and our split differs, so the numbers are not directly comparable. Our notebook retrains on the full set.

**Can you trust the heatmaps?** We tested them. Hiding the highlighted fifth of the photo cut confidence by 27 points, and hiding a random fifth cut it by 9. We dropped the TinyViT maps because they lit up empty corners.

**What is calibration?** A calibrated model that says 70% is right about 70% of the time. We fit one temperature per model on validation data. The ensemble's expected calibration error is 0.05.

**How do you measure wrinkles or pores?** With filters, not a trained model, because we had no labelled set for them. A 2026 Scientific Reports paper by Rottenkolber and others labels selfies for redness, shine, pore size and eye circles, so training on such data is our next step. Each value is a percentile against 706 reference photos. It is for following one person over time.

**How are accounts protected?** Passwords are hashed with bcrypt. Sessions are signed tokens. Ten failed sign-ins lock that e-mail and address for five minutes. Every query filters by user, and tests check that one user cannot read another's data.

**How do you recommend dermatologists?** We search OpenStreetMap and add points for a listed dermatology practice, short distance and a phone number. If the result is urgent, hospitals get more points than clinics. Each suggestion shows its reasons. There are no ratings in the data, so we never say who is better.

**Why does the doctor not see the AI result first?** People tend to follow a suggestion they have already seen. This is automation bias. A blind answer gives an honest comparison.

**What would you do next?** Train on the full sets on a GPU, add real healthy faces, collect photos across skin tones, compare with a dermatology foundation model such as PanDerm, and ask a dermatologist to review the guidance.

## Where to find things

| Topic | File |
|---|---|
| Loss, sampling, augmentation | `backend/training/skin/train_classifier.py` |
| Leakage-aware split | `backend/training/skin/prepare_data.py` |
| Calibration, weights, thresholds | `backend/training/skin/evaluate_ensemble.py` |
| Inference and Grad-CAM | `backend/app/vision/models.py` |
| Triage rules | `backend/app/services/recommend.py` |
| Privacy tests | `backend/tests/test_api.py` |
