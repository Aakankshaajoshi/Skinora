# Datasets and weights

No training image is included in this project. Get each set from its owner and follow its terms.

| Set | Source | Terms |
|---|---|---|
| ACNE04 | Wu et al., ICCV 2019, <https://github.com/xpwu95/LDL>, or `Layered-Labs/ACNE04` on Hugging Face | academic use only |
| DermNet, 23 folders | `shubhamgoel27/dermnet` on Kaggle | images copyrighted by DermNet; check before any use beyond coursework |
| Acne detection, YOLO format | `kurnazosman/acne-dataset-in-yolov8-format` on Kaggle | listed as Apache 2.0 |
| Five-class web set | public GitHub project `divya-mlcoder/skin-disease-identification-using-ML` | no licence stated; origin of images unclear |

**How the shipped models were trained.** Kaggle and Hugging Face were not reachable, so copies in public GitHub repositories were used:

- ACNE04 and the detection set from `Karthik2509-git/qyro-medical-ai-research`. The ACNE04 copy holds 752 re-encoded images, not the full 1,457, and could not be matched to the team's fixed split.
- DermNet from `gquitian-design/CompVision_proj`.

Retrain from the original sources with `backend/training/skin/train_on_gpu.ipynb` before you publish any result. The notebook uses the full ACNE04 set and the same split as experiments E1 to E4. The web set can be left out.

**Pre-trained weights:** ResNet50 (A1) and EfficientNetV2-S from the timm releases, TinyViT-21M from the TinyViT model zoo, YOLO26n from Ultralytics, YuNet from the OpenCV zoo.
