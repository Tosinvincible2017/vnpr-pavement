# VNPR-Pavement: Integrated Vehicle & Number Plate Recognition for Road Pavement Design

> A deep learning system using **YOLOv8** and **EasyOCR** for real-time vehicle and license plate detection, backed by **Supabase** cloud database management — with traffic data (ADT & ESAL) used directly to inform **road pavement thickness design**. Developed at the University of Nigeria, Nsukka.

---

## System Overview

```
Video Feed (Camera)
       │
       ▼
 [YOLOv8 Detection]
  Vehicle + Plate
       │
       ▼
 [EasyOCR — OCR]
  Alphanumeric Text
       │
       ├──────────────────────────┐
       ▼                          ▼
[Supabase Database]      [Traffic Analysis]
 License plates           ADT · ESAL · Load
 Timestamps               Classification
 Vehicle types                  │
                                 ▼
                    [Pavement Thickness Design]
                     AASHTO · Nsukka–Enugu Road
                                 │
                                 ▼
                       [Mobile App Dashboard]
```

---

## Key Technologies

| Component | Technology |
|---|---|
| Object Detection | YOLOv8 (Ultralytics) |
| OCR | EasyOCR |
| Database | Supabase (PostgreSQL) |
| Training Platform | Google Colab (NVIDIA T4 GPU) |
| Language | Python |
| Mobile App | Flutter / React Native |

---

## Dataset

- **Kaggle** large license plate dataset — diverse lighting, angles, and conditions
- **Real-time** footage from Nsukka–Enugu Road, Nigeria
- Training: 8,922 images | Validation: 1,912 images | Test: 1,912 images (70/15/15 split)

---

## Results — Test Images

### Plate Detection
![Test Detection](results/test_images/plate_detection_results.png)

### Character-Level Accuracy Distribution
![Char Accuracy Test](results/test_images/character_accuracy_distribution.png)

### Common Character Errors
![Char Errors](results/test_images/common_character_errors.png)

---

## Results — Real-Time Images (Nsukka–Enugu Road)

### Plate Detection
![Real-Time Detection](results/real_time/plate_detection_results.png)

### Character-Level Accuracy Distribution
![Char Accuracy Real](results/real_time/character_accuracy_distribution.png)

### Worst Performing Samples
![Worst Plates](results/real_time/worst_performing_plates.png)

---

## Mobile Application

![Mobile App UI](results/mobile_app_ui.png)

---

## Ground Truth Files

| Test Images | Real-Time Images |
|:---:|:---:|
| ![GT Test](docs/figures/ground_truth_test_images.png) | ![GT Real](docs/figures/ground_truth_real_images.png) |

---

## Pavement Design Integration

Traffic data captured by the VNPR system feeds directly into pavement engineering calculations:

### Average Daily Traffic (ADT)
Continuous vehicle counts from the VNPR system replace manual counting, providing more accurate and consistent ADT values for the Nsukka–Enugu Road corridor.

### Equivalent Single Axle Load (ESAL)
Vehicles are automatically classified by type (car, bus, truck) and load equivalency factors applied to compute cumulative ESAL over the pavement design life.

### Pavement Thickness Design
Using ADT and ESAL values derived from VNPR data, pavement layer thicknesses are calculated per AASHTO standards:

```
ESAL = Σ (Vehicle Count × Load Equivalency Factor)
Design Life ESAL = ADT × 365 × Growth Factor × ESAL per vehicle
```

---

## Repository Structure

```
vnpr-pavement/
│
├── data/
│   ├── raw/                    # Raw images and labels (download links below)
│   └── processed/              # Preprocessed YOLO-format dataset
│
├── src/
│   ├── detection.py            # YOLOv8 vehicle & plate detection
│   ├── ocr.py                  # EasyOCR character recognition
│   ├── database.py             # Supabase integration
│   ├── pavement_design.py      # ADT, ESAL, pavement thickness calculations
│   └── evaluation.py           # OCR accuracy metrics and visualisation
│
├── notebooks/
│   └── training_pipeline.ipynb
│
├── app/                        # Mobile application source
├── models/                     # Trained YOLOv8 weights
│
├── results/
│   ├── test_images/            # Test set detection and OCR results
│   ├── real_time/              # Real-time Nsukka–Enugu Road results
│   └── mobile_app_ui.png
│
├── docs/figures/               # Ground truth files and methodology diagrams
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Getting Started

```bash
git clone https://github.com/YOUR_USERNAME/vnpr-pavement.git
cd vnpr-pavement
pip install -r requirements.txt
```

Download dataset:
- Images: [Google Drive](https://drive.google.com/drive/folders/19fEc7oQDDyEPfU7UeAwAIkNnxMaRl76O)
- Labels: [Google Drive](https://drive.google.com/drive/folders/1bgfwh-TAc7LHAWRyGMguzo8Yd4DDVuBk)

Run the full pipeline:
```bash
python src/detection.py        # Detect vehicles & plates
python src/ocr.py              # Extract characters via EasyOCR
python src/database.py         # Upload records to Supabase
python src/pavement_design.py  # Compute ADT/ESAL, design pavement layers
```

---

## Authors

**Agu Chizoluonye Amaechi** · **Nwangwu Uchenna Joshua** · **Okike Uzochukwu Justus**
**Orji Ifeanyi Joseph** · **Osita Emmanuel Onwuka**

Department of Civil Engineering, University of Nigeria, Nsukka
Supervisor: Engr. Dr. G. O. Oyesanya · March 2025

## License

MIT — see [LICENSE](LICENSE)
