# PUSL3123 – AI and Machine Learning

Machine learning and deep learning coursework project implementing **Assessment 1 (CIFAR-10 Image Classification with MLP and CNN)** and **Assessment 2 (FER2013 Facial Expression Recognition with CNN and Real-Time Webcam Application)** using PyTorch on CPU.

---

## Technologies Used

- **Python** (`3.14.6`)
- **PyTorch** (`2.15.0+cpu`) & **Torchvision** (`0.29.2+cpu`)
- **NumPy** (`2.5.5`) & **Pandas** (`3.1.2`)
- **Matplotlib** (`3.11.2`)
- **Scikit-learn** (`1.9.1`)
- **OpenCV** (`5.1.0.95`) & **Pillow** (`13.0.0`)
- **TQDM** (`4.70.1`)
- **Jupyter Notebook** (`1.1.1`) / `ipykernel` (`7.4.0`)
- **python-docx** (`1.2.0`)

---

## Project Directory Structure

```text
PUSL3123_AI_Machine_Learning/
├── .venv/                                  # Local Python virtual environment
├── Assessment_1_CIFAR10/
│   ├── data/                               # CIFAR-10 dataset (downloaded via torchvision)
│   ├── graphs/                             # Training curves, sample grids, comparison plots
│   ├── notebooks/                          # 01_MLP_CIFAR10 .. 04_CNN_Width_Depth notebooks
│   ├── report/                             # PUSL3123_Assessment_1_Report.{docx,pdf}
│   ├── results/                            # Split indices, checkpoints, CSV/JSON metrics
│   ├── utils.py                            # Shared CIFAR-10 data/training helpers
│   └── Assessment_1_CIFAR10_Source_Code.zip
├── Assessment_2_FER2013/
│   ├── models/                             # Checkpoints + final_fer2013_model.pth & config
│   ├── notebooks/                          # 01_FER2013_Dataset .. 03_FER2013_Experiments
│   ├── report/                             # PUSL3123_Assessment_2_Report.{docx,pdf}
│   ├── results/                            # Splits, metrics (CSV/JSON), curves, confusion matrices
│   ├── utils.py                            # Shared FER2013 data/training helpers
│   └── webcam_app/                         # Real-time OpenCV + PyTorch webcam application
│       ├── assets/                         # OpenCV YuNet face detection ONNX model
│       ├── app.py                          # Main webcam & single-image runner
│       ├── config.py                       # Paths, thresholds, and model config loader
│       ├── face_detector.py                # FaceDetectorYN (YuNet) + Haar fallback
│       ├── predictor.py                    # FER2013DeepCNN loader & preprocessing parity
│       └── test_webcam_app.py              # Automated pipeline & preprocessing tests
├── Dataset/                                # FER2013 dataset (train/ and test/ folders)
│   ├── train/                              # 28,709 grayscale 48x48 JPG images (7 classes)
│   └── test/                               # 7,178 grayscale 48x48 JPG images (7 classes)
├── README.md
├── requirements.txt
└── test.ipynb
```

---

## Python Environment & Kernel Setup

1. Verify the project virtual environment:
   ```powershell
   .venv\Scripts\python.exe --version
   ```
2. Install all dependencies from `requirements.txt`:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Register the project Jupyter kernel (`Python (PUSL3123)`):
   ```powershell
   .venv\Scripts\python.exe -m ipykernel install --prefix .venv --name pusl3123 --display-name "Python (PUSL3123)"
   ```
4. Launch Jupyter Notebook using `.venv`:
   ```powershell
   .venv\Scripts\python.exe -m jupyter notebook
   ```

---

## Dataset Setup

- **Assessment 1 (CIFAR-10):** Automatically downloaded via `torchvision.datasets.CIFAR10` into `Assessment_1_CIFAR10/data/` (`50,000` training + `10,000` test RGB images of size `32 × 32` across `10` classes).
- **Assessment 2 (FER2013):** Provided locally in `Dataset/train/` (`28,709` images) and `Dataset/test/` (`7,178` images) as `48 × 48` grayscale `.jpg` files organised into 7 class folders (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`).

---

## Assessment 1: CIFAR-10 Image Classification

Notebooks located in `Assessment_1_CIFAR10/notebooks/`:
- `01_MLP_CIFAR10.ipynb` – Data preparation, exploration, reproducible `45k/5k` split, and 3-trainable-layer MLP (`51.96%` test accuracy).
- `02_CNN_CIFAR10.ipynb` – 3-trainable-layer CNN (`72.15%` test accuracy, `60,362` parameters) and MLP comparison.
- `03_CNN_Regularisation.ipynb` – Baseline (`71.20%`) vs. Dropout `0.5` (`74.03%`) vs. Data Augmentation (`74.22%`).
- `04_CNN_Width_Depth.ipynb` – Width (`[16,32]`, `[32,64]`, `[64,128]`) and depth (`1`, `3`, `4` conv stages; `76.66%` val acc at 4-Conv) scaling experiments.
- `report/PUSL3123_Assessment_1_Report.{docx,pdf}` – Experimental report (`2,390` words, within `3,000`-word limit).
- `Assessment_1_CIFAR10_Source_Code.zip` – Complete Assessment 1 notebooks, utilities, results, and graphs.

---

## Assessment 2: FER2013 Facial Expression Recognition

### Training & Experiment Notebooks (`Assessment_2_FER2013/notebooks/`)
1. `01_FER2013_Dataset.ipynb` – Audits all `35,887` `.jpg` images, analyses the `16.55×` class imbalance (`happy` vs. `disgust`), creates a reproducible `85%/15%` stratified split (`24,402` train / `4,307` val), computes training-only normalisation (`mean=0.507617`, `std=0.255146`), and caches arrays for fast CPU loading.
2. `02_FER2013_Baseline_CNN.ipynb` – Trains the `1.274M`-parameter baseline CNN (`57.67%` val accuracy, `57.87%` test accuracy) and documents overfitting (`+41.82 pp` gap) and confusion patterns.
3. `03_FER2013_Experiments.ipynb` – Controlled ablation across `BatchNorm2d`, `Dropout (0.5)`, `Weight Decay (5e-4)`, `Data Augmentation`, `Balanced Class Weights`, and `Combined Deep BN+Drop+Aug+WD` (`584,103` params; **`62.90%` val accuracy**, **`61.52%` held-out test accuracy**), exporting `models/final_fer2013_model.pth` and `models/final_model_config.json`.
- Report: `Assessment_2_FER2013/report/PUSL3123_Assessment_2_Report.{docx,pdf}` (`1,947` words, within `3,000`-word limit).

### Real-Time Webcam Application (`Assessment_2_FER2013/webcam_app/`)

Run the live webcam application from the project root:
```powershell
.venv\Scripts\python.exe Assessment_2_FER2013\webcam_app\app.py
```

Useful CLI options:
- Specify camera index: `--camera 1`
- Test on a single image file (no webcam needed): `--image path\to\face.jpg --save-output out.png`
- Headless camera smoke test: `--camera 0 --max-frames 10 --no-gui`
- Exit safely at any time by pressing **`Q`**, **`ESC`**, or closing the window.

Run the automated webcam pipeline tests:
```powershell
.venv\Scripts\python.exe Assessment_2_FER2013\webcam_app\test_webcam_app.py
```

*Note: Predictions represent visible facial expression classifications only and are not definitive assessments of an individual's internal emotional state.*

---

## Troubleshooting

- **Moved/Renamed Project Folder:** If `.venv` entry-point executables (e.g., `jupyter.exe`, `pip.exe`) fail with a path error after renaming or moving the workspace folder, invoke modules directly via `.venv\Scripts\python.exe -m <module>` (e.g., `.venv\Scripts\python.exe -m jupyter notebook`) or recreate `.venv`.
- **Webcam Access Failure:** Ensure Windows Camera privacy permissions allow desktop apps, close other video-conferencing apps using the camera, or test an alternate index with `--camera 1`.
- **CPU Execution:** All notebooks and the webcam app automatically detect hardware (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`) and run smoothly on CPU without NVIDIA CUDA.
