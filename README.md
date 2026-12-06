# Hernia AI Website

A Streamlit front end for an academic chest X-ray Hernia/Normal classification project.

## Project contents

```text
Hernia_AI_Website/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
└── models/
    └── hernia_densenet121.pth
```

## 1. Requirements

- Windows 10/11, macOS, or Linux
- Python 3.10 or newer (use the version compatible with your PyTorch installation)
- VS Code (optional)
- The supplied trained DenseNet121 checkpoint is already included in `models/`

## 2. Set up in VS Code on Windows

Open this folder in VS Code, then choose **Terminal → New Terminal**.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt terminal and run:

```bat
.venv\Scripts\activate.bat
```

Install the PyTorch/torchvision build appropriate for your computer from:
https://pytorch.org/get-started/locally/

Then run:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, usually http://localhost:8501.

## 3. Included trained model

The supplied checkpoint is already placed at:

`models/hernia_densenet121.pth`

It was checked against the DenseNet121 architecture below and all model state-dictionary keys matched. If you retrain the model, replace this file with the new compatible state dictionary.

The website expects this architecture:

```python
model = models.densenet121(weights=None)
model.classifier = nn.Sequential(
    nn.Linear(1024, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2),
)
```

The training notebook must use the same architecture, preprocessing, and class-index mapping. This app currently assumes index 0 = Normal and index 1 = Hernia. If your notebook used a different mapping, update `CLASS_NAMES` in `app.py` before use.

If your notebook saved a full model object or a checkpoint dictionary containing a nested `state_dict`, adapt the loading code accordingly; do not simply rename an incompatible file.

## 4. Important limitations

- The supplied trained checkpoint is included. Model predictions still depend on using the matching preprocessing and class-index mapping from training.
- Grad-CAM is not implemented in this first version.
- The 78% setting is a confidence threshold, not model accuracy.
- This is an educational research prototype, not a clinically validated medical device. Never use its output for diagnosis or treatment decisions; consult a qualified radiologist.
