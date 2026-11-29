# 🍅 Tomato Leaf Disease Classifier

An end-to-end computer vision system built with **PyTorch** and deployed on **Streamlit Cloud** to classify 10 tomato foliar diseases while rejecting out-of-distribution inputs (non-tomato leaves and non-plant images).

**🚀 Live Demo:** [Launch Tomato Disease Classifier on Streamlit Cloud](https://tomato-disease-classifier-lktfy7pkici7rc5nzbxdvy.streamlit.app/)

![App Preview](assets/app_preview.png)

## 1. Problem & Engineering Highlights
Foliar diseases such as Early Blight, Late Blight, and Yellow Leaf Curl Virus can rapidly reduce tomato yields if not detected early. Beyond standard multi-class classification, real-world agricultural tools must handle **Out-of-Distribution (OOD) inputs** rather than forcing non-tomato leaves or random photos into fake disease predictions.

* **11-Class Open-Set Formulation:** Trained on the 10 PlantVillage tomato classes plus a dedicated `Non_Tomato_Leaf` rejection class combining 3,600+ leaves across 28 other crop species and 1,500 synthetic non-plant/UI images.
* **Transfer Learning Benchmark:** Evaluated a custom 2-block CNN, pretrained VGG-16, and pretrained ResNet50 with mixed-precision CUDA training (`torch.amp`), `ReduceLROnPlateau`, and `EarlyStopping`.
* **Shared Preprocessing Contract:** Training (`src/train.py`), evaluation (`src/evaluate.py`), and Streamlit inference (`app/app.py`) share `src/preprocess.py` to eliminate training-serving skew.

## 2. Model Comparison & Results
All models were trained on `224 × 224` RGB images with an 80/20 stratified split using Adam optimization (`lr=1e-3`).

| Architecture | Initialization | Classes | Best Val Loss | Best Val Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| Custom CNN | Random | 11 | 0.4246 | 86.34% |
| VGG-16 | ImageNet Pretrained | 11 | 0.2465 | 92.84% |
| **ResNet50 (Deployed)** | **ImageNet Pretrained** | **11** | **0.0376** | **98.33%** |

![Confusion Matrix](assets/confusion_matrix.png)

## 3. Repository Structure
```text
tomato-disease-classifier/
├── app/
│   └── app.py                  # Streamlit web app with Top-3 confidence bars & action tips
├── assets/
│   ├── app_preview.png         # Live app screenshot
│   ├── confusion_matrix.png    # 11-class validation confusion matrix
│   └── resnet50_training_curves.png
├── data/                       # Local dataset directory (ignored by Git)
├── models/
│   └── class_indices.json      # Index-to-class label mapping
├── src/
│   ├── config.py               # Hyperparameters, paths & agronomic guidance
│   ├── preprocess.py           # Dataset extraction, negative sampling & transforms
│   ├── models.py               # Custom CNN, VGG-16 & ResNet50 builders
│   ├── train.py                # GPU training pipeline with EarlyStopping
│   └── evaluate.py             # Classification report & confusion matrix generator
├── requirements.txt
└── README.md
```

## 4. Quickstart (Run Locally)
1. **Clone and set up environment:**
   ```bash
   git clone https://github.com
   cd tomato-disease-classifier
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Launch the Streamlit app** (automatically downloads the trained `.pt` weights on first run):
   ```bash
   streamlit run app/app.py
   ```
3. *(Optional)* **Re-train or evaluate locally:** Place `plantvillage-dataset.zip` in `data/` and run:
   ```bash
   python -m src.train --arch resnet50 --epochs 5
   python -m src.evaluate
   ```
