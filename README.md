# 🔎 FaceFinder.AI

FaceFinder.AI is a desktop application that detects and recognizes faces in image datasets using **YOLOv8** for face detection and **FaceNet (InceptionResnetV1)** for face recognition.  
It provides a simple **graphical interface (PyQt5)** to select reference faces and automatically filter images containing those individuals.

---

## ✨ Features
- 📂 Select a dataset folder with images (`.jpg`, `.png`, `.jpeg`).  
- 🖼️ Choose a reference image and select one or more faces from it.  
- 🧠 Detect faces with **YOLOv8** and generate embeddings with **FaceNet**.  
- 📊 Compare faces using **cosine similarity**.  
- 🔎 Two matching modes:  
  - **Individually** → Keep images containing *at least one* selected reference face.  
  - **Together** → Keep images containing *all* selected reference faces.  
- ✅ Annotates faces on the output images with bounding boxes and similarity scores.  
- 💻 Simple and modern GUI with progress tracking.

---

## 🚀 Installation

### 1. Clone the repository
```bash
git clone https://.../facefinder.git
cd facefinder

### 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

### 3. Install dependencies
pip install -r requirements.txt


## ▶️ Usage

Run the GUI with: python main.py

Workflow

Dataset → Select the folder with images to process.
Reference → Choose a reference image and select the face(s) of interest.
Output → Choose the folder where results will be saved.
Mode → Choose between Individually or Together.
Click 🚀 Start Processing.