# 👁️ SmartFace Access System

> **DeepFace-Powered Face Recognition Access Control**  
> Built by **Indronath Basu** @ SRM Institute of Science and Technology  
> ⚙️ Powered by **Python · OpenCV · DeepFace · AI**

---

## 🚀 Overview

The **SmartFace Access System** is an intelligent face recognition access control solution powered by **DeepFace**.  
It allows a system to automatically **recognize authorized users** through webcam input and grant or deny access in real time.

Unlike traditional key or password-based access, **SmartFace** leverages **deep learning embeddings** from powerful pre-trained facial recognition models like **Facenet512** and **ArcFace**, ensuring both **accuracy and speed**.

---

## ✨ Key Features

- 📸 **Automatic Face Capture** — captures training images via webcam with real-time feedback  
- 🧠 **DeepFace Integration** — supports multiple SOTA models (Facenet512, ArcFace, VGG-Face, etc.)  
- 🔒 **Access Verification System** — authorizes or denies access based on face embeddings similarity  
- 💾 **Persistent Storage** — saves embeddings locally in `.pkl` format for quick future verification  
- ⚡ **Real-Time Recognition** — uses OpenCV for smooth video feed analysis  
- 📊 **Dynamic Confidence Meter** — shows similarity percentage live on-screen  
- 🧰 **Configurable Models and Thresholds** — choose speed vs accuracy based on use case  

---

## 🧩 Supported Models

| Model | Description |
|--------|--------------|
| `Facenet512` | 🔥 Best accuracy — recommended |
| `ArcFace` | ⚡ Fast and accurate |
| `VGG-Face` | Reliable and stable |
| `Facenet` | Balanced performance |
| `OpenFace` | Lightweight and portable |

---

## 🧱 Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![DeepFace](https://img.shields.io/badge/DeepFace-AI%20Framework-orange)
![NumPy](https://img.shields.io/badge/NumPy-Matrix%20Ops-lightgrey?logo=numpy)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-yellow?logo=scikitlearn)

---

## ⚙️ Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/indronathbasu/SmartFace-Access-System.git
cd SmartFace-Access-System

pip install opencv-python deepface numpy scikit-learn
```

> 💡 *If you’re using DeepFace for the first time, it may auto-download the pre-trained model weights.*

---

## 🏗️ Project Structure

```
SmartFace-Access-System/
│
├── face_access.py                         # Main program
├── authorized_faces/                      # Captured training images
├── authorized_embeddings_deepface.pkl     # Saved embeddings
├── temp_verify.jpg                        # Temporary runtime file
└── README.md                              # Project documentation
```

---

## 🧠 How It Works

### 🔹 Step 1: Training Mode  
The system captures ~100 face images via webcam while guiding the user with on-screen instructions.  
Each image is processed through the chosen DeepFace model to create an **embedding vector**.

### 🔹 Step 2: Embedding Generation  
Embeddings are normalized and saved to `authorized_embeddings_deepface.pkl`.

### 🔹 Step 3: Real-Time Verification  
During recognition, frames from the webcam are analyzed in real time.  
If the cosine similarity between a detected face and stored embeddings exceeds the threshold → **Access Granted ✅**  
Else → **Access Denied ❌**

---

## 💻 Usage

Run the system:

```bash
python face_access.py
```

Then choose from the menu:

```
1️⃣ Train new model (capture 100 images)
2️⃣ Load existing model and run recognition
3️⃣ Train and then run recognition
```

- Press **Q** anytime to quit webcam view.  
- During training, vary **angles, expressions, and lighting** for best results.  

---

## ⚡ Tips for Better Accuracy

✅ Train under consistent, bright lighting  
✅ Avoid multiple faces in the frame  
✅ Use **Facenet512** for best precision  
✅ Capture multiple poses (left, right, up, down)  
✅ Keep camera stable during verification  

---

## 📂 Output Files

| File | Description |
|------|--------------|
| `authorized_faces/` | Directory containing training images |
| `authorized_embeddings_deepface.pkl` | Saved embeddings for quick loading |
| `temp_verify.jpg` | Temporary file used during recognition |

---

## 🔮 Future Enhancements

🚧 Planned upgrades for **SmartFace Access System v2.0**:

- 🌐 **Cloud-based embedding storage** for multi-device authentication  
- 📱 **Mobile companion app** for remote unlocks  
- 🧩 **Multi-user training support** for enterprise systems  
- 🔊 **Voice feedback integration** (“Access Granted / Denied”)  
- 🕵️‍♂️ **Liveness detection** to prevent spoofing with photos  

---

## 🙌 Acknowledgements

Special thanks to the creators of:  
- 🧠 [DeepFace](https://github.com/serengil/deepface) for the deep learning framework  
- 👁️ [OpenCV](https://opencv.org/) for powerful real-time image processing  

---

## 🧑‍💻 Author

**👤 Indronath Basu**  
B.Tech Student, **SRM Institute of Science and Technology**, Kattankulathur, Chennai  
🎓 AI/ML | Computer Vision | Deep Learning Researcher  
📧 *Reach me at:* [LinkedIn](https://linkedin.com/in/indronathbasu) | [GitHub](https://github.com/indronathbasu)

---

## 🏁 License

This project is for **educational and research purposes** only.  
All DeepFace pre-trained models belong to their respective authors.

> © 2025 Indronath Basu — SmartFace Access System v1.0

