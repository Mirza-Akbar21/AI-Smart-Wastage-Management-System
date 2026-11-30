# AI-Based Smart Waste Management and Classification System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Status](https://img.shields.io/badge/FYP-Completed%20%26%20Approved-success)

Final Year Project (FYP) Virtual University of Pakistan**.  
**Author:** Mirza Akbar Ali Baig  

---

## Project Overview
This system uses **Deep Learning (MobileNetV2 + Transfer Learning)** to automatically classify waste items from images into six categories:

- Organic  
- Plastic  
- Glass  
- Metal  
- Paper  
- Other  

Users can upload an image or capture one live via webcam. The system returns the predicted class, confidence score, and proper disposal/recycling recommendations. Classification history is stored in SQLite.

**Goal:** Promote source-level waste segregation and environmental awareness through an easy-to-use AI tool.

## Features
- Real-time image classification (upload + camera)
- Confidence score display
- Disposal & recycling guidance
- Classification history
- Admin panel (password protected) with evaluation reports
- Responsive Streamlit web interface

## Tech Stack
- **Language:** Python 3
- **Deep Learning:** TensorFlow / Keras + MobileNetV2 (Transfer Learning)
- **Web Framework:** Streamlit
- **Database:** SQLite
- **Image Processing:** Pillow, NumPy
- **Model Format:** `.h5` / Keras

## Installation & Running Locally

1. Clone the repository
````bash
git clone https://github.com/YOUR_USERNAME/AI-Based-Smart-Waste-Management-Classification-System.git
cd AI-Based-Smart-Waste-Management-Classification-System
````

2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Run the application
```bash
streamlit run app.py
```

The app will open in your browser locally.
