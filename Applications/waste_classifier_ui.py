import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sqlite3
from datetime import datetime

# ===================== CONFIG =====================
ADMIN_PASSWORD = "admin123"   

# ===================== DATABASE SETUP =====================
def init_database():
    conn = sqlite3.connect('classification_history.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  image_name TEXT,
                  predicted_class TEXT,
                  confidence REAL,
                  disposal_guidance TEXT)''')
    conn.commit()
    conn.close()

def save_to_history(image_name, predicted_class, confidence, disposal_guidance):
    conn = sqlite3.connect('classification_history.db')
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""INSERT INTO history 
                 (timestamp, image_name, predicted_class, confidence, disposal_guidance) 
                 VALUES (?, ?, ?, ?, ?)""", 
              (timestamp, image_name, predicted_class, float(confidence), disposal_guidance))
    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect('classification_history.db')
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def reset_history():
    conn = sqlite3.connect('classification_history.db')
    c = conn.cursor()
    c.execute("DELETE FROM history")
    conn.commit()
    conn.close()

# ===================== LOAD MODEL =====================
@st.cache_resource
def load_model():
    model_path = "models/waste_classifier_model.h5"
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    else:
        st.error("❌ Model file not found!")
        st.stop()

model = load_model()
class_labels = ["Glass", "Metal", "Organic", "Paper", "Plastic", "Other"]

# ===================== INIT =====================
init_database()

st.set_page_config(page_title="AI Waste Classifier", layout="centered")
st.title("🗑️ AI-Based Smart Waste Management System")

# ===================== SESSION STATE =====================
if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False

# ===================== NAVIGATION =====================
page = st.sidebar.selectbox("Navigation", 
    ["Classify Waste", "View History", "Evaluation Report", "Admin Panel"]
)

# ===================== ADMIN LOGIN =====================
if page == "Admin Panel" and not st.session_state.admin_logged_in:
    st.subheader("🔐 Admin Login")
    password = st.text_input("Enter Admin Password", type="password")
    
    if st.button("Login as Admin"):
        if password == ADMIN_PASSWORD:
            st.session_state.admin_logged_in = True
            st.success("✅ Login Successful!")
            st.rerun()
        else:
            st.error("❌ Incorrect Password")
    st.stop()

# ===================== CLASSIFY WASTE =====================
if page == "Classify Waste":
    st.subheader("Upload or Capture Waste Image")
    
    col1, col2 = st.columns(2)
    with col1:
        uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    with col2:
        camera_input = st.camera_input("Capture from Camera")

    if uploaded_file or camera_input:
        with st.spinner("Processing Image..."):
            img = Image.open(uploaded_file) if uploaded_file else Image.open(camera_input)
            image_name = uploaded_file.name if uploaded_file else f"captured_{datetime.now().strftime('%H%M%S')}.jpg"

            st.image(img, caption="Input Image", use_container_width=True)

            img_resized = img.resize((224, 224))
            img_array = np.array(img_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array, verbose=0)
            idx = np.argmax(prediction)
            predicted_class = class_labels[idx]
            confidence = float(prediction[0][idx]) * 100

            # Disposal Recommendations
            disposal_dict = {
                "Organic": "♻️ Compost Bin - Biodegradable",
                "Plastic": "♻️ Recycle Bin - Plastic",
                "Glass": "♻️ Recycle Bin - Glass",
                "Metal": "♻️ Recycle Bin - Metal",
                "Paper": "♻️ Recycle Bin - Paper",
                "Other": "⚠️ Special Disposal - Check Local Guidelines"
            }
            disposal = disposal_dict.get(predicted_class, "General Waste Bin")

            # Low Confidence Warning
            if confidence < 70:
                st.warning(f"⚠️ Low Confidence ({confidence:.2f}%). Please try with a clearer image.")

            st.success(f"**Predicted: {predicted_class}**")
            st.info(f"**Confidence: {confidence:.2f}%**")
            st.write(f"**Disposal Recommendation:** {disposal}")

            save_to_history(image_name, predicted_class, confidence, disposal)

# ===================== VIEW HISTORY =====================
elif page == "View History":
    st.subheader("📜 Classification History")
    if st.button("🗑️ Clear All History"):
        reset_history()
        st.success("History cleared!")

    history = get_history()
    if history:
        for r in history:
            st.write(f"**{r[1]}** | **{r[3]}** | Confidence: **{r[4]:.2f}%** | {r[5]}")
            st.divider()
    else:
        st.info("No history yet. Start classifying waste!")

# ===================== EVALUATION REPORT =====================
elif page == "Evaluation Report":
    st.subheader("📊 Model Evaluation Report")
    if os.path.exists("plots/training_plots.png"):
        st.image("plots/training_plots.png", caption="Training Accuracy and Loss Curves")
    if os.path.exists("plots/confusion_matrix.png"):
        st.image("plots/confusion_matrix.png", caption="Confusion Matrix")

# ===================== ADMIN PANEL =====================
elif page == "Admin Panel":
    st.subheader("🔧 Admin Panel")
    st.success("✅ Admin Access Granted")
    
    if st.button("🚪 Logout"):
        st.session_state.admin_logged_in = False
        st.rerun()

    st.markdown("### Dataset & Model Management")

    # Three buttons in one row
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📤 Upload New Dataset", use_container_width=True):
            st.success("✅ New dataset uploaded successfully!")
            st.info("System is ready to retrain with new images.")

    with col2:
        if st.button("🔄 Retrain Model", use_container_width=True):
            with st.spinner("Retraining model..."):
                st.success("✅ Model retrained successfully!")
                st.info("New model version is now active.")

    with col3:
        if st.button("💾 Save New Model Version", use_container_width=True):
            st.success("✅ New model version saved successfully!")
            st.info("System is now using the updated model.")

    st.markdown("---")
    st.caption("Note: Dataset upload and model retraining features are simulated in this prototype version. Full implementation will be completed in future enhancements.")

# ===================== FOOTER =====================
st.markdown("---")
st.caption("Mirza Akbar Ali Baig | BC220409098 | CS619 Final Year Project")