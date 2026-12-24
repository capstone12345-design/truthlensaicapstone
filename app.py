import streamlit as st
from PIL import Image
from detector import detect_image

st.set_page_config(page_title="TruthLensAI", page_icon="🔎")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080c14 0%, #11172a 55%, #17102b 100%);
    color: #f3f4f6;
}
[data-testid="stHeader"] {
    background: transparent;
}
h1, h2, h3, p, label, .stMarkdown {
    color: #f3f4f6;
}
.stButton > button {
    background-color: #6366f1;
    color: white;
    border: 1px solid #818cf8;
    border-radius: 8px;
}
.stButton > button:hover {
    background-color: #4f46e5;
    color: white;
}
[data-testid="stFileUploader"] {
    background-color: rgba(25, 35, 58, 0.72);
    border: 1px solid rgba(150, 160, 200, 0.25);
    border-radius: 10px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🔎 TruthLensAI")
st.subheader("AI-Generated Image Detector")
st.write("Upload an image to check whether it may be AI-generated.")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG, PNG or WEBP image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Check Image"):
        with st.spinner("Checking the image. The first check may take some time..."):
            try:
                result, score = detect_image(image)

                st.subheader("Result")
                st.write("Prediction:", result)
                st.write("AI-generated score:", round(score * 100, 2), "%")
                st.progress(score)

                st.warning(
                    "This result is an estimate. AI detectors can make mistakes; "
                    "it is not proof that an image is real or AI-generated."
                )

            except Exception as error:
                st.error("The model could not check this image.")
                st.write("Error:", error)
