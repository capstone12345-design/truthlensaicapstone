import streamlit as st
from PIL import Image
from detector import detect_image

st.title("TruthLensAI")
st.write("AI-Generated Image Detector")
st.write("Upload an image to check whether it may be AI-generated.")

uploaded_file = st.file_uploader(
    "Choose an image",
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
                    "This is only an estimate. AI detectors can make mistakes, "
                    "so the result is not proof that an image is real or AI-generated."
                )

            except Exception as error:
                st.error("The model could not check this image.")
                st.write("Error:", error)


