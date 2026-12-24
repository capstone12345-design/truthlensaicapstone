-import streamlit as st
from PIL import Image
from io import BytesIO
from detector import detect_image

st.set_page_config(
    page_title="TruthLensAI",
    page_icon="🔎",
    layout="wide"
)

# Website colours and design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080c20 0%, #111735 55%, #1a1238 100%);
    color: #f3f4f6;
}
[data-testid="stHeader"] {
    background: transparent;
}
h1, h2, h3, p, label, .stMarkdown {
    color: #f3f4f6;
}
hr {
    border-color: rgba(180, 190, 230, 0.18);
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(18, 25, 53, 0.72);
    border: 1px solid rgba(150, 160, 200, 0.22);
    border-radius: 14px;
    padding: 18px;
}
.stButton > button {
    background: #5526a5;
    color: white;
    border: 1px solid #7650c8;
    border-radius: 8px;
    min-height: 42px;
}
.stButton > button:hover {
    background: #6940bd;
    color: white;
    border-color: #9a7be0;
}
.stButton > button:disabled {
    background: #33245b;
    color: #a9a2bd;
}
[data-testid="stFileUploader"] {
    background: rgba(25, 35, 68, 0.55);
    border: 1px dashed rgba(150, 140, 220, 0.55);
    border-radius: 10px;
    padding: 12px;
}
.small-note {
    color: #b8bfd8;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# Website heading
st.markdown("**🔎 TruthLensAI**")
st.markdown("---")
st.title("Check whether an image")
st.title("is real or AI-generated")
st.write(
    "Upload an image, preview it, and scan it with TruthLensAI. "
    "The result comes from the image analysis model."
)
st.write("")

# Keep the latest scan result when Streamlit refreshes the page
if "scan_result" not in st.session_state:
    st.session_state.scan_result = None
if "last_file_name" not in st.session_state:
    st.session_state.last_file_name = None

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("Upload Image")
        st.caption("JPG  ·  JPEG  ·  PNG  ·  WEBP")

        uploaded_file = st.file_uploader(
            "Choose an image or drag it here",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        image = None

        if uploaded_file is not None:
            if uploaded_file.size > 10 * 1024 * 1024:
                st.error("Please choose an image smaller than 10 MB.")
            else:
                try:
                    image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
                    st.image(image, caption=uploaded_file.name, use_container_width=True)

                    # Remove an old result when a different image is selected
                    if st.session_state.last_file_name != uploaded_file.name:
                        st.session_state.scan_result = None
                        st.session_state.last_file_name = uploaded_file.name
                except Exception:
                    st.error("This image could not be opened. Please try another file.")

        scan_clicked = st.button(
            "Scan Image",
            use_container_width=True,
            disabled=(image is None)
        )

        if st.button("Clear Result", use_container_width=True):
            st.session_state.scan_result = None
            st.rerun()

        if scan_clicked and image is not None:
            with st.spinner("Scanning image... The first scan may take longer."):
                try:
                    result, score = detect_image(image)
                    st.session_state.scan_result = (result, score)
                except Exception as error:
                    st.session_state.scan_result = None
                    st.error("The image could not be scanned.")
                    st.caption("Please try again later. If this keeps happening, check the app logs.")
                    # Keep the technical message available for troubleshooting
                    st.code(str(error))

with right:
    with st.container(border=True):
        st.subheader("Scan Result")

        if st.session_state.scan_result is None:
            st.info("Ready to scan")
            st.write(
                "Upload an image on the left and click **Scan Image** "
                "to see the prediction and score here."
            )
        else:
            result, score = st.session_state.scan_result
            st.subheader(result)
            st.write("AI-generated score")
            st.progress(float(score))
            st.markdown(f"**{score * 100:.1f}%**")
            st.warning(
                "This is an estimate, not proof. AI detectors can make mistakes, "
                "especially with edited, compressed or unfamiliar images."
            )

st.markdown("---")

# Three simple steps
one, two, three = st.columns(3)

with one:
    st.caption("01")
    st.markdown("**Upload an image**")
    st.write("Choose a JPG, JPEG, PNG or WEBP image from your device.")

with two:
    st.caption("02")
    st.markdown("**Preview before scanning**")
    st.write("Check the image before sending it for analysis.")

with three:
    st.caption("03")
    st.markdown("**View the result**")
    st.write("See the model's prediction and AI-generated score.")

st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#9da7c8; font-size:12px;'>"
    "TruthLensAI · AI Image Detection</p>",
    unsafe_allow_html=True
)
