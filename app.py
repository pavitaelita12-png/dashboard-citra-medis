import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Medical Image Dashboard", page_icon="🩻", layout="wide")


# ---------- Fungsi bantu ----------
def load_image(file):
    """Baca file upload menjadi gambar grayscale."""
    data = np.frombuffer(file.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def sample_image():
    """Gambar contoh sintetis (mirip phantom) supaya bisa dicoba tanpa upload."""
    img = np.full((400, 400), 60, np.uint8)
    cv2.circle(img, (200, 200), 150, 110, -1)
    cv2.circle(img, (150, 170), 40, 160, -1)
    cv2.circle(img, (250, 230), 55, 90, -1)
    cv2.rectangle(img, (180, 120), (230, 150), 200, -1)
    return cv2.GaussianBlur(img, (7, 7), 0)


def add_noise(img, sigma=25):
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def to_png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


def plot_hist(img, title):
    fig, ax = plt.subplots(figsize=(4, 2.5))
    ax.hist(img.ravel(), bins=256, range=(0, 256), color="steelblue")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Intensitas")
    ax.set_ylabel("Jumlah piksel")
    fig.tight_layout()
    return fig


def show_result(original, processed):
    """Tampilan komparasi + histogram + metrik + tombol download."""
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(original, use_container_width=True, clamp=True)
    with col2:
        st.subheader("Processed Image")
        st.image(processed, use_container_width=True, clamp=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rata-rata (Original)", f"{original.mean():.1f}")
    m2.metric("Rata-rata (Processed)", f"{processed.mean():.1f}",
              f"{processed.mean() - original.mean():+.1f}")
    m3.metric("Kontras/Std (Original)", f"{original.std():.1f}")
    m4.metric("Kontras/Std (Processed)", f"{processed.std():.1f}",
              f"{processed.std() - original.std():+.1f}")

    st.subheader("Analisis Histogram")
    h1, h2 = st.columns(2)
    h1.pyplot(plot_hist(original, "Histogram Original"))
    h2.pyplot(plot_hist(processed, "Histogram Processed"))

    st.download_button("⬇️ Download hasil (PNG)", to_png_bytes(processed),
                       file_name="hasil_proses.png", mime="image/png")


# ---------- Sidebar ----------
st.sidebar.title("🩻 Menu")
menu = st.sidebar.radio("Pilih mode pemrosesan",
                        ["Brightness & Contrast",
                         "Histogram Equalization",
                         "Denoising Filter",
                         "About Me"])

if menu != "About Me":
    uploaded = st.sidebar.file_uploader("Upload citra medis", type=["jpg", "jpeg", "png"])
    use_sample = st.sidebar.checkbox("Pakai gambar contoh", value=False)

    if uploaded is not None:
        img = load_image(uploaded)
    elif use_sample:
        img = sample_image()
    else:
        img = None

# ---------- Halaman ----------
if menu == "About Me":
    st.title("👤 About Me")
    st.write("**Nama:** Pavita Early Elita")
    st.write("**NIM:** 24111500002")
    st.write("**Mata Kuliah:** Modalitas Citra Medis")
    st.write("**Topik:** A - Image Enhancement & Denoising")
    st.info("Dashboard ini memungkinkan pengguna mengunggah citra medis (X-Ray/CT/MRI), "
            "mengatur parameter pemrosesan, dan melihat hasilnya secara real-time.")

elif img is None:
    st.title("Dashboard Analisis Citra Medis")
    st.info("👈 Upload citra (JPG/PNG/JPEG) di sidebar, atau centang **Pakai gambar contoh**.")

elif menu == "Brightness & Contrast":
    st.title("☀️ Brightness & Contrast")
    contrast = st.sidebar.slider("Kontras (alpha)", 0.5, 3.0, 1.0, 0.1)
    brightness = st.sidebar.slider("Kecerahan (beta)", -100, 100, 0, 1)
    result = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)
    show_result(img, result)

elif menu == "Histogram Equalization":
    st.title("📊 Histogram Equalization")
    metode = st.sidebar.selectbox("Metode", ["Global (equalizeHist)", "CLAHE (adaptif)"])
    if metode.startswith("Global"):
        result = cv2.equalizeHist(img)
    else:
        clip = st.sidebar.slider("Clip limit", 1.0, 10.0, 2.0, 0.5)
        grid = st.sidebar.slider("Tile grid size", 2, 16, 8, 1)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
        result = clahe.apply(img)
    show_result(img, result)

elif menu == "Denoising Filter":
    st.title("🧹 Denoising Filter")
    noisy = st.sidebar.checkbox("Tambah noise buatan (untuk demo)", value=True)
    base = add_noise(img, st.sidebar.slider("Level noise (sigma)", 5, 60, 25)) if noisy else img

    jenis = st.sidebar.selectbox("Jenis filter", ["Gaussian", "Median", "Bilateral"])
    if jenis == "Gaussian":
        k = st.sidebar.slider("Ukuran kernel (ganjil)", 1, 21, 5, 2)
        sigma = st.sidebar.slider("Sigma", 0.0, 10.0, 1.5, 0.1)
        result = cv2.GaussianBlur(base, (k, k), sigma)
    elif jenis == "Median":
        k = st.sidebar.slider("Ukuran kernel (ganjil)", 1, 21, 5, 2)
        result = cv2.medianBlur(base, k)
    else:
        d = st.sidebar.slider("Diameter (d)", 1, 15, 9, 1)
        sc = st.sidebar.slider("Sigma color", 10, 200, 75, 5)
        ss = st.sidebar.slider("Sigma space", 10, 200, 75, 5)
        result = cv2.bilateralFilter(base, d, sc, ss)

    # Kalau noise ditambahkan, bandingkan noisy vs hasil filter
    show_result(base, result)
