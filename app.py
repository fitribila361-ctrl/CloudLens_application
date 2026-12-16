import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

st.set_page_config(page_title="CloudLens", page_icon="☁️", layout="centered")

INFO_CUACA = {
    "Cumulus": {
        "judul": "Cumulus (Awan Gumpalan - Cuaca Cerah / Mulus)",
        "cuaca": "Umumnya menandakan cuaca cerah hingga berawan ringan yang cukup bersahabat.",
        "saran": "Cukup nyaman untuk beraktivitas di luar ruangan maupun menjemur pakaian. Tetap perhatikan saja kalau awannya mulai menebal dan menggelap.",
        "warna": "#4CAF50",
    },
    "Cirrus": {
        "judul": "Cirrus (Awan Serat Tipis Tinggi)",
        "cuaca": "Menunjukkan adanya awan tipis tinggi di langit; cuaca saat ini umumnya masih cerah, tetapi bisa menjadi tanda awal perubahan cuaca dalam beberapa jam ke depan.",
        "saran": "Aktivitas di luar masih bisa berjalan seperti biasa, namun ada baiknya sesekali memantau perkembangan langit bila awan mulai menebal.",
        "warna": "#2196F3",
    },
    "Stratus": {
        "judul": "Stratus (Awan Lapisan Mendung)",
        "cuaca": "Menandakan langit mendung berlapis yang berpotensi membawa gerimis atau hujan ringan.",
        "saran": "Sebaiknya bawa payung atau jas hujan ringan saat keluar rumah, serta mulai perhatikan barang atau jemuran yang ada di luar.",
        "warna": "#9E9E9E",
    },
    "Nimbus": {
        "judul": "Nimbus (Awan Hujan & Badai)",
        "cuaca": "Berkaitan dengan awan gelap tebal atau menjulang yang berpotensi memicu hujan lebat, petir, atau angin kencang.",
        "saran": "Lebih baik tingkatkan kewaspadaan, amankan barang di luar ruangan, dan tunda dulu kegiatan di luar yang belum mendesak sampai cuaca membaik.",
        "warna": "#F44336",
    },
}

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("cloudlens_export_fp16.pth", map_location=device)
    classes = ckpt["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, len(classes)),
    )
    state = {k: (v.float() if v.is_floating_point() else v)
             for k, v in ckpt["model_state"].items()}
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, classes, device, ckpt.get("img_size", 224)

@st.cache_resource
def get_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def predict(model, tensor, device):
    with torch.no_grad():
        out1 = model(tensor)
        out2 = model(torch.flip(tensor, dims=[3]))
        probs = torch.softmax((out1 + out2) / 2, dim=1)[0]
    return probs.cpu().numpy()

model, classes, device, img_size = load_model()
tf = get_transform(img_size)

st.title("☁️ CloudLens — Klasifikasi Awan & Info Cuaca")
st.caption("Unggah foto langit untuk mendapatkan prediksi jenis awan beserta saran cuaca.")

uploaded = st.file_uploader("Pilih gambar awan", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Gambar yang diunggah", use_column_width=True)

    tensor = tf(img).unsqueeze(0).to(device)
    probs = predict(model, tensor, device)
    idx = int(probs.argmax())
    conf = float(probs[idx]) * 100

    label = classes[idx]
    detail = INFO_CUACA[label]

    st.markdown(
        f"<div style='padding:16px;border-radius:12px;background:{detail['warna']}20;"
        f"border-left:6px solid {detail['warna']};'>"
        f"<h3 style='margin:0;color:{detail['warna']};'>{detail['judul']}</h3>"
        f"<p style='margin:4px 0 0 0;'>Keyakinan model: <b>{conf:.2f}%</b></p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Kondisi Cuaca")
    st.write(detail["cuaca"])

    st.subheader("Saran")
    st.write(detail["saran"])

    st.subheader("Probabilitas per Kelas")
    for cls, p in zip(classes, probs):
        st.progress(float(p), text=f"{cls}: {p*100:.2f}%")

    st.caption("Gambaran awal berbasis visual awan, bukan pengganti prakiraan resmi.")
