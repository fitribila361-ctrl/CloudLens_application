import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="CloudLens — Deteksi Jenis Awan & Edukasi Cuaca",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= IDENTITAS =================
IDENTITAS = {
    "nama": "Nabila Fitriyani",
    "nim": "-",
    "prodi": "Teknik Informatika",
    "kampus": "-",
    "judul": "CloudLens — Deteksi Jenis Awan & Edukasi Cuaca",
}

# ================= INFO 4 AWAN =================
INFO_CUACA = {
    "Cumulus": {
        "judul": "Cumulus",
        "sub": "Awan Gumpalan — Cuaca Cerah / Mulus",
        "icon": "☁️",
        "cuaca": "Umumnya menandakan cuaca cerah hingga berawan ringan yang cukup bersahabat.",
        "saran": "Cukup nyaman untuk beraktivitas di luar ruangan maupun menjemur pakaian. Tetap perhatikan jika awan mulai menebal dan menggelap.",
        "warna": "#00A8E8",
        "ketinggian": "< 2 km (rendah)",
        "bentuk": "Gumpalan putih bergaris tegas",
        "potensi_hujan": "Rendah",
        "edukasi": "Cumulus terbentuk dari konveksi udara hangat yang naik pada siang hari. Awan ini sering menjadi latar langit cerah Indonesia di musim kemarau.",
    },
    "Stratus": {
        "judul": "Stratus",
        "sub": "Awan Lapisan Mendung",
        "icon": "🌫️",
        "cuaca": "Menandakan langit mendung berlapis yang berpotensi membawa gerimis atau hujan ringan.",
        "saran": "Sebaiknya bawa payung atau jas hujan ringan saat keluar rumah, serta perhatikan jemuran di luar.",
        "warna": "#7B8794",
        "ketinggian": "0,5–2 km (rendah–sedang)",
        "bentuk": "Lapisan mendung rata menutup langit",
        "potensi_hujan": "Gerimis / hujan ringan",
        "edukasi": "Stratus adalah awan rendah berlapis yang menutupi langit seperti selimut. Khas pagi di dataran tinggi seperti Bandung, Dieng, dan Bromo.",
    },
    "Cirrus": {
        "judul": "Cirrus",
        "sub": "Awan Serat Tipis Tinggi",
        "icon": "🌤️",
        "cuaca": "Menunjukkan awan tipis tinggi; cuaca umumnya masih cerah, tetapi bisa menjadi tanda awal perubahan cuaca dalam beberapa jam ke depan.",
        "saran": "Aktivitas luar tetap berjalan seperti biasa; pantau langit bila awan mulai menebal.",
        "warna": "#4A90E2",
        "ketinggian": "6–12 km (tinggi)",
        "bentuk": "Serat tipis halus seperti bulu",
        "potensi_hujan": "Tidak langsung",
        "edukasi": "Cirrus tersusun dari kristal es di ketinggian. Sering muncul sebelum perubahan massa udara, sehingga jadi indikator awal cuaca.",
    },
    "Nimbus": {
        "judul": "Nimbus",
        "sub": "Awan Hujan & Badai",
        "icon": "⛈️",
        "cuaca": "Berkaitan dengan awan gelap tebal atau menjulang yang berpotensi memicu hujan lebat, petir, atau angin kencang.",
        "saran": "Tingkatkan kewaspadaan, amankan barang di luar ruangan, dan tunda kegiatan luar yang belum mendesak.",
        "warna": "#D9534F",
        "ketinggian": "0,5–12 km (menjulang)",
        "bentuk": "Gelap tebal, menjulang, dasar rata",
        "potensi_hujan": "Tinggi (lebat, petir, angin)",
        "edukasi": "Nimbus (Cumulonimbus) adalah awan badai tropis yang membawa hujan lebat, kilat, dan angin kencang khas musim hujan Indonesia (Nov–Mar).",
    },
}

# ================= STATISTIK AWAN & CUACA INDONESIA =================
STATISTIK_DATASET = {
    "total_gambar": 1000,
    "jumlah_kelas": 4,
    "distribusi": {"Cumulus": 250, "Cirrus": 250, "Stratus": 250, "Nimbus": 250},
    "split": {"Train": 700, "Validation": 150, "Test": 150},
    "arsitektur": "ResNet18 (pretrained ImageNet)",
    "input_size": "224 × 224 × 3",
    "epoch": 30,
    "batch_size": 16,
    "optimizer": "AdamW",
    "loss": "CrossEntropyLoss + label smoothing",
}

KARAKTER_AWAN_ID = [
    {"Awan": "Cumulus", "Ketinggian": "< 2 km", "Bentuk": "Gumpalan putih", "Potensi Hujan": "Rendah", "Dampak Cuaca ID": "Cerah–berawan, musim kemarau", "Intensitas": 20},
    {"Awan": "Cirrus", "Ketinggian": "6–12 km", "Bentuk": "Serat tipis", "Potensi Hujan": "Tidak langsung", "Dampak Cuaca ID": "Cerah, penanda perubahan udara", "Intensitas": 30},
    {"Awan": "Stratus", "Ketinggian": "0,5–2 km", "Bentuk": "Lapisan mendung", "Potensi Hujan": "Gerimis / hujan ringan", "Dampak Cuaca ID": "Mendung pagi dataran tinggi", "Intensitas": 65},
    {"Awan": "Nimbus", "Ketinggian": "0,5–12 km", "Bentuk": "Gelap menjulang", "Potensi Hujan": "Tinggi (lebat, petir)", "Dampak Cuaca ID": "Hujan lebat, banjir, angin kencang", "Intensitas": 95},
]

POTENSI_CUACA_ID = pd.DataFrame({
    "Parameter": ["Suhu siang rata-rata", "Kelembapan udara", "Musim hujan", "Musim kemarau", "Potensi badai sore", "Potensi gerimis pagi"],
    "Indonesia": ["28–34 °C", "70–90 %", "Nov–Mar (angin barat)", "Apr–Okt (angin timur)", "Tinggi (Nimbus)", "Sedang (Stratus)"],
    "Keterkaitan Awan": ["Cumulus, Cirrus", "Stratus, Nimbus", "Nimbus, Stratus", "Cumulus, Cirrus", "Nimbus", "Stratus"],
})

# ================= LOAD MODEL =================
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
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model_state"].items()}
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

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## ☁️ CloudLens Portal")
    st.caption(f"Halo, {IDENTITAS['nama']} 👋")
    st.divider()
    menu = st.radio(
        "Navigasi",
        ["🏠 Beranda", "🔍 Klasifikasi Awan", "📊 Statistik & Cuaca", "📚 Edukasi Awan", "🧠 Arsitektur CNN", "👤 Identitas & Tentang"],
    )

# ================= BERANDA =================
if menu == "🏠 Beranda":
    st.title("☁️ CloudLens — Deteksi Jenis Awan & Edukasi Cuaca")
    st.write("Kenali awan di langit, pahami cuacanya, dan dapatkan saran aktivitas singkat untuk wilayah tropis Indonesia.")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    for col, (nama, info) in zip([c1, c2, c3, c4], INFO_CUACA.items()):
        with col:
            st.markdown(
                f"<div style='padding:14px;border-radius:12px;border:1px solid {info['warna']};background:{info['warna']}12;min-height:150px;'>"
                f"<h4 style='margin:0;color:{info['warna']};'>{info['icon']} {info['judul']}</h4>"
                f"<p style='margin:4px 0 6px 0;font-size:13px;'><b>{info['sub']}</b></p>"
                f"<p style='margin:0;font-size:13px;'>{info['cuaca']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.write("")
    st.subheader("Akses Cepat")
    a1, a2 = st.columns(2)
    with a1:
        st.info("**🔍 Klasifikasi Awan** — Unggah foto langit dan dapatkan prediksi 4 jenis awan.")
        st.info("**📊 Statistik & Cuaca** — Distribusi dataset dan parameter cuaca tropis Indonesia.")
    with a2:
        st.info("**📚 Edukasi Awan** — Pelajari ciri dan dampak tiap jenis awan.")
        st.info("**👤 Identitas & Tentang** — Profil pembuat dan keterangan aplikasi.")

    st.caption("Gunakan menu di sidebar kiri untuk membuka tiap fitur.")

# ================= KLASIFIKASI AWAN =================
elif menu == "🔍 Klasifikasi Awan":
    st.title("🔍 Klasifikasi Jenis Awan")
    st.caption("Unggah foto awan (jpg, jpeg, png, webp) untuk prediksi.")

    uploaded = st.file_uploader("Pilih gambar awan", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        col_img, col_res = st.columns([1, 1])
        img = Image.open(uploaded).convert("RGB")
        with col_img:
            st.image(img, caption="Gambar yang diunggah", use_container_width=True)

        tensor = tf(img).unsqueeze(0).to(device)
        probs = predict(model, tensor, device)
        idx = int(probs.argmax())
        conf = float(probs[idx]) * 100
        label = classes[idx]
        detail = INFO_CUACA[label]

        with col_res:
            st.markdown(
                f"<div style='padding:16px;border-radius:12px;background:{detail['warna']}20;border-left:6px solid {detail['warna']};'>"
                f"<h3 style='margin:0;color:{detail['warna']};'>{detail['icon']} {detail['judul']} — {detail['sub']}</h3>"
                f"<p style='margin:6px 0 0 0;'>Keyakinan model: <b>{conf:.2f}%</b></p>"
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

        st.caption("Hasil prediksi bersifat gambaran awal berbasis visual awan, bukan pengganti prakiraan resmi.")

# ================= STATISTIK & CUACA =================
elif menu == "📊 Statistik & Cuaca":
    st.title("📊 Statistik Dataset & Cuaca Indonesia")

    st.subheader("Distribusi Dataset Awal")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Gambar", STATISTIK_DATASET["total_gambar"])
    c2.metric("Jumlah Kelas", STATISTIK_DATASET["jumlah_kelas"])
    c3.metric("Input Size", STATISTIK_DATASET["input_size"])
    c4.metric("Arsitektur", "ResNet18")

    df_dist = pd.DataFrame({
        "Kelas": list(STATISTIK_DATASET["distribusi"].keys()),
        "Jumlah": list(STATISTIK_DATASET["distribusi"].values()),
    })
    st.bar_chart(df_dist.set_index("Kelas"))

    st.subheader("Pembagian Data")
    st.bar_chart(pd.DataFrame(STATISTIK_DATASET["split"], index=["Jumlah"]).T)

    st.subheader("Karakteristik Awan & Dampak Cuaca di Indonesia")
    df_awan = pd.DataFrame(KARAKTER_AWAN_ID)
    st.table(df_awan.drop(columns=["Intensitas"]))
    st.bar_chart(df_awan.set_index("Awan")["Intensitas"])

    st.subheader("Parameter Cuaca Tropis Indonesia")
    st.table(POTENSI_CUACA_ID)

    st.info("Indonesia memiliki dua musim utama: hujan (Nov–Mar, angin barat) dan kemarau (Apr–Okt, angin timur). Nimbus dan Stratus mendominasi musim hujan, sedangkan Cumulus dan Cirrus lebih umum saat kemarau.")

    st.subheader("Parameter Training")
    st.table(pd.DataFrame([
        ("Arsitektur", STATISTIK_DATASET["arsitektur"]),
        ("Epoch", STATISTIK_DATASET["epoch"]),
        ("Batch Size", STATISTIK_DATASET["batch_size"]),
        ("Optimizer", STATISTIK_DATASET["optimizer"]),
        ("Loss", STATISTIK_DATASET["loss"]),
    ], columns=["Parameter", "Nilai"]))

# ================= EDUKASI AWAN =================
elif menu == "📚 Edukasi Awan":
    st.title("📚 Edukasi 4 Jenis Awan")
    st.caption("Ringkasan ciri, potensi hujan, dan dampak cuaca tiap jenis awan.")

    for cname, d in INFO_CUACA.items():
        with st.expander(f"{d['icon']} {d['judul']} — {d['sub']}", expanded=True):
            st.markdown(
                f"<div style='padding:12px;border-radius:10px;background:{d['warna']}15;border-left:5px solid {d['warna']};'>"
                f"<p style='margin:0;'><b>Ketinggian:</b> {d['ketinggian']}</p>"
                f"<p style='margin:4px 0 0 0;'><b>Bentuk:</b> {d['bentuk']}</p>"
                f"<p style='margin:4px 0 0 0;'><b>Potensi Hujan:</b> {d['potensi_hujan']}</p>"
                f"<p style='margin:8px 0 0 0;'>{d['edukasi']}</p>"
                f"<p style='margin:8px 0 0 0;'><b>Cuaca:</b> {d['cuaca']}</p>"
                f"<p style='margin:4px 0 0 0;'><b>Saran:</b> {d['saran']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

# ================= ARSITEKTUR CNN =================
elif menu == "🧠 Arsitektur CNN":
    st.title("🧠 Arsitektur CNN yang Digunakan")
    st.code(
        """
Input (3 × 224 × 224)
  │
  ▼
ResNet18 Backbone (pretrained ImageNet)
  ├── Conv2d 7×7, 64, stride 2
  ├── MaxPool 3×3, stride 2
  ├── 4 Stage Residual Block (64 → 128 → 256 → 512)
  └── Global Average Pooling (512-d)
  │
  ▼
Custom Head
  ├── Dropout(0.4)
  └── Linear(512 → 4)
  │
  ▼
Output: Softmax 4 kelas (Cirrus, Cumulus, Nimbus, Stratus)
        """.strip(),
        language="text",
    )

    total_params = sum(p.numel() for p in model.parameters())
    st.write(f"Total parameter: **{total_params:,}**")

    layers = [{"Layer": name, "Tipe": type(module).__name__} for name, module in model.named_children()]
    st.table(pd.DataFrame(layers))

# ================= IDENTITAS & TENTANG =================
elif menu == "👤 Identitas & Tentang":
    st.title("👤 Identitas Pembuat & Tentang Aplikasi")

    st.subheader("Identitas")
    st.table(pd.DataFrame([
        ("Nama", IDENTITAS["nama"]),
        ("NIM", IDENTITAS["nim"]),
        ("Program Studi", IDENTITAS["prodi"]),
        ("Kampus", IDENTITAS["kampus"]),
        ("Judul Proyek", IDENTITAS["judul"]),
    ], columns=["Field", "Keterangan"]))

    st.subheader("Tentang Aplikasi")
    st.write(
        "CloudLens adalah aplikasi web berbasis Computer Vision untuk mengklasifikasikan 4 jenis awan utama "
        "(Cumulus, Stratus, Cirrus, Nimbus) menggunakan model CNN ResNet18 yang dilatih dengan PyTorch. "
        "Aplikasi menampilkan hasil prediksi beserta confidence score, probabilitas tiap kelas, informasi cuaca "
        "tropis Indonesia, serta saran aktivitas singkat."
    )

    st.subheader("Panduan Singkat")
    st.markdown(
        """
        1. Buka menu **🔍 Klasifikasi Awan**.
        2. Unggah foto langit berformat jpg/png/webp.
        3. Model akan menampilkan jenis awan, confidence, dan saran cuaca.
        4. Lihat **📊 Statistik & Cuaca** untuk data distribusi dan parameter iklim tropis Indonesia.
        5. Buka **📚 Edukasi Awan** untuk mempelajari ciri tiap jenis awan.
        """
    )

    st.caption("Model: ResNet18 PyTorch | UI: Streamlit | Dataset: CCSN 4 Kelas")
