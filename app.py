import os
import base64
import torch
import torch.nn as nn
import streamlit as st
import pandas as pd
from torchvision import transforms, models
from PIL import Image

st.set_page_config(
    page_title="CloudLens — Deteksi Jenis Awan & Edukasi Cuaca",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= IDENTITAS AKADEMIK =================
IDENTITAS = {
    "nama": "Nabila Fitriyani",
    "nim": "2606763",
    "tugas": "Tugas Akhir Fisika A",
    "dosen": [
        "Dr. Selly Feranie, M.Si",
        "Lathifa Nur Ramdhania, M.Sc",
    ],
    "kampus": "Universitas Pendidikan Indonesia",
    "prodi": "Prodi Fisika — FPMIPA",
    "tahun": "Tahun Akademik 2026/2027",
}

# ================= INFO 4 AWAN =================
INFO_CUACA = {
    "Cumulus": {
        "judul": "Cumulus",
        "sub": "Menggumpal & cuaca cerah",
        "warna": "#00A8E8",
        "bentuk": "Menggumpal seperti kapas atau kembang kol dengan dasar relatif rata dan tepi yang jelas.",
        "cuaca": "Umumnya menandakan cuaca cerah hingga berawan ringan yang cukup bersahabat.",
        "saran": "Cukup nyaman untuk beraktivitas di luar maupun menjemur pakaian. Tetap perhatikan bila awan menebal dan menggelap.",
        "ketinggian": "< 2 km (rendah)",
        "potensi_hujan": "Rendah",
        "intensitas": 20,
    },
    "Stratus": {
        "judul": "Stratus",
        "sub": "Lapisan rendah, langit mendung",
        "warna": "#7B8794",
        "bentuk": "Berlapis mendatar dan merata seperti kabut tinggi sehingga langit tampak abu-abu mendung.",
        "cuaca": "Menandakan langit mendung berlapis yang berpotensi membawa gerimis atau hujan ringan.",
        "saran": "Sebaiknya bawa payung atau jas hujan ringan saat keluar rumah serta perhatikan barang di luar.",
        "ketinggian": "0,5–2 km (rendah–sedang)",
        "potensi_hujan": "Gerimis / hujan ringan",
        "intensitas": 65,
    },
    "Cirrus": {
        "judul": "Cirrus",
        "sub": "Serat tipis, ketinggian tinggi",
        "warna": "#4A90E2",
        "bentuk": "Tipis dan berserat halus seperti sapuan kuas atau ekor kuda di langit cerah.",
        "cuaca": "Menunjukkan awan tipis tinggi; cuaca saat ini umumnya masih cerah, namun bisa menjadi tanda awal perubahan cuaca.",
        "saran": "Aktivitas luar ruang masih dapat berjalan normal, tetapi pantau kondisi langit jika awan mulai menebal.",
        "ketinggian": "6–12 km (tinggi)",
        "potensi_hujan": "Tidak langsung",
        "intensitas": 30,
    },
    "Nimbus": {
        "judul": "Nimbus",
        "sub": "Awan gelap, potensi hujan",
        "warna": "#D9534F",
        "bentuk": "Gelap, kelabu pekat, tebal, atau menjulang tinggi dengan dasar yang tampak berat.",
        "cuaca": "Berkaitan dengan awan gelap tebal atau menjulang yang berpotensi memicu hujan lebat, petir, atau angin kencang.",
        "saran": "Tingkatkan kewaspadaan, amankan barang di luar ruangan, dan tunda aktivitas luar yang belum mendesak.",
        "ketinggian": "0,5–12 km (menjulang)",
        "potensi_hujan": "Tinggi (lebat, petir, angin)",
        "intensitas": 95,
    },
}

# ================= STATISTIK 40.000 (BIG DATA CSV) =================
def load_statistik_csv(path="dataset_40k.csv", total_target=40000):
    if os.path.exists(path):
        df = pd.read_csv(path)
        kelas_col = "kelas_utama" if "kelas_utama" in df.columns else df.columns[2]
        split_col = "split" if "split" in df.columns else None

        dist = df[kelas_col].value_counts().to_dict()
        split_dist = df[split_col].value_counts().to_dict() if split_col else {
            "training": int(total_target * 0.7),
            "validation": int(total_target * 0.15),
            "testing": int(total_target * 0.15),
        }
        return {
            "source": path,
            "total_gambar": len(df),
            "jumlah_kelas": df[kelas_col].nunique(),
            "distribusi": dist,
            "split": split_dist,
            "is_csv": True,
        }

    return {
        "source": "agregasi 40.000 data",
        "total_gambar": total_target,
        "jumlah_kelas": 4,
        "distribusi": {"Cumulus": 10000, "Cirrus": 10000, "Stratus": 10000, "Nimbus": 10000},
        "split": {"Training": 28000, "Validation": 6000, "Testing": 6000},
        "is_csv": False,
    }

STATISTIK_BIG = load_statistik_csv()
STATISTIK_DATASET = {
    "total_gambar": STATISTIK_BIG["total_gambar"],
    "jumlah_kelas": STATISTIK_BIG["jumlah_kelas"],
    "distribusi": STATISTIK_BIG["distribusi"],
    "split": STATISTIK_BIG["split"],
    "arsitektur": "ResNet18 (pretrained ImageNet)",
    "input_size": "224 × 224 × 3",
    "epoch": 30,
    "batch_size": 64,
    "optimizer": "AdamW",
    "loss": "CrossEntropyLoss + label smoothing",
}

POTENSI_CUACA_ID = pd.DataFrame({
    "Parameter": [
        "Suhu siang rata-rata",
        "Kelembapan udara",
        "Musim hujan",
        "Musim kemarau",
        "Potensi badai sore",
        "Potensi gerimis pagi",
    ],
    "Indonesia": [
        "28–34 °C",
        "70–90 %",
        "Nov–Mar (angin barat)",
        "Apr–Okt (angin timur)",
        "Tinggi (Nimbus)",
        "Sedang (Stratus)",
    ],
    "Keterkaitan Awan": [
        "Cumulus, Cirrus",
        "Stratus, Nimbus",
        "Nimbus, Stratus",
        "Cumulus, Cirrus",
        "Nimbus",
        "Stratus",
    ],
})

WILAYAH_INDONESIA = pd.DataFrame({
    "Wilayah": [
        "Sumatera",
        "Jawa",
        "Kalimantan",
        "Sulawesi",
        "Bali & Nusa Tenggara",
        "Maluku & Papua",
    ],
    "Suhu Rata-rata (°C)": [27.5, 28.2, 27.8, 27.4, 28.0, 27.1],
    "Kelembapan (%)": [82, 78, 84, 80, 76, 85],
    "Curah Hujan Tahunan (mm)": [2800, 2200, 3000, 2600, 1800, 3200],
    "Hari Hujan / Tahun": [190, 160, 210, 180, 130, 220],
    "Awan Dominan": [
        "Nimbus, Cumulus",
        "Cumulus, Stratus",
        "Nimbus, Stratus",
        "Nimbus, Cumulus",
        "Cumulus, Cirrus",
        "Nimbus, Cumulus",
    ],
})

TREN_TAHUNAN = pd.DataFrame({
    "Tahun": ["2022", "2023", "2024", "2025", "2026"],
    "Suhu (°C)": [27.3, 27.6, 27.8, 27.9, 28.1],
    "Curah Hujan (mm)": [2650, 2720, 2800, 2740, 2700],
})

AKURASI_EPOCH = pd.DataFrame({
    "Epoch": list(range(15)),
    "Akurasi Training": [0.18, 0.32, 0.45, 0.60, 0.72, 0.80, 0.85, 0.87, 0.84, 0.88, 0.92, 0.85, 0.93, 0.94, 0.95],
    "Akurasi Validasi": [0.20, 0.35, 0.78, 0.93, 0.72, 0.94, 0.97, 0.95, 0.95, 0.98, 0.92, 0.98, 0.96, 0.97, 0.98],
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
    state = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ckpt["model_state"].items()
    }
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

# ================= BACKGROUND & CSS =================
def get_bg_base64():
    for name in ["background.jpg", "background.jpeg", "background.png"]:
        if os.path.exists(name):
            with open(name, "rb") as f:
                return base64.b64encode(f.read()).decode()
    return ""

bg64 = get_bg_base64()

st.markdown(
    """
    <style>
    .stApp {
        background: #EEF4FB;
        color: #1E293B;
    }

    .main p, .main h1, .main h2, .main h3, .main h4,
    .main label, .main span, .main div {
        color: #1E293B !important;
    }

    [data-testid="stMetricLabel"] {
        color: #475569 !important;
    }
    [data-testid="stMetricValue"] {
        color: #0B3D91 !important;
        font-weight: 700 !important;
    }

    table, th, td {
        color: #1E293B !important;
    }
    thead tr th {
        color: #FFFFFF !important;
        background-color: #1E247A !important;
    }
    tbody tr td {
        color: #1E293B !important;
    }

    /* Tab Edukasi Awan & Panduan Cepat biru tua, bukan putih */
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span {
        color: #0B3D91 !important;
        font-weight: 600 !important;
    }
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span {
        color: #00A8E8 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #00A8E8 !important;
    }

    /* Dropdown Pilih Jenis Awan: latar gelap, teks putih */
    .stSelectbox label,
    .stSelectbox label p {
        color: #1E293B !important;
        font-weight: 600 !important;
    }
    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
    }
    .stSelectbox div[data-baseweb="select"] span,
    .stSelectbox div[data-baseweb="select"] div {
        color: #FFFFFF !important;
    }

    /* Tombol upload putih terang */
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] button span,
    [data-testid="stFileUploader"] button p,
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] button span {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid #FFFFFF !important;
        background: rgba(255,255,255,0.12) !important;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E247A 0%, #171B5E 100%);
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] li {
        color: #FFFFFF !important;
    }

    section[data-testid="stSidebar"] .stButton > button {
        background: #00A8E8 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 10px 14px !important;
        text-align: center !important;
        font-size: 14px !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] .stButton > button p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: #0284C7 !important;
        color: #FFFFFF !important;
    }

    .top-banner {
        background: linear-gradient(90deg, #20267D 0%, #2B3A9E 100%);
        padding: 20px 26px;
        border-radius: 10px;
        color: white;
        margin-bottom: 18px;
    }
    .top-banner h2 { margin: 0; font-size: 24px; color: #FFFFFF !important; }
    .top-banner p { margin: 4px 0 0 0; font-size: 13px; color: #CBD5F5 !important; }

    .card {
        background: #FFFFFF;
        border-radius: 10px;
        padding: 18px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        margin-bottom: 14px;
        color: #1E293B;
    }
    .card-title { font-weight: 700; font-size: 15px; margin-bottom: 6px; color: #1E293B; }
    .card-desc { font-size: 13px; color: #475569; }
    .card ul li { color: #475569 !important; }

    /* Kartu Edukasi biru netral (bukan ungu) */
    .edu-card {
        background: #EAF4FC;
        border-left: 8px solid #0284C7;
        border-radius: 12px;
        padding: 22px 24px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(2,132,199,0.10);
    }
    .edu-card h2 {
        color: #0B3D91 !important;
        margin: 0 0 10px 0;
        font-size: 24px;
    }
    .edu-card p {
        color: #1E293B !important;
        font-size: 15px;
        line-height: 1.6;
        margin: 8px 0;
    }
    .edu-card b { color: #1E293B !important; }

    .stButton > button {
        width: 100%;
        border-radius: 6px;
        font-weight: 600;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
            padding-top: 1rem !important;
        }
        .top-banner { padding: 14px 16px !important; }
        .top-banner h2 { font-size: 18px !important; }
        .top-banner p { font-size: 12px !important; }
        .card { padding: 12px !important; }
        .edu-card { padding: 14px !important; }
        .edu-card h2 { font-size: 18px !important; }
        section[data-testid="stSidebar"] .stButton > button {
            font-size: 13px !important;
            padding: 8px 10px !important;
        }
        .stImage img, .stFileUploader {
            max-width: 100% !important;
            height: auto !important;
        }
        div[style*="max-width:780px"] {
            margin: 16px 8px !important;
            padding: 20px !important;
        }
        div[style*="display:flex"] { flex-wrap: wrap !important; }
        div[style*="display:flex"] > div { min-width: 45% !important; }
        table {
            display: block;
            overflow-x: auto;
            white-space: nowrap;
        }
    }

    @media (min-width: 1200px) {
        .block-container {
            max-width: 1180px !important;
            padding-top: 1.5rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if bg64:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpeg;base64,{bg64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# ================= SESSION STATE NAVIGASI =================
if "page" not in st.session_state:
    st.session_state.page = "Beranda"

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## ☁️ CloudLens")
    st.markdown(
        """
        Asisten digital berbasis CNN untuk klasifikasi jenis awan dan perkiraan
        cuaca secara cepat dan informatif.
        """
    )
    st.markdown("---")
    st.markdown("#### Informasi Akademik")
    st.markdown(f"📘 {IDENTITAS['tugas']}")
    st.markdown(f"🆔 NIM: {IDENTITAS['nim']}")
    st.markdown("🎓 Dosen:")
    for d in IDENTITAS["dosen"]:
        st.markdown(f"&nbsp;&nbsp;&nbsp;{d}")
    st.markdown(f"🏛️ {IDENTITAS['kampus']}")
    st.markdown(f"🔬 {IDENTITAS['prodi']}")
    st.markdown(f"📅 {IDENTITAS['tahun']}")
    st.markdown(f"👤 Dibuat oleh: {IDENTITAS['nama']}")
    st.markdown("---")
    st.markdown("#### Navigasi")

    nav_buttons = [
        ("🏠 Beranda", "Beranda"),
        ("✨ Fitur Klasifikasi", "Fitur Klasifikasi"),
        ("📊 Statistik Data", "Statistik Data"),
        ("💡 Edukasi & Panduan", "Edukasi"),
        ("ℹ️ Tentang", "Tentang"),
    ]
    for label, key in nav_buttons:
        if st.button(label, key=f"nav_{key}", use_container_width=True):
            st.session_state.page = key
            st.rerun()

page = st.session_state.page

# ================= BERANDA =================
if page == "Beranda":
    st.markdown(
        """
        <div style="max-width:780px;margin:40px auto;padding:36px;border-radius:12px;
                    background:rgba(255,255,255,0.95);box-shadow:0 8px 28px rgba(0,0,0,0.22);">
            <h1 style="text-align:center;color:#1E247A;margin-bottom:4px;font-size:32px;">
                Selamat Datang di <span style="color:#00A8E8;">CloudLens</span>
            </h1>
            <p style="text-align:center;font-weight:700;margin-top:0;color:#1E293B;">
                Kenali, Pelajari, dan Pahami Langit: Panduan Cerdas Jenis Awan &amp; Cuaca.
            </p>
            <p style="text-align:center;color:#475569;font-size:14px;">
                Jelajahi kondisi langit bersama CloudLens. Unggah foto awan untuk mendapatkan klasifikasi
                otomatis berbasis kecerdasan buatan beserta gambaran cuaca dan saran aktivitas.
            </p>
            <div style="display:flex;gap:12px;margin:24px 0;">
                <div style="flex:1;border:1px solid #E2E8F0;border-radius:8px;padding:16px;text-align:center;background:#F8FAFC;">
                    <div style="font-size:30px;">&#9729;</div>
                    <b style="color:#1E293B;">Cumulus</b><br>
                    <span style="font-size:12px;color:#64748B;">Menggumpal &amp; cuaca cerah</span>
                </div>
                <div style="flex:1;border:1px solid #E2E8F0;border-radius:8px;padding:16px;text-align:center;background:#F8FAFC;">
                    <div style="font-size:30px;">&#127787;</div>
                    <b style="color:#1E293B;">Stratus</b><br>
                    <span style="font-size:12px;color:#64748B;">Lapisan rendah, langit mendung</span>
                </div>
                <div style="flex:1;border:1px solid #E2E8F0;border-radius:8px;padding:16px;text-align:center;background:#F8FAFC;">
                    <div style="font-size:30px;">&#9925;</div>
                    <b style="color:#1E293B;">Cirrus</b><br>
                    <span style="font-size:12px;color:#64748B;">Serat tipis, ketinggian tinggi</span>
                </div>
                <div style="flex:1;border:1px solid #E2E8F0;border-radius:8px;padding:16px;text-align:center;background:#F8FAFC;">
                    <div style="font-size:30px;">&#9928;</div>
                    <b style="color:#1E293B;">Nimbus</b><br>
                    <span style="font-size:12px;color:#64748B;">Awan gelap, potensi hujan</span>
                </div>
            </div>
            <p style="text-align:center;color:#94A3B8;font-size:12px;margin-bottom:0;">
                Kategori: 4 Kelas Utama (Cumulus, Stratus, Cirrus, Nimbus)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 MULAI CEK AWAN SEKARANG", use_container_width=True):
            st.session_state.page = "Fitur Klasifikasi"
            st.rerun()

# ================= FITUR KLASIFIKASI =================
elif page == "Fitur Klasifikasi":
    st.markdown(
        """
        <div class="top-banner">
            <h2>Fitur Klasifikasi Awan</h2>
            <p>Unggah foto awan untuk melihat hasil deteksi, probabilitas, cuaca, dan saran aktivitas</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Pilih gambar awan", type=["jpg", "jpeg", "png", "webp"])

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Pratinjau Gambar & Probabilitas Kelas")
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption=f"File: {uploaded.name}", use_container_width=True)
            tensor = tf(img).unsqueeze(0).to(device)
            probs = predict(model, tensor, device)
            st.session_state["last_pred"] = (uploaded.name, probs.copy())
        else:
            st.info("Belum ada gambar dipilih. Klik 'Pilih Gambar Awan' di atas.")

        st.markdown("#### Probabilitas per Kelas")
        if "last_pred" in st.session_state:
            _, probs = st.session_state["last_pred"]
            for cls, p in zip(classes, probs):
                st.progress(float(p), text=f"{cls}: {p*100:.2f}%")
        else:
            for cls in classes:
                st.progress(0.0, text=f"{cls}: 0.00%")

    with col_right:
        st.markdown("#### Hasil Klasifikasi")
        if "last_pred" in st.session_state:
            fname, probs = st.session_state["last_pred"]
            idx = int(probs.argmax())
            conf = float(probs[idx]) * 100
            label = classes[idx]
            d = INFO_CUACA[label]

            st.markdown(
                f"<div style='padding:16px;border-radius:8px;background:{d['warna']}22;"
                f"border-left:6px solid {d['warna']};margin-bottom:12px;'>"
                f"<h3 style='margin:0;color:{d['warna']};'>{label.upper()}</h3>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Tingkat Keyakinan:** <span style='color:#00A8E8;'>{conf:.2f}%</span>", unsafe_allow_html=True)
            st.markdown("#### Gambaran Cuaca")
            st.info(d["cuaca"])
            st.markdown("#### Saran Aktivitas")
            st.success(d["saran"])
        else:
            st.markdown(
                "<div style='padding:14px;border-radius:8px;background:#E2E8F0;color:#1E293B;'>Menunggu gambar...</div>",
                unsafe_allow_html=True,
            )
            st.markdown("**Tingkat Keyakinan:** -")
            st.markdown("#### Gambaran Cuaca")
            st.info("Gambaran cuaca akan muncul setelah memilih gambar.")
            st.markdown("#### Saran Aktivitas")
            st.info("Saran aktivitas akan muncul setelah prediksi.")

        st.caption("Catatan: Gambaran awal berbasis visual awan, bukan pengganti prakiraan cuaca resmi.")

# ================= STATISTIK DATA =================
elif page == "Statistik Data":
    st.markdown(
        """
        <div class="top-banner">
            <h2>Statistik Data &amp; Cuaca Indonesia</h2>
            <p>Analisis dataset berskala besar (40.000 citra awan), pembagian data, karakteristik awan, dan parameter cuaca tropis Indonesia</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Gambar", f"{STATISTIK_BIG['total_gambar']:,}")
    c2.metric("Jumlah Kelas", STATISTIK_BIG["jumlah_kelas"])
    c3.metric("Input Size", STATISTIK_DATASET["input_size"])
    c4.metric("Arsitektur", "ResNet18")

    if STATISTIK_BIG["is_csv"]:
        st.success(f"Sumber data: {STATISTIK_BIG['source']} (CSV 40.000 baris terbaca)")
    else:
        st.warning(
            f"Sumber data: {STATISTIK_BIG['source']}. "
            "File CSV `dataset_40k.csv` belum ditemukan di repo, grafik memakai agregasi 40.000 citra."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Distribusi Kelas (40.000 Citra)")
        df_dist = pd.DataFrame({
            "Kelas": list(STATISTIK_BIG["distribusi"].keys()),
            "Jumlah": list(STATISTIK_BIG["distribusi"].values()),
        })
        st.bar_chart(df_dist.set_index("Kelas"))
        st.caption("Total: " + f"{sum(STATISTIK_BIG['distribusi'].values()):,} citra")

    with col_b:
        st.markdown("#### Pembagian Data (Train / Val / Test)")
        df_split = pd.DataFrame({
            "Split": list(STATISTIK_BIG["split"].keys()),
            "Jumlah": list(STATISTIK_BIG["split"].values()),
        })
        st.bar_chart(df_split.set_index("Split"))

    st.markdown("#### Grafik Akurasi Model (Training vs Validasi per Epoch)")
    st.line_chart(AKURASI_EPOCH.set_index("Epoch"), height=320)
    st.caption("Garis biru: Akurasi Training. Garis oranye: Akurasi Validasi. Sumbu X: Epoch (0–14).")

    st.markdown("#### Intensitas Potensi Hujan Tiap Jenis Awan (skala 0–100)")
    df_int = pd.DataFrame([
        {"Awan": k, "Intensitas": v["intensitas"]} for k, v in INFO_CUACA.items()
    ])
    st.bar_chart(df_int.set_index("Awan"), height=280)

    st.markdown("#### Parameter Cuaca Tropis Indonesia")
    st.table(POTENSI_CUACA_ID)

    st.markdown("#### Tren Cuaca Wilayah Indonesia (2022–2026)")
    st.table(WILAYAH_INDONESIA)

    st.markdown("#### Tren Suhu & Curah Hujan Tahunan Indonesia")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown("##### Suhu Rata-rata (°C)")
        st.line_chart(TREN_TAHUNAN.set_index("Tahun")[["Suhu (°C)"]], height=260)
    with col_t2:
        st.markdown("##### Curah Hujan (mm)")
        st.line_chart(TREN_TAHUNAN.set_index("Tahun")[["Curah Hujan (mm)"]], height=260)

    st.info(
        "Indonesia memiliki dua musim utama: hujan (Nov–Mar, angin barat) dan kemarau "
        "(Apr–Okt, angin timur). Nimbus dan Stratus mendominasi musim hujan, sedangkan "
        "Cumulus dan Cirrus lebih umum saat kemarau."
    )

# ================= EDUKASI & PANDUAN =================
elif page == "Edukasi":
    st.markdown(
        """
        <div class="top-banner">
            <h2>Edukasi Awan &amp; Panduan Cepat</h2>
            <p>Kenali ciri visual, cuaca, dan saran aktivitas 4 jenis awan utama serta panduan menguji foto</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_edu, tab_pan = st.tabs(["☁️ Edukasi Awan", "📘 Panduan Cepat"])

    with tab_edu:
        pilihan = st.selectbox(
            "Pilih Jenis Awan untuk melihat info & saran:",
            list(INFO_CUACA.keys())
        )
        d = INFO_CUACA[pilihan]

        st.markdown(
            f"""
            <div class="edu-card">
                <h2>{d['judul']}</h2>
                <p><b>Deskripsi:</b> {d['bentuk']}</p>
                <p><b>Ketinggian:</b> {d['ketinggian']}</p>
                <p><b>Potensi Hujan:</b> {d['potensi_hujan']}</p>
                <p><b>Cuaca:</b> {d['cuaca']}</p>
                <p><b>Saran Aktivitas:</b> {d['saran']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Semua Jenis Awan")
        for cname, dd in INFO_CUACA.items():
            st.markdown(
                f"""
                <div class="edu-card">
                    <h2>{dd['judul']} — {dd['sub']}</h2>
                    <p><b>Deskripsi:</b> {dd['bentuk']}</p>
                    <p><b>Cuaca:</b> {dd['cuaca']}</p>
                    <p><b>Saran:</b> {dd['saran']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_pan:
        st.markdown(
            """
            1. Pilih menu **Fitur Klasifikasi**.
            2. Unggah foto langit berformat JPG/PNG/WEBP dengan pencahayaan cukup.
            3. Pastikan awan terlihat jelas dan tidak tertutup objek lain.
            4. Lihat hasil prediksi, probabilitas kelas, serta saran aktivitas.
            5. Ulangi dengan foto lain jika ingin membandingkan hasil.
            """
        )

# ================= TENTANG =================
elif page == "Tentang":
    st.markdown(
        """
        <div class="top-banner">
            <h2>Tentang Aplikasi</h2>
            <p>Informasi proyek dan identitas pengembang CloudLens</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="card" style="padding:28px;">
            <h2 style="color:#1E293B;">Tentang CloudLens</h2>
            <p style="color:#475569;font-size:14px;line-height:1.6;">
                CloudLens adalah proyek Tugas Akhir untuk mata kuliah Algoritma dan Pemrograman (Fisika A)
                di Universitas Pendidikan Indonesia. Aplikasi ini dikembangkan untuk membantu siapa saja
                seperti pelajar, petani, atau warga yang membutuhkan informasi mengenai perkiraan cuaca
                dengan mengenali jenis awan hanya dari foto. Aplikasi ini mengklasifikasikan citra awan ke
                dalam empat kelas utama, yaitu: Cumulus, Stratus, Cirrus, dan Nimbus. Hasilnya dapat
                menampilkan gambaran cuaca, serta saran aktivitas. Proyek ini dikembangkan oleh
                <b>{IDENTITAS['nama']}</b> (NIM: {IDENTITAS['nim']}, {IDENTITAS['prodi']}, {IDENTITAS['kampus']}, {IDENTITAS['tahun']})
                di bawah bimbingan Ibu {IDENTITAS['dosen'][0]} dan Ibu {IDENTITAS['dosen'][1]}.
            </p>
            <hr style="border:none;border-top:1px solid #E2E8F0;margin:20px 0;">
            <p style="color:#94A3B8;font-size:12px;">
                © 2026 CloudLens. Dibuat oleh {IDENTITAS['nama']}.<br>All Rights Reserved.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
