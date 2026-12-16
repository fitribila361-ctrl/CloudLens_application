import os
import base64
import torch
import torch.nn as nn
import streamlit as st
import pandas as pd
from torchvision import transforms, models
from PIL import Image
st.markdown(
    """
    <style>
    /* Background utama */
    .stApp {
        background: #EEF4FB;
    }

    /* Sidebar biru gelap */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E247A 0%, #171B5E 100%);
    }

    /* Teks umum di sidebar jadi putih, KECUALI tombol */
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] li {
        color: #FFFFFF !important;
    }

    /* Tombol navigasi di sidebar */
    section[data-testid="stSidebar"] .stButton > button {
        background: #00A8E8 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 10px 12px !important;
        text-align: center !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: #0284C7 !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] .stButton > button p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Banner atas */
    .top-banner {
        background: linear-gradient(90deg, #20267D 0%, #2B3A9E 100%);
        padding: 20px 26px;
        border-radius: 10px;
        color: white;
        margin-bottom: 18px;
    }
    .top-banner h2 { margin: 0; font-size: 24px; color: #FFFFFF; }
    .top-banner p { margin: 4px 0 0 0; font-size: 13px; color: #CBD5F5; }

    /* Kartu umum */
    .card {
        background: #FFFFFF;
        border-radius: 10px;
        padding: 18px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        margin-bottom: 14px;
    }
    .card-title { font-weight: 700; font-size: 15px; margin-bottom: 6px; color: #1E293B; }
    .card-desc { font-size: 13px; color: #475569; }

    /* Tombol umum di konten utama */
    .stButton > button {
        width: 100%;
        border-radius: 6px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
