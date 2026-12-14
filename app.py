# -*- coding: utf-8 -*-
"""Prototipe antarmuka web klasifikasi modus penipuan pesan WhatsApp (versi deploy).

Model dimuat dari:
  1. folder lokal ./model_indobert bila ada (untuk uji di komputer sendiri), atau
  2. repositori model Hugging Face Hub yang namanya diatur lewat secret/variabel
     MODEL_REPO (contoh: "namaakun/indobert-modus-penipuan-wa").
Jika repositori model dibuat privat, tambahkan juga secret HF_TOKEN (token baca).

Prototipe ini hanya media demonstrasi, bukan sistem deteksi siap pakai.
"""
import json
import os
import re

import streamlit as st
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_LOKAL = os.path.join(DIR, "model_indobert")

RE_URL = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(com|id|co\.id|net|org|ly|me|xyz|site)\S*)")
RE_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D\U00002B00-\U00002BFF]")
RE_SPASI = re.compile(r"\s+")

torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))


def ambil_setelan(nama, bawaan=None):
    """Baca dari st.secrets (Streamlit Cloud) lalu variabel lingkungan."""
    try:
        if nama in st.secrets:
            return st.secrets[nama]
    except Exception:  # tidak ada secrets.toml saat dijalankan lokal
        pass
    return os.environ.get(nama, bawaan)


def bersihkan_indobert(teks):
    # Sama dengan pembersihan dasar pada notebook IndoBERT (asumsi B6)
    teks = str(teks).lower()
    teks = RE_URL.sub(" ", teks)
    teks = RE_EMOJI.sub(" ", teks)
    return RE_SPASI.sub(" ", teks).strip()


class IndoBERTKlasifikasi(nn.Module):
    """Arsitektur sama dengan pelatihan: encoder IndoBERT + Linear di atas [CLS]."""

    def __init__(self, config, n_kelas):
        super().__init__()
        # from_config: struktur dibuat tanpa mengunduh bobot dasar indobenchmark
        self.encoder = AutoModel.from_config(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, n_kelas)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(out.last_hidden_state[:, 0]))


def folder_model():
    if os.path.exists(os.path.join(FOLDER_LOKAL, "model.safetensors")):
        return FOLDER_LOKAL
    repo = ambil_setelan("MODEL_REPO")
    if not repo:
        st.error("Model tidak ditemukan. Isi secret MODEL_REPO dengan nama repositori model "
                 "di Hugging Face Hub, atau letakkan folder model_indobert di samping app.py.")
        st.stop()
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, token=ambil_setelan("HF_TOKEN"))


@st.cache_resource(show_spinner="Memuat model IndoBERT (sekali saja)...")
def muat_model():
    d = folder_model()
    meta = json.load(open(os.path.join(d, "label.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(d)
    config = AutoConfig.from_pretrained(d)
    # Struktur dibuat di perangkat "meta" (tanpa memori) lalu bobot langsung dipasang,
    # sehingga puncak memori saat memuat sekitar 1,1 GB, bukan 1,7 GB.
    with torch.device("meta"):
        model = IndoBERTKlasifikasi(config, len(meta["labels"]))
    model.load_state_dict(load_file(os.path.join(d, "model.safetensors")), assign=True)
    emb = model.encoder.embeddings  # buffer non-persisten yang tidak ikut tersimpan
    emb.position_ids = torch.arange(config.max_position_embeddings).expand((1, -1))
    emb.token_type_ids = torch.zeros((1, config.max_position_embeddings), dtype=torch.long)
    sisa = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if sisa:
        raise RuntimeError(f"Bobot belum termuat: {sisa}")
    model.eval()
    return tok, model, meta


def klasifikasi(teks, tok, model, meta):
    enc = tok(bersihkan_indobert(teks), truncation=True, max_length=meta["max_len"],
              padding="max_length", return_tensors="pt")
    with torch.inference_mode():
        prob = torch.softmax(model(enc["input_ids"], enc["attention_mask"]), dim=-1)[0]
    return sorted(zip(meta["labels"], prob.tolist()), key=lambda x: -x[1])


st.set_page_config(page_title="Klasifikasi Modus Penipuan WhatsApp", page_icon="🔎")
st.title("Klasifikasi Modus Penipuan Pesan WhatsApp")
st.caption("Prototipe demonstrasi hasil penelitian (IndoBERT hasil fine-tuning). "
           "Bukan sistem deteksi siap pakai.")

tok, model, meta = muat_model()

teks = st.text_area("Tempel teks pesan WhatsApp:", height=180)
if st.button("Klasifikasikan", type="primary"):
    if not teks.strip():
        st.warning("Teks pesan masih kosong.")
    else:
        hasil = klasifikasi(teks, tok, model, meta)
        label, skor = hasil[0]
        st.subheader(f"Prediksi: {label}")
        st.metric("Confidence score", f"{skor * 100:.1f}%")
        st.write("Probabilitas tiap kelas:")
        for l, p in hasil:
            st.progress(min(max(p, 0.0), 1.0), text=f"{l}: {p * 100:.1f}%")
        st.info("Confidence score adalah probabilitas softmax model, bukan jaminan kebenaran. "
                "Model dilatih pada 301 data latih (dari 431 data) dengan beberapa kelas yang sangat kecil.")

st.caption("Teks yang dimasukkan hanya diproses untuk klasifikasi dan tidak disimpan oleh aplikasi ini.")
