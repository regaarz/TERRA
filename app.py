# -*- coding: utf-8 -*-
"""
Terra - Irigasi tetes cerdas untuk petani kecil (IoT + AI), by Tim Four of a Kind
ESP32 (soil moisture + DHT11) <-> MQTT <-> Streamlit (model ML di sini).

Halaman:
    Monitoring : dashboard nilai sensor dan status perangkat (dari MQTT)
    Monitoring : dashboard sensor + prediksi model + keputusan pompa (dari MQTT)
    Asisten    : tanya-jawab dengan LLM (opsional) tentang hasil model
    Kontrol    : tombol bulat ON/OFF kipas & pompa, batas suhu, PWM dan durasi pompa (dikirim ke ESP32 lewat MQTT)

Folder:
    app.py (satu berkas berisi logika inti + tampilan), train_model.py, requirements.txt
    models/tanihemat_model.pkl   (dibuat oleh train_model.py)
    Image/Dashboard.png          (opsional)

Jalankan:  streamlit run app.py
Pengaturan koneksi MQTT ada di panel "Koneksi MQTT" (bawaan bisa diisi lewat variabel lingkungan
TANIHEMAT_MQTT_HOST, TANIHEMAT_MQTT_PORT, TANIHEMAT_MQTT_PREFIX, TANIHEMAT_MQTT_USER, TANIHEMAT_MQTT_PWD).
"""
import json
import math
import os
import random
import base64
import socket
import threading
import time
import types
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

# ============================================================
# LOGIKA INTI (konstanta, prediksi, keputusan pompa, simulator, jembatan MQTT)
# ============================================================
WIB = timezone(timedelta(hours=7))

# ---------------- Kelas & rencana pompa ----------------
CLASSES = ["Sangat Kering", "Agak Kering", "Cukup", "Terlalu Basah"]
FEATURES_DEFAULT = ["soil_pct", "temperature", "humidity", "vpd"]
CONFIDENCE_THRESHOLD = 0.60           # di bawah ini => "Tidak yakin", pompa tidak dinyalakan

# Nilai awal, ubah setelah uji alat. "Terlalu Basah" dikunci 0 (tidak pernah menyiram).
PUMP_PLAN = {
    "Sangat Kering": {"pwm": 100, "durasi_s": 10},
    "Agak Kering":   {"pwm": 60,  "durasi_s": 8},
    "Cukup":         {"pwm": 0,   "durasi_s": 0},
    "Terlalu Basah": {"pwm": 0,   "durasi_s": 0},
}
COOLDOWN_S = 240                       # masa resap: jeda minimal antar penyiraman (4 menit)
JAM_MALAM_MULAI, JAM_MALAM_SELESAI = 18, 5   # 18.00 - 05.00 WIB: tidak menyiram
DATA_KEDALUWARSA_S = 15                # data sensor lebih tua dari ini dianggap tidak segar
MAKS_DURASI_S = 30                     # batas atas durasi satu perintah pompa (pengaman)
SUHU_BATAS = (25.0, 30.0)              # rentang input suhu kipas; HARUS sama dengan SUHU_BATAS_MIN/MAKS di firmware ESP32
KIPAS_MIN_SELISIH = 1.0                # suhu_maks harus minimal sekian derajat di atas suhu_min (histeresis)
DHT_PAKAI_ULANG_S = 60                 # saat DHT11 error, suhu/kelembapan valid terakhir dipakai ulang maksimal sekian detik
DEMO_PERCEPAT = 5                      # percepatan dinamika tanah pada mode demo

# Tabel acuan (sama dengan collect_data.py)
BATAS_SK, BATAS_SK_VPD, BATAS_AK, BATAS_C, VPD_GESER = 25.0, 30.0, 50.0, 75.0, 1.2

RENTANG = {"soil_pct": (0, 100), "temperature": (0, 60), "humidity": (0, 100)}


def _benar(v):
    return str(v).strip().lower() in ("1", "true", "on", "nyala", "hidup")


def parse_status(d):
    """Laporan status dari ESP32: {"kipas":0|1,"mode_kipas":"auto|manual","pompa_pwm":0-100}. None bila kosong/rusak."""
    if not isinstance(d, dict):
        return None
    out = {}
    if "kipas" in d:
        out["kipas"] = _benar(d["kipas"])
    if str(d.get("mode_kipas", "")).lower() in ("auto", "manual"):
        out["mode_kipas"] = str(d["mode_kipas"]).lower()
    try:
        if "pompa_pwm" in d:
            out["pompa_pwm"] = max(0, min(100, int(d["pompa_pwm"])))
    except (TypeError, ValueError):
        pass
    return out or None


def kipas_payload(mode, suhu_min, suhu_max, state=None):
    """Bangun & validasi perintah kipas. Kembalikan (payload, pesan_error).
    Batas suhu selalu disertakan agar ESP32 tetap punya ambang saat berpindah mode."""
    try:
        lo, hi = float(suhu_min), float(suhu_max)
    except (TypeError, ValueError):
        return None, "Suhu min dan maks harus berupa angka."
    a, b = SUHU_BATAS
    if not (a <= lo <= b and a <= hi <= b):
        return None, f"Suhu harus di antara {a:.0f} dan {b:.0f} °C."
    if hi - lo < KIPAS_MIN_SELISIH:
        return None, f"Suhu maks harus minimal {KIPAS_MIN_SELISIH:.0f} °C di atas suhu min (supaya kipas tidak hidup-mati terus)."
    if mode == "auto":
        return {"mode": "auto", "suhu_min": lo, "suhu_max": hi}, ""
    if mode == "manual" and state in ("on", "off"):
        return {"mode": "manual", "state": state, "suhu_min": lo, "suhu_max": hi}, ""
    return None, "Mode kipas tidak dikenali."


def pompa_payload(pwm, durasi_s):
    """Perintah pompa dengan batas pengaman: pwm 0-100, durasi 0-MAKS_DURASI_S detik."""
    pwm = max(0, min(100, int(pwm)))
    durasi = max(0, min(MAKS_DURASI_S, int(durasi_s)))
    if pwm == 0:
        durasi = 0
    return {"pwm": pwm, "durasi_s": durasi}


# ---------------- Fungsi bantu ----------------
def hitung_vpd(suhu, rh):
    """Vapor Pressure Deficit (kPa) dari suhu (C) dan kelembapan relatif (%)."""
    es = 0.6108 * math.exp(17.27 * suhu / (suhu + 237.3))
    return es * (1 - rh / 100.0)


def label_tabel(soil_pct, vpd):
    """Kelas menurut tabel acuan (dipakai bila model ML belum ada)."""
    batas_sk = BATAS_SK_VPD if vpd >= VPD_GESER else BATAS_SK
    if soil_pct < batas_sk:
        return "Sangat Kering"
    if soil_pct < BATAS_AK:
        return "Agak Kering"
    if soil_pct < BATAS_C:
        return "Cukup"
    return "Terlalu Basah"


def sekarang_wib(jam_paksa=None):
    """Waktu WIB dari jam server. jam_paksa (0-23) dipakai untuk demo aturan malam."""
    now = datetime.now(WIB)
    if jam_paksa is not None:
        now = now.replace(hour=int(jam_paksa), minute=0, second=0, microsecond=0)
    return now


def is_malam(now):
    return now.hour >= JAM_MALAM_MULAI or now.hour < JAM_MALAM_SELESAI


def parse_sensor(d):
    """Dict dari ESP32 -> dict bersih, atau None bila tidak valid. Menerima temp/hum atau temperature/humidity."""
    if not isinstance(d, dict):
        return None
    try:
        soil = float(d["soil_pct"])
        temp = float(d["temp"] if "temp" in d else d["temperature"])
        hum = float(d["hum"] if "hum" in d else d["humidity"])
    except (KeyError, TypeError, ValueError):
        return None
    out = {"soil_pct": soil, "temperature": temp, "humidity": hum}
    for k, (lo, hi) in RENTANG.items():
        v = out[k]
        if math.isnan(v) or not (lo <= v <= hi):
            return None
    return out


# ---------------- Model ----------------
def load_bundle(path):
    """Muat bundle hasil train_model.py. Kembalikan (bundle_atau_None, pesan)."""
    from pathlib import Path
    p = Path(path)
    if not p.is_file():
        return None, f"Berkas model belum ada: {p}"
    try:
        import joblib
        b = joblib.load(p)
    except Exception as e:  # file rusak, versi sklearn beda, dll.
        return None, f"Model gagal dimuat ({type(e).__name__}: {e})"
    b, pesan = _kenali_model(b, p)
    if b is None:
        return None, pesan
    kelas = {str(c) for c in getattr(b["pipeline"], "classes_", [])}
    if kelas and not kelas <= set(CLASSES):
        return None, (f"Kelas model {sorted(kelas)} berbeda dari kelas aplikasi {list(CLASSES)}; "
                      "model ini bukan klasifikasi kelas tanah.")
    return b, ""


KELAS_SUHU = ("Dingin", "Normal", "Panas")
ALIAS_FITUR = {"soil": "soil_pct", "tanah": "soil_pct", "kelembapan_tanah": "soil_pct", "soil_moisture": "soil_pct",
               "suhu": "temperature", "temp": "temperature", "suhu_udara": "temperature",
               "hum": "humidity", "rh": "humidity", "kelembapan": "humidity", "kelembapan_udara": "humidity"}


class _Cabang:
    """Satu keluaran dari estimator multi-output, diperlakukan seperti estimator biasa."""
    def __init__(self, est, idx):
        self.est, self.idx = est, idx
        self.classes_ = est.classes_[idx]
        for a in ("feature_names_in_", "n_features_in_"):
            if hasattr(est, a):
                setattr(self, a, getattr(est, a))

    def predict_proba(self, X):
        return self.est.predict_proba(X)[self.idx]


SINONIM_SUHU = {"dingin": "Dingin", "cold": "Dingin", "low": "Dingin", "rendah": "Dingin", "sejuk": "Dingin",
                "normal": "Normal", "sedang": "Normal", "medium": "Normal", "ideal": "Normal",
                "panas": "Panas", "hot": "Panas", "high": "Panas", "tinggi": "Panas"}


def label_suhu(c, semua=()):
    """Ubah label kelas suhu model (Dingin/cold/0, ...) menjadi Dingin/Normal/Panas. None bila tidak dikenal."""
    c = str(c).strip()
    if c.lower() in SINONIM_SUHU:
        return SINONIM_SUHU[c.lower()]
    urut = sorted(str(x) for x in semua)
    if len(urut) == 3 and c in urut and set(urut) <= {"0", "1", "2", "0.0", "1.0", "2.0"}:
        return KELAS_SUHU[urut.index(c)]
    return None


def _jenis_kelas(est):
    k = [str(c) for c in getattr(est, "classes_", [])]
    if k and set(k) <= set(CLASSES):
        return "tanah"
    if k and all(label_suhu(c, k) for c in k):
        return "suhu"
    return None


def _semua_estimator(b):
    """Kumpulkan estimator (bernama) dari objek/dict/tuple, termasuk model multi-output."""
    if isinstance(b, dict):
        kand = [(str(k), v) for k, v in b.items()]
    elif isinstance(b, (list, tuple)):
        kand = [(f"m{i}", v) for i, v in enumerate(b)]
    else:
        kand = [("model", b)]
    hasil = []
    for k, v in kand:
        if not hasattr(v, "predict_proba"):
            continue
        kls = getattr(v, "classes_", None)
        if isinstance(kls, list) and kls and not isinstance(kls[0], (str, int, float)):   # multi-output
            for n in range(len(kls)):
                hasil.append((k, _Cabang(v, n)))
        else:
            hasil.append((k, v))
    return hasil


def _fitur_cabang(b, nama, est, jenis):
    """Daftar fitur untuk satu cabang: dari dict bila ada, lalu dari estimator, lalu tebakan urutan standar."""
    semua = ["soil_pct", "temperature", "humidity", "vpd"]
    if isinstance(b, dict):
        kunci = ("suhu", "temp") if jenis == "suhu" else ("soil", "tanah")
        for k, v in b.items():
            kl = str(k).lower()
            if isinstance(v, (list, tuple)) and v and any(x in kl for x in kunci) and \
                    any(x in kl for x in ("fit", "feat", "col", "input")):
                return [str(x) for x in v], False
        for k in ("features", "fitur", "feature_names", "feature_cols", "columns"):
            if isinstance(b.get(k), (list, tuple)) and b[k] and jenis != "suhu":
                return [str(x) for x in b[k]], False
    nm = getattr(est, "feature_names_in_", None)
    if nm is not None:
        return [str(x) for x in nm], True
    n = int(getattr(est, "n_features_in_", 1))
    if jenis == "suhu" and n == 1:
        return ["temperature"], False
    return semua[:n], False


def _lengkapi_paket(b, p):
    """Paket berformat {pipeline, features, ...}: cari juga cabang suhu (di nilai dict lain, estimator lain, atau multi-output)."""
    bun = dict(b)
    info = dict(bun.get("info") or {})
    est = bun["pipeline"]
    nama_asli = type(est).__name__.replace("Classifier", "")
    kls = getattr(est, "classes_", None)
    isi = []
    if isinstance(kls, list) and kls and not isinstance(kls[0], (str, int, float)):      # satu model, dua keluaran
        cab = [_Cabang(est, i) for i in range(len(kls))]
        isi = [f"keluaran {i}: {[str(c) for c in e.classes_]}" for i, e in enumerate(cab)]
        t = next((e for e in cab if _jenis_kelas(e) == "tanah"), None)
        sh = next((e for e in cab if _jenis_kelas(e) == "suhu"), None)
        if t is not None:
            bun["pipeline"] = t
            bun["classes"] = [str(c) for c in t.classes_]
        if sh is not None and not bun.get("suhu"):
            f2, n2 = _fitur_cabang(b, "suhu", sh, "suhu")
            bun["suhu"] = {"pipeline": sh, "features": f2, "tanpa_nama": not n2, "classes": [str(c) for c in sh.classes_]}
    else:
        isi = [f"pipeline: {[str(c) for c in (kls if kls is not None else [])]}"]
    if not (isinstance(bun.get("suhu"), dict) and "pipeline" in bun["suhu"]):
        bun.pop("suhu", None)
        cari = None
        for k, v in b.items():                                                    # nilai berupa dict {pipeline/model, features}
            if isinstance(v, dict) and k not in ("info", "metrics"):
                e2 = next((v[x] for x in ("pipeline", "model", "clf", "estimator") if hasattr(v.get(x), "predict_proba")), None)
                if e2 is not None:
                    isi.append(f"{k}.model: {[str(c) for c in getattr(e2, 'classes_', [])]}")
                    if _jenis_kelas(e2) == "suhu":
                        ft = next((v[x] for x in ("features", "fitur", "columns") if isinstance(v.get(x), (list, tuple))), None)
                        cari = (e2, [str(x) for x in ft], False) if ft else (e2, *_fitur_cabang(b, k, e2, "suhu"))
        if cari is None:
            for k, e in _semua_estimator(b):                                      # estimator lain di paket yang sama
                if e is bun["pipeline"] or isinstance(e, _Cabang):
                    continue
                isi.append(f"{k}: {[str(c) for c in getattr(e, 'classes_', [])]}")
                if _jenis_kelas(e) == "suhu":
                    cari = (e, *_fitur_cabang(b, k, e, "suhu"))
                    break
        if cari is not None:
            e2, ft, dengan_nama = cari
            bun["suhu"] = {"pipeline": e2, "features": list(ft), "tanpa_nama": not dengan_nama,
                           "classes": [str(c) for c in e2.classes_]}
    info.setdefault("model", nama_asli)
    info.setdefault("dilatih", datetime.fromtimestamp(Path(p).stat().st_mtime, WIB).strftime("%Y-%m-%d %H:%M"))
    info.setdefault("n_baris", "?"); info.setdefault("n_sesi", "?"); info.setdefault("sumber_data", "berkas luar")
    info["isi"] = isi + [f"kunci berkas: {list(b.keys())}"]
    if bun.get("suhu") and "+ suhu" not in str(info["model"]):
        info["model"] = f"{info['model']} + suhu"
    bun["info"] = info
    bun.setdefault("classes", [str(c) for c in getattr(bun["pipeline"], "classes_", [])])
    return bun


def _kenali_model(b, p):
    """Terima estimator polos, dict (kunci bebas), tuple, atau model dua cabang (tanah + suhu). -> (bundle, pesan)."""
    if isinstance(b, dict) and "pipeline" in b and "features" in b:
        return _lengkapi_paket(b, p), ""
    ests = _semua_estimator(b)
    if not ests:
        isi = f"dict dengan kunci {list(b.keys())}" if isinstance(b, dict) else f"objek {type(b).__name__}"
        return None, f"Berkas model tidak berisi estimator yang punya predict_proba ({isi})."
    scaler = None
    if isinstance(b, dict):
        for k in ("scaler", "preprocessor", "scaler_X"):
            if hasattr(b.get(k), "transform"):
                scaler = b[k]
                break
    tanah = next(((k, e) for k, e in ests if _jenis_kelas(e) == "tanah"), None)
    suhu = next(((k, e) for k, e in ests if _jenis_kelas(e) == "suhu"), None)
    if tanah is None:
        if suhu is not None:
            return None, "Model hanya berisi cabang suhu (Dingin/Normal/Panas); cabang kelas tanah tidak ditemukan."
        tanah = ests[0]            # kelas tak dikenal: biarkan pemeriksaan kelas di load_bundle memberi pesan
    nama, est = tanah
    isi_model = [f"{k}: {[str(c) for c in getattr(e, 'classes_', [])]}" for k, e in ests]
    if scaler is not None and not hasattr(est, "steps") and not isinstance(est, _Cabang):
        from sklearn.pipeline import Pipeline
        est = Pipeline([("scaler", scaler), ("model", est)])
    bun = _bungkus_model(est, p)
    bun["info"]["isi"] = isi_model
    fitur, dengan_nama = _fitur_cabang(b, nama, est, "tanah")
    bun["features"], bun["tanpa_nama"] = fitur, not dengan_nama
    if suhu is not None:
        f2, n2 = _fitur_cabang(b, suhu[0], suhu[1], "suhu")
        bun["suhu"] = {"pipeline": suhu[1], "features": f2, "tanpa_nama": not n2,
                       "classes": [str(c) for c in suhu[1].classes_]}
        bun["info"]["model"] = bun["info"]["model"] + " + suhu"
    if isinstance(b, dict) and isinstance(b.get("metrics"), dict):
        bun["metrics"] = b["metrics"]
    return bun, ""


def _bungkus_model(model, p):
    """Bungkus estimator scikit-learn polos menjadi bundle yang dipahami aplikasi."""
    semua = ["soil_pct", "temperature", "humidity", "vpd"]
    nama = getattr(model, "feature_names_in_", None)
    if nama is not None:
        fitur, dengan_nama = [str(x) for x in nama], True
    else:
        n = int(getattr(model, "n_features_in_", 1))
        fitur, dengan_nama = semua[:n], False      # urutan: soil_pct, temperature, humidity, vpd
    baris = 0
    try:
        baris = int(model.tree_.n_node_samples[0])
    except Exception:
        pass
    waktu = datetime.fromtimestamp(Path(p).stat().st_mtime, WIB).strftime("%Y-%m-%d %H:%M")
    return {"pipeline": model, "features": fitur, "classes": [str(c) for c in model.classes_], "tanpa_nama": not dengan_nama,
            "metrics": {}, "info": {"model": type(model).__name__.replace("Classifier", ""), "dilatih": waktu,
                                    "n_baris": baris or "?", "n_sesi": "?", "sumber_data": "berkas luar",
                                    "berkas": Path(p).name}}


def _proba(b, fitur):
    """predict_proba satu cabang. Nama fitur boleh memakai alias (suhu, soil, hum...). -> (probabilitas, urutan kelas)."""
    import pandas as pd
    cols = list(b["features"])
    nilai = [fitur[ALIAS_FITUR.get(c.lower(), c)] if ALIAS_FITUR.get(c.lower(), c) in fitur else None for c in cols]
    hilang = [c for c, v in zip(cols, nilai) if v is None]
    if hilang:
        raise ValueError(f"Fitur model tidak tersedia di aplikasi: {hilang}")
    X = [nilai] if b.get("tanpa_nama") else pd.DataFrame([nilai], columns=cols)
    est = b["pipeline"]
    return est.predict_proba(X)[0], [str(c) for c in est.classes_]


def predict(bundle, soil_pct, temperature, humidity, ambang=CONFIDENCE_THRESHOLD):
    """Prediksi kelas. bundle=None => tabel acuan (bukan ML)."""
    vpd = hitung_vpd(temperature, humidity)
    if bundle is None:
        label = label_tabel(soil_pct, vpd)
        probs = {c: (1.0 if c == label else 0.0) for c in CLASSES}
        conf, sumber = 1.0, "tabel"
    else:
        import pandas as pd
        fitur = {"soil_pct": soil_pct, "temperature": temperature, "humidity": humidity, "vpd": vpd}
        p, urut = _proba(bundle, fitur)
        probs = {c: 0.0 for c in CLASSES}
        for k, v in zip(urut, p):
            probs[str(k)] = float(v)
        label = max(probs, key=probs.get)
        conf, sumber = probs[label], "model"
    hasil = {
        "label": label, "conf": conf, "probs": probs, "vpd": vpd, "sumber": sumber,
        "status": "tidak_yakin" if conf < ambang else "ok",
    }
    if bundle is not None and bundle.get("suhu"):
        try:
            ps, kls = _proba(bundle["suhu"], fitur)
            idx = int(max(range(len(ps)), key=lambda i: ps[i]))
            lab = label_suhu(kls[idx], kls) or str(kls[idx])
            hasil["suhu"] = {"label": lab, "conf": float(ps[idx]), "kipas_on": lab == "Panas"}
        except Exception as e:                      # cabang suhu rusak tidak boleh mematikan cabang tanah
            hasil["suhu_err"] = f"{type(e).__name__}: {e}"
    return hasil


# ---------------- Keputusan pompa ----------------
def decide_pump(pred, now, last_water_ts, t_now=None):
    """
    Keputusan pompa SETELAH prediksi. Aturan di sini hanya boleh MENAHAN penyiraman,
    tidak mengubah kelas hasil model.
    Kembalikan dict: pwm, durasi_s, boleh (bool), alasan, ditahan (None|'tidak_yakin'|'kelas'|'malam'|'resap').
    """
    t_now = time.time() if t_now is None else t_now
    nol = {"pwm": 0, "durasi_s": 0, "boleh": False}
    if pred["status"] == "tidak_yakin":
        return {**nol, "ditahan": "tidak_yakin",
                "alasan": f"Keyakinan {pred['conf']*100:.0f}% di bawah ambang "
                          f"{CONFIDENCE_THRESHOLD*100:.0f}%: pompa tidak dinyalakan."}
    rencana = PUMP_PLAN[pred["label"]]
    if rencana["pwm"] == 0:
        ket = "pompa dikunci" if pred["label"] == "Terlalu Basah" else "tidak perlu menyiram"
        return {**nol, "ditahan": "kelas", "alasan": f"Kelas {pred['label']}: {ket}."}
    if is_malam(now):
        return {**nol, "ditahan": "malam",
                "alasan": f"Malam hari ({JAM_MALAM_MULAI}.00-0{JAM_MALAM_SELESAI}.00 WIB): penyiraman ditahan."}
    sisa = COOLDOWN_S - (t_now - last_water_ts) if last_water_ts else 0
    if sisa > 0:
        return {**nol, "ditahan": "resap",
                "alasan": f"Masa resap: tunggu {sisa:.0f} detik lagi sebelum menyiram."}
    return {"pwm": rencana["pwm"], "durasi_s": rencana["durasi_s"], "boleh": True, "ditahan": None,
            "alasan": f"Kelas {pred['label']}: siram PWM {rencana['pwm']}% selama {rencana['durasi_s']} detik."}


# ---------------- Simulator ----------------
def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Simulator:
    """Tanah mengering pelan; pompa menaikkan soil_pct; kipas menurunkan suhu. Satu langkah = 2 detik."""
    TICK_S = 2.0

    def __init__(self, soil=15.0, temp=28.0, hum=65.0, seed=None):
        self.soil, self.temp, self.hum = float(soil), float(temp), float(hum)
        self.rng = random.Random(seed)
        self.pwm = 0
        self.sisa_tick = 0
        self.pwm_now = 0          # PWM yang berlaku pada langkah terakhir

    def pump(self, pwm, durasi_s):
        self.pwm = int(pwm)
        self.sisa_tick = int(round(durasi_s / self.TICK_S))

    def step(self, percepat=1.0, kipas=False):
        r = self.rng
        self.soil -= (0.03 + abs(r.gauss(0, 0.01))) * percepat
        if self.sisa_tick > 0:
            self.pwm_now = self.pwm
            self.soil += 0.06 * self.pwm          # 100% selama 10 detik (5 langkah) menaikkan sekitar 30 poin
            self.sisa_tick -= 1
            if self.sisa_tick == 0:
                self.pwm = 0
        else:
            self.pwm_now = 0
        self.soil = _clamp(self.soil + r.gauss(0, 0.15), 0, 100)
        self.temp = _clamp(self.temp + (-0.4 if kipas else 0.12) + r.gauss(0, 0.08), 22, 40)
        self.hum = _clamp(self.hum + r.gauss(0, 0.4), 40, 95)
        # DHT11 membaca bilangan bulat
        return {"soil_pct": round(self.soil, 1), "temperature": float(round(self.temp)),
                "humidity": float(round(self.hum))}


# ---------------- Antarmuka perangkat: MQTT asli dan demo ----------------
class MqttBridge:
    """
    ESP32 -> Streamlit   <awalan>/sensor : {"soil_pct":..,"temp":..,"hum":..}
    ESP32 -> Streamlit   <awalan>/status : {"kipas":0|1,"mode_kipas":"auto|manual","pompa_pwm":0-100}
    Streamlit -> ESP32   <awalan>/pompa  : {"pwm":0-100,"durasi_s":n}                       (tidak retained)
    Streamlit -> ESP32   <awalan>/kipas  : {"mode":"auto","suhu_min":..,"suhu_max":..}      (retained)
                                           {"mode":"manual","state":"on|off","suhu_min":..,"suhu_max":..}
    Berjalan di thread latar (paho loop_start); aman dibaca dari Streamlit lewat snapshot().
    """
    demo = False

    def __init__(self, host, port, prefix, user="", password="", transport="tcp"):
        self.host, self.port = host, int(port)
        self.transport = transport if transport in ("tcp", "websockets") else "tcp"
        base = prefix.rstrip("/")
        self.topic_sensor, self.topic_status = f"{base}/sensor", f"{base}/status"
        self.topic_pompa, self.topic_kipas = f"{base}/pompa", f"{base}/kipas"
        self.user, self.password = user, password
        self.lock = threading.Lock()
        self.latest, self.latest_ts = None, 0.0
        self.status, self.status_ts = None, 0.0
        self.history = deque(maxlen=300)
        self.connected = False
        self.error = ""
        self.last_water_ts = 0.0
        self.n_diterima = 0
        self.n_ditolak = 0
        self.dht_error_ts, self.dht_error_n = 0.0, 0
        self._client = None
        self.events = deque(maxlen=30)      # jejak kejadian koneksi (untuk Diagnostik)
        self.waktu_esp = ""                  # jam WIB dari ESP32 (NTP), bila dikirim

    def _ev(self, teks):
        with self.lock:
            self.events.appendleft(f"{datetime.now(WIB).strftime('%H:%M:%S')}  {teks}")

    # --- penanganan pesan (dipisah supaya bisa diuji tanpa paho) ---
    @staticmethod
    def _json(payload):
        try:
            return json.loads(payload.decode("utf-8", errors="ignore") if isinstance(payload, bytes) else payload)
        except Exception:
            return None

    @staticmethod
    def _angka(v):
        try:
            x = float(v)
            return None if math.isnan(x) else x
        except (TypeError, ValueError):
            return None

    def _dht_error(self, d):
        """ESP32 melaporkan DHT11 gagal baca: temp/hum berisi teks (mis. "error"), soil_pct tetap angka valid.
        Kembalikan True bila pesan ditangani (dipakai ulang suhu/kelembapan terakhir atau hanya dicatat)."""
        if not isinstance(d, dict) or "soil_pct" not in d:
            return False
        t, h = d.get("temp", d.get("temperature")), d.get("hum", d.get("humidity"))
        if self._angka(t) is not None and self._angka(h) is not None:
            return False                       # DHT normal
        soil = self._angka(d["soil_pct"])
        if soil is None or not (0 <= soil <= 100):
            return False
        now = time.time()
        with self.lock:
            self.dht_error_ts, self.dht_error_n = now, self.dht_error_n + 1
            w = d.get("waktu")
            self.waktu_esp = str(w)[:25] if w else self.waktu_esp
            if self.latest is not None and now - self.latest_ts <= DHT_PAKAI_ULANG_S:
                r = {**self.latest, "soil_pct": soil, "dht_ok": False}     # tanah baru, suhu/kelembapan lama
                self.latest, self.latest_ts = r, now
                self.history.append({**r, "ts": now})
                self.n_diterima += 1
        return True

    def dht_error_umur(self):
        """Detik sejak laporan error DHT terakhir; None bila belum pernah."""
        with self.lock:
            return None if not self.dht_error_ts else time.time() - self.dht_error_ts

    def handle_message(self, payload):
        d = self._json(payload)
        if self._dht_error(d):
            return True
        r = parse_sensor(d)
        with self.lock:
            if r is None:
                self.n_ditolak += 1
                return False
            self.n_diterima += 1
            self.latest, self.latest_ts = r, time.time()
            self.history.append({**r, "ts": self.latest_ts})
            w = d.get("waktu") if isinstance(d, dict) else None
            self.waktu_esp = str(w)[:25] if w else ""
        return True

    def handle_status(self, payload):
        st_ = parse_status(self._json(payload))
        if st_ is None:
            return False
        with self.lock:
            self.status = {**(self.status or {}), **st_}
            self.status_ts = time.time()
        return True

    def snapshot(self):
        """(bacaan_terakhir_atau_None, umur_detik_atau_None)."""
        with self.lock:
            if self.latest is None:
                return None, None
            return dict(self.latest), time.time() - self.latest_ts

    def get_status(self):
        """(status_atau_None, umur_detik_atau_None)."""
        with self.lock:
            if self.status is None:
                return None, None
            return dict(self.status), time.time() - self.status_ts

    def riwayat(self):
        with self.lock:
            return list(self.history)

    # --- paho ---
    def start(self):
        import paho.mqtt.client as mqtt
        cid = f"tanihemat-app-{random.randint(0, 0xFFFFFF):06x}"    # client_id kosong ditutup paksa oleh broker publik
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, transport=self.transport)   # paho-mqtt >= 2.0
        except AttributeError:
            client = mqtt.Client(client_id=cid, transport=self.transport)                                      # paho-mqtt 1.x
        if self.port in (8883, 8884):
            client.tls_set()                                  # port aman (TLS), mis. WebSocket aman 8884
        if self.user:
            client.username_pw_set(self.user, self.password)

        def on_connect(c, userdata, *args):
            rc = args[1] if len(args) >= 2 else 0       # v2: (flags, reason_code, props) ; v1: (flags, rc)
            gagal = getattr(rc, "is_failure", None)
            ok = (not gagal) if gagal is not None else (rc == 0)
            with self.lock:
                self.connected = bool(ok)
                self.error = "" if ok else f"Ditolak broker (kode {rc})"
            self._ev(f"on_connect rc={rc} ok={ok}")
            if ok:
                c.subscribe([(self.topic_sensor, 0), (self.topic_status, 0)])

        def on_disconnect(c, userdata, *args):
            with self.lock:
                self.connected = False
            self._ev(f"on_disconnect {[str(x) for x in args]}")

        def on_connect_fail(c, userdata):
            self._ev("on_connect_fail (TCP/handshake gagal)")
            with self.lock:
                self.connected = False
                self.error = (f"Tidak bisa menyambung ke {self.host}:{self.port} ({self.transport}). "
                              "Port mungkin diblokir jaringan, coba transport WebSocket (port 8884).")

        def on_message(c, userdata, msg):
            if msg.topic == self.topic_status:
                self.handle_status(msg.payload)
            else:
                self.handle_message(msg.payload)

        client.on_connect, client.on_disconnect, client.on_message = on_connect, on_disconnect, on_message
        client.on_connect_fail = on_connect_fail

        def on_log(c, userdata, level, buf):
            if level >= 4 or str(buf).startswith(("Sending CONNECT", "Received CONNACK", "Received SUBACK", "Received DISCONNECT")):
                self._ev(f"log: {buf}")

        client.on_log = on_log
        client.reconnect_delay_set(min_delay=1, max_delay=10)
        self._ev(f"start: menyambung ke {self.host}:{self.port} ({self.transport})")
        try:
            client.connect_async(self.host, self.port, keepalive=30)
            client.loop_start()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self._ev(f"start GAGAL: {self.error}")
            return
        self._client = client

    def _publish(self, topic, payload, retain=False):
        if self._client is None or not self.connected:
            return False, "Belum terhubung ke broker MQTT."
        teks = json.dumps(payload)
        info = self._client.publish(topic, teks, qos=1, retain=retain)
        if info.rc == 0:
            return True, f"Terkirim ke {topic}: {teks}"
        return False, f"Gagal mengirim (kode {info.rc})."

    def publish_pompa(self, pwm, durasi_s):
        payload = pompa_payload(pwm, durasi_s)
        ok, pesan = self._publish(self.topic_pompa, payload)
        if ok and payload["pwm"] > 0:
            self.last_water_ts = time.time()
        return ok, pesan

    def publish_kipas(self, mode, suhu_min, suhu_max, state=None):
        payload, err = kipas_payload(mode, suhu_min, suhu_max, state)
        if payload is None:
            return False, err
        return self._publish(self.topic_kipas, payload, retain=True)

    def stop(self):
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass


class DemoBridge:
    """Pengganti MqttBridge tanpa ESP32: data simulasi + kipas/pompa tiruan. Antarmukanya sama."""
    demo = True

    def __init__(self, soil=10.0):
        self.lock = threading.RLock()
        self.connected, self.error = True, ""
        self.topic_sensor = self.topic_status = self.topic_pompa = self.topic_kipas = "(demo)"
        self.n_ditolak = 0
        self.reset(soil)

    def reset(self, soil=10.0):
        with self.lock:
            self.sim = Simulator(soil=soil)
            self.history = deque(maxlen=300)
            self.latest, self.latest_ts, self._last_step = None, 0.0, 0.0
            self.kipas_mode, self.kipas_state, self.kipas_on = "auto", "off", False
            self.suhu_min, self.suhu_max = 26.0, 29.0
            self.last_water_ts = 0.0
            self.n_diterima = 0

    def _step_once(self):
        if self.kipas_mode == "manual":
            self.kipas_on = self.kipas_state == "on"
        elif self.sim.temp >= self.suhu_max:
            self.kipas_on = True
        elif self.sim.temp <= self.suhu_min:
            self.kipas_on = False
        r = self.sim.step(DEMO_PERCEPAT, kipas=self.kipas_on)
        self.latest, self.latest_ts = r, time.time()
        self.history.append({**r, "ts": self.latest_ts})
        self.n_diterima += 1

    def _tick(self):
        now = time.time()
        if self.latest is None:
            self._step_once()
            self._last_step = now
            return
        n = int((now - self._last_step) // Simulator.TICK_S)
        if n > 0:
            for _ in range(min(n, 3)):
                self._step_once()
            self._last_step = now

    def snapshot(self):
        with self.lock:
            self._tick()
            return dict(self.latest), time.time() - self.latest_ts

    def get_status(self):
        with self.lock:
            return {"kipas": self.kipas_on, "mode_kipas": self.kipas_mode, "pompa_pwm": self.sim.pwm_now}, 0.0

    def riwayat(self):
        with self.lock:
            return list(self.history)

    def dht_error_umur(self):
        return None

    def publish_pompa(self, pwm, durasi_s):
        p = pompa_payload(pwm, durasi_s)
        with self.lock:
            self.sim.pump(p["pwm"], p["durasi_s"])
            if p["pwm"] > 0:
                self.last_water_ts = time.time()
        return True, f"[demo] Pompa PWM {p['pwm']}% selama {p['durasi_s']} detik."

    def publish_kipas(self, mode, suhu_min, suhu_max, state=None):
        payload, err = kipas_payload(mode, suhu_min, suhu_max, state)
        if payload is None:
            return False, err
        with self.lock:
            self.suhu_min, self.suhu_max = payload["suhu_min"], payload["suhu_max"]
            self.kipas_mode = payload["mode"]
            if payload["mode"] == "manual":
                self.kipas_state = payload["state"]
        return True, f"[demo] Kipas: {json.dumps(payload)}"

    def stop(self):
        pass

# Akses lewat `core.nama` (nama ruang yang sama dengan modul tani_core terdahulu)
core = types.SimpleNamespace(**{k: v for k, v in list(globals().items()) if not k.startswith("__")})

BASE_DIR = Path(__file__).resolve().parent
MODEL_KANDIDAT = [BASE_DIR / "models" / "model_gabungan.joblib", BASE_DIR / "models" / "tanihemat_model.pkl", BASE_DIR / "model_soil.joblib",
                  BASE_DIR / "models" / "model_soil.joblib"]
MODEL_PATH = next((m for m in MODEL_KANDIDAT if m.is_file()), MODEL_KANDIDAT[0])
TARGET_BARIS, TARGET_SESI = 150, 6

NAMA_APP = "Terra"
KEPANJANGAN = "Tani Efisien Responsif Ramah Air"      # ubah di sini bila ingin kepanjangan lain
NAMA_TIM = "Four of a Kind"
SLOGAN = "Small Changes, Save the Future"
st.set_page_config(page_title=f"{NAMA_APP} — Irigasi Tetes Cerdas", page_icon="🌱",
                   layout="wide", initial_sidebar_state="collapsed")

# Warna per kelas: (latar, garis, teks, warna batang)
WARNA = {
    "Sangat Kering": ("#FCE9E4", "#F3C4BA", "#8A2A15", "#D9482B"),
    "Agak Kering":   ("#FFF4D6", "#F0DCA0", "#6B4A0E", "#B7791F"),
    "Cukup":         ("#E3F5EA", "#BFE3CE", "#1F6B45", "#2F855A"),
    "Terlalu Basah": ("#E4EEFB", "#BCD3F0", "#1D4E89", "#378ADD"),
    "Tidak yakin":   ("#F0F3E4", "#DCE3C8", "#56644A", "#858F6F"),
}

# ============================================================
# GAYA (CSS)
# ============================================================
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{ --ink:#1F2D12; --ink-soft:#56644A; --g:#4F7A0A; --g-dark:#3B5D08; --g-soft:#F0F7D9;
       --line:#DCE8BE; --amber:#B7791F; --amber-soft:#FFF4D6; --coral:#D9482B; --coral-soft:#FCE9E4; }
html, body, [class*="css"], .stMarkdown, button, input, textarea{
  font-family:'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container{ padding-top:1.2rem; padding-bottom:3rem; max-width:1180px; }
#MainMenu, footer, header[data-testid="stHeader"]{ visibility:hidden; height:0; }

.t-hero{ background:linear-gradient(135deg,#27400A 0%,#4F7A0A 55%,#8DB81C 100%); color:#fff; border-radius:22px;
  padding:44px 44px 40px; margin:14px 0 26px; position:relative; overflow:hidden; }
.t-hero:after{ content:""; position:absolute; right:-70px; top:-70px; width:300px; height:300px;
  border-radius:50%; background:rgba(255,255,255,.07); }
.t-hero:before{ content:""; position:absolute; right:90px; bottom:-110px; width:220px; height:220px;
  border-radius:50%; background:rgba(255,255,255,.06); }
.t-eyebrow{ letter-spacing:.14em; font-size:12px; font-weight:700; opacity:.8; text-transform:uppercase; }
.t-hero h1{ color:#fff; font-size:48px; line-height:1.08; margin:8px 0 12px; font-weight:800; letter-spacing:-.02em; }
.t-hero p{ color:rgba(255,255,255,.93); font-size:17px; max-width:680px; line-height:1.6; margin:0 0 20px; }
.t-pill{ display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
  padding:6px 14px; border-radius:999px; font-size:13px; font-weight:600; margin:0 8px 8px 0; }
.t-copy{ position:relative; z-index:2; max-width:640px; }
.t-mascot{ position:absolute; right:44px; top:50%; transform:translateY(-50%); z-index:2; text-align:center; width:250px; }
.t-mascot img{ width:230px; height:auto; display:block; margin:0 auto; filter:drop-shadow(0 10px 14px rgba(0,0,0,.28)); }
@keyframes t-float{ 0%,100%{ transform:translateY(0) rotate(-1.5deg);} 50%{ transform:translateY(-10px) rotate(1.5deg);} }
.t-mascot img{ animation:t-float 2.6s ease-in-out infinite; }
[data-testid="stSidebar"], [data-testid="collapsedControl"]{ display:none !important; }
[data-testid="stSidebar-old"]{ background:linear-gradient(180deg,#27400A 0%,#3B5D08 100%) !important; border-right:0; }
[data-testid="stSidebar"] *{ color:#F0F7D9; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{ padding-top:1.2rem; }
.sb-brand{ text-align:center; padding:4px 0 14px; }
.sb-brand .t-spr{ width:115px; height:110px; background-size:1035px 110px; margin:0 auto 6px; animation:t-spr-sm 1.35s steps(9) infinite; filter:drop-shadow(0 6px 8px rgba(0,0,0,.3)); }
@keyframes t-spr-sm{ from{ background-position:0 0; } to{ background-position:-1035px 0; } }
.sb-brand b{ display:block; font-size:24px; color:#fff !important; letter-spacing:.02em; }
.sb-brand i{ display:block; font-size:12px; color:#CFE19A !important; margin-top:2px; }
.sb-foot{ font-size:11.5px; color:#CFE19A !important; text-align:center; margin-top:18px; line-height:1.5; }
.t-spr{ width:230px; height:221px; margin:0 auto; background-size:2070px 221px; background-repeat:no-repeat; filter:drop-shadow(0 10px 14px rgba(0,0,0,.28)); animation:t-spr 1.35s steps(9) infinite; }
@keyframes t-spr{ from{ background-position:0 0; } to{ background-position:-2070px 0; } }
@media (prefers-reduced-motion: reduce){ .t-mascot img{ animation:none; } }
.t-mascot span{ display:inline-block; margin-top:4px; background:rgba(255,255,255,.95); color:#1F2D12; font-weight:700; font-size:13.5px;
  padding:6px 14px; border-radius:999px; box-shadow:0 4px 12px rgba(0,0,0,.18); }
@media (min-width: 901px){ .t-hero:has(.t-mascot) .t-copy{ max-width:calc(100% - 300px); } }
@media (max-width: 900px){ .t-mascot{ display:none; } }
.t-art{ position:absolute; right:36px; top:50%; transform:translateY(-50%); width:240px; height:240px; z-index:1; opacity:.95; }

.v-card{ background:#fff; border:1px solid var(--line); border-radius:16px; padding:22px 22px 20px;
  height:100%; box-shadow:0 1px 2px rgba(31,45,18,.04); }
.v-card h3{ color:var(--ink); font-size:17px; margin:10px 0 6px; font-weight:700; }
.v-card p{ color:var(--ink-soft); font-size:14.5px; line-height:1.6; margin:0; }
.kt-baris{ display:flex; gap:14px; align-items:flex-start; padding:10px 4px; font-size:16.5px; line-height:1.6; color:var(--ink); }
.kt-baris + .kt-baris{ border-top:1px dashed var(--line); }
.kt-baris b{ color:var(--g-dark); font-size:14px; letter-spacing:.02em; }
.kt-ik{ font-size:26px; line-height:1.2; }
.kt-teks{ font-size:16.5px; line-height:1.7; color:var(--ink); }
.v-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(var(--min,230px),1fr)); gap:16px; align-items:stretch; margin:6px 0 10px; }
.v-grid > .v-card, .v-grid > .v-stat{ height:auto; }
.v-stat{ display:flex; flex-direction:column; align-items:center; justify-content:center; gap:2px; }
[data-testid="stHeaderActionElements"], .v-card h3 a, .v-section-title a{ display:none !important; }
.t-philo{ background:linear-gradient(135deg,#F0F7D9,#FFFFFF); border:1px solid var(--line); border-left:6px solid var(--g);
  border-radius:16px; padding:22px 26px; margin:4px 0 6px; }
.t-philo-q{ font-size:19px; font-weight:700; font-style:italic; color:var(--g-dark); line-height:1.5; }
.t-philo-id{ margin-top:10px; font-size:14.5px; color:var(--ink-soft); line-height:1.6; }
.v-card.soft{ background:linear-gradient(180deg,#FFFFFF,#F9FCEF); }
.v-icon{ width:48px; height:48px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  font-size:23px; background:linear-gradient(135deg,#F0F7D9,#C3E6E1); border:1px solid #CFE19A; }
.v-section-title{ color:var(--ink); font-size:26px; font-weight:800; letter-spacing:-.01em; margin:34px 0 4px; }
.v-section-title:before{ content:""; display:inline-block; width:6px; height:24px; border-radius:4px; margin-right:12px;
  background:linear-gradient(180deg,#8DB81C,#3B5D08); vertical-align:-3px; }
.v-section-sub{ color:var(--ink-soft); font-size:15px; margin:0 0 18px; }
.v-stat{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 12px; text-align:center; height:100%; }
.v-stat b{ display:block; color:var(--g-dark); font-size:25px; font-weight:800; }
.v-stat span{ color:var(--ink-soft); font-size:13px; }

.v-callout{ border-radius:14px; padding:16px 20px; font-size:14.5px; line-height:1.6; margin:14px 0; border:1px solid; }
.v-callout.warn{ background:var(--amber-soft); border-color:#F0DCA0; color:#6B4A0E; }
.v-callout.info{ background:var(--g-soft); border-color:#CFE19A; color:var(--g-dark); }
.v-callout.danger{ background:var(--coral-soft); border-color:#F3C4BA; color:#8A2A15; }

.v-result{ border-radius:18px; padding:24px; border:1px solid; }
.v-result .tag{ font-size:12px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; opacity:.75; }
.v-result .big{ font-size:30px; font-weight:800; line-height:1.15; margin:6px 0 8px; letter-spacing:-.01em; }
.v-result p{ color:var(--ink); font-size:14.5px; line-height:1.6; margin:0; }
.v-result-row{ display:flex; align-items:center; justify-content:space-between; gap:18px; }
.v-result-text{ flex:1; min-width:0; }
.v-bar-label{ display:flex; justify-content:space-between; font-size:13.5px; font-weight:600; color:var(--ink); margin:11px 0 5px; }
.v-bar{ height:10px; background:#E8F0D2; border-radius:99px; overflow:hidden; }
.v-bar > i{ display:block; height:100%; border-radius:99px; }
.v-meta{ color:var(--ink-soft); font-size:12.5px; margin-top:12px; }
.v-badge{ display:inline-block; padding:4px 12px; border-radius:99px; font-size:12.5px; font-weight:700; border:1px solid; }
.v-stephead{ display:flex; align-items:center; gap:10px; font-weight:700; color:#1F2D12; font-size:15px; margin:4px 0 10px; }
.v-stephead span{ width:28px; height:28px; border-radius:50%; background:#4F7A0A; color:#fff; display:flex;
  align-items:center; justify-content:center; font-size:14px; font-weight:800; }
.v-footer{ text-align:center; color:#76805F; font-size:12.5px; margin-top:44px; padding-top:18px; border-top:1px solid #E4EDCB; }

.stButton>button, .stDownloadButton>button{ border-radius:12px; font-weight:600; }
button[data-baseweb="tab"]{ font-weight:600; }
div[data-testid="stExpander"]{ border-radius:14px !important; border:1px solid var(--line) !important; background:#fff; }
div[data-testid="stExpander"] summary p{ font-weight:600; color:var(--ink); }

/* Paksa tema terang agar terbaca di mode gelap */
.stApp{ background:radial-gradient(900px 520px at 6% -4%, rgba(79,122,10,.16), transparent 60%),
        linear-gradient(180deg,#EEF6D6 0%,#FBFDF3 100%) fixed !important; color:#1F2D12; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"]{ background:transparent !important; color:#1F2D12; }
:where(.stApp) h1, :where(.stApp) h2, :where(.stApp) h3, :where(.stApp) h4, :where(.stApp) p,
:where(.stApp) li, :where(.stApp) label, :where(.stApp) summary,
:where(.stApp) [data-testid="stCaptionContainer"], :where(.stApp) [data-testid="stMarkdownContainer"]{ color:#1F2D12; }
[data-testid="stFileUploaderDropzone"]{ background:#F6FAE6 !important; border:1px dashed #9CCFC9 !important; border-radius:14px; }
[data-testid="stFileUploaderDropzone"] *{ color:#1F2D12 !important; }
code{ background:#ECF3D6 !important; color:#3B5D08 !important; }

@keyframes fadeUp{ from{opacity:0; transform:translateY(10px);} to{opacity:1; transform:none;} }
.t-hero, .v-card, .v-result, .v-stat, .v-callout{ animation:fadeUp .5s ease both; }
.v-card{ transition:transform .18s ease, box-shadow .18s ease; }
.v-card:hover{ transform:translateY(-3px); box-shadow:0 12px 28px rgba(59,93,8,.14); }

@media (max-width: 900px){ .t-art{ display:none; } .v-result-row{ flex-direction:column-reverse; align-items:flex-start; } }
@media (max-width: 760px){ .t-hero{ padding:28px 22px; } .t-hero h1{ font-size:34px; } }

/* Dashboard bergaya kartu */
.d-row{ display:flex; gap:16px; margin:14px 0; flex-wrap:wrap; }
.d-card{ flex:1; min-width:210px; background:#fff; border-radius:14px; box-shadow:0 2px 10px rgba(31,45,18,.08);
  padding:18px; text-align:center; border:1px solid #E4EDCB; }
.d-title{ font-size:17px; font-weight:700; }
.d-big{ font-size:46px; font-weight:800; line-height:1.1; margin:6px 0; }
.d-sub{ color:#76805F; font-size:13px; }
.d-box{ flex:1; min-width:210px; border-radius:14px; padding:18px; text-align:center; color:#fff;
  box-shadow:0 2px 10px rgba(31,45,18,.12); }
.d-box-t{ font-size:16px; font-weight:700; opacity:.95; }
.d-box-b{ font-size:28px; font-weight:800; margin:4px 0; }
.d-box-s{ font-size:13px; opacity:.92; }
.d-status{ display:flex; justify-content:center; gap:12px; flex-wrap:wrap; margin:6px 0 4px; }
.d-status .v-badge{ font-size:14px; padding:6px 16px; }
.d-last{ text-align:center; color:#76805F; font-size:13px; margin:4px 0 8px; }
.d-section{ color:#1F2D12; font-size:22px; font-weight:800; text-align:center; margin:22px 0 10px; }
.d-table{ width:100%; text-align:center; border-collapse:collapse; }
.d-table th{ color:#56644A; font-weight:700; padding:8px; border-bottom:2px solid #E4EDCB; }
.d-table td{ padding:7px; border-bottom:1px solid #EEF4DC; }

/* Toggle: mati = merah, nyala = hijau */
label[data-baseweb="checkbox"]:has(input[aria-checked="true"]) > div:first-child{ background:#1F9D55 !important; }
label[data-baseweb="checkbox"]:has(input[aria-checked="false"]) > div:first-child{ background:#D9482B !important; }

/* Tombol bulat ON/OFF (Kontrol): merah = mati, hijau = nyala */
.tb-sub{ text-align:center; font-weight:700; font-size:13px; color:#4F7A0A; margin:18px 0 6px; letter-spacing:.02em; }
[class*="st-key-tb_on_"], [class*="st-key-tb_off_"], .st-key-w_btn_kipas_simpan{ display:flex !important; justify-content:center !important; width:100% !important; }
[class*="st-key-tb_on_"] [data-testid="stButton"], [class*="st-key-tb_off_"] [data-testid="stButton"], .st-key-w_btn_kipas_simpan [data-testid="stButton"]{ width:auto !important; display:flex !important; justify-content:center !important; margin:0 auto !important; }
.st-key-w_btn_kipas_simpan button{ min-width:230px; }
.tb-label{ text-align:center; font-weight:700; font-size:14.5px; color:#1F2D12; margin:4px 0 8px; }
.tb-ket{ text-align:center; font-size:12.5px; color:#76805F; margin-top:6px; }
.element-container:has(.tbm) + .element-container,
[data-testid="stElementContainer"]:has(.tbm) + [data-testid="stElementContainer"]{ display:flex !important; justify-content:center !important; }
.element-container:has(.tbm) + .element-container [data-testid="stButton"],
[data-testid="stElementContainer"]:has(.tbm) + [data-testid="stElementContainer"] [data-testid="stButton"]{ width:auto !important; display:flex; justify-content:center; }
.element-container:has(.tbm) + .element-container button,
[data-testid="stElementContainer"]:has(.tbm) + [data-testid="stElementContainer"] button{ width:92px !important; height:92px !important; min-height:92px !important; border-radius:50% !important;
  padding:0 !important; border:4px solid !important; color:#fff !important; box-shadow:0 4px 14px rgba(31,45,18,.18); transition:transform .12s ease; }
.element-container:has(.tbm) + .element-container button p,
[data-testid="stElementContainer"]:has(.tbm) + [data-testid="stElementContainer"] button p{ color:#fff !important; font-size:20px !important; font-weight:800 !important; letter-spacing:.04em; }
.element-container:has(.tbm) + .element-container button:hover:not(:disabled),
[data-testid="stElementContainer"]:has(.tbm) + [data-testid="stElementContainer"] button:hover:not(:disabled){ transform:scale(1.06); }
.element-container:has(.tbm-on) + .element-container button,
[data-testid="stElementContainer"]:has(.tbm-on) + [data-testid="stElementContainer"] button{ background:#1F9D55 !important; border-color:#167A43 !important; }
.element-container:has(.tbm-off) + .element-container button,
[data-testid="stElementContainer"]:has(.tbm-off) + [data-testid="stElementContainer"] button{ background:#D9482B !important; border-color:#B5361C !important; }
.element-container:has(.tbm) + .element-container button:disabled,
[data-testid="stElementContainer"]:has(.tbm) + [data-testid="stElementContainer"] button:disabled{ opacity:.35; box-shadow:none; }
.element-container:has(.tbs) + .element-container,
[data-testid="stElementContainer"]:has(.tbs) + [data-testid="stElementContainer"]{ display:flex !important; justify-content:center !important; width:100% !important; max-width:100% !important; margin-top:14px; }
.element-container:has(.tbs) + .element-container [data-testid="stButton"],
[data-testid="stElementContainer"]:has(.tbs) + [data-testid="stElementContainer"] [data-testid="stButton"]{ display:flex !important; justify-content:center !important; width:100% !important; }
.element-container:has(.tbs) + .element-container button p,
[data-testid="stElementContainer"]:has(.tbs) + [data-testid="stElementContainer"] button p{ color:#fff !important; font-weight:700; }

/* Halaman Asisten */
.as-hero{ background:linear-gradient(135deg,#27400A 0%,#4F7A0A 55%,#8DB81C 100%); color:#fff; border-radius:20px;
  padding:24px 28px; margin:8px 0 18px; box-shadow:0 8px 24px rgba(79,122,10,.22); }
.as-hero h2{ color:#fff !important; margin:0 0 4px; font-size:28px; font-weight:800; letter-spacing:-.01em; }
.as-hero p{ color:rgba(255,255,255,.9) !important; margin:0; font-size:14.5px; }
.as-compact{ padding:16px 24px; margin:4px 0 12px; }
.as-compact h2{ font-size:22px; }
.as-chips{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
.as-chip{ background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.3); padding:5px 13px; border-radius:999px;
  font-size:13px; font-weight:600; color:#fff; }
.as-welcome{ background:#fff; border:1px dashed #9ED3CD; border-radius:18px; padding:26px; text-align:center; margin:6px 0 14px; }
.as-welcome b{ font-size:18px; color:#1F2D12; }
.as-welcome p{ color:#76805F !important; margin:6px 0 0; font-size:14px; }
.as-label{ color:#76805F; font-size:12.5px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin:16px 0 8px; }
[data-testid="stChatMessage"]{ background:#fff; border:1px solid #DCE8BE; border-radius:16px; padding:14px 18px; margin-bottom:10px;
  box-shadow:0 1px 3px rgba(31,45,18,.05); }
[data-testid="stChatMessage"]:has(.as-u){ background:#F0F7D9; border-color:#B7DEDA; }
[data-testid="stChatMessage"] p{ font-size:15px; line-height:1.65; }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


# ============================================================
# RESOURCE (di-cache)
# ============================================================
@st.cache_resource(show_spinner=False)
def _load_model_cached(path_str, mtime):
    return core.load_bundle(path_str)


def get_model():
    """(bundle_atau_None, pesan). Dimuat ulang otomatis bila berkas model berubah."""
    path = next((m for m in MODEL_KANDIDAT if m.is_file()), MODEL_KANDIDAT[0])
    mtime = path.stat().st_mtime if path.is_file() else 0
    return _load_model_cached(str(path), mtime)


@st.cache_resource(show_spinner=False)
def get_bridge(host, port, prefix, user, password, transport="tcp"):
    b = core.MqttBridge(host, port, prefix, user, password, transport)
    b.start()
    return b


@st.cache_resource(show_spinner=False)
def get_demo():
    return core.DemoBridge()


# ============================================================
# KOMPONEN TAMPILAN
# ============================================================
def callout(kind, html):
    st.markdown(f"<div class='v-callout {kind}'>{html}</div>", unsafe_allow_html=True)


def df_show(df, **kw):
    """st.dataframe lebar penuh; kompatibel dengan Streamlit baru (width='stretch') maupun lama."""
    for extra in ({"width": "stretch"}, {"use_container_width": True}):
        try:
            return st.dataframe(df, **extra, **kw)
        except TypeError:
            continue
    return st.dataframe(df, **kw)


def show_image(src, **kw):
    for extra in ({"width": "stretch"}, {"use_container_width": True}):
        try:
            return st.image(src, **extra, **kw)
        except TypeError:
            continue
    return st.image(src, **kw)


def card(icon, title, text, soft=False):
    return (f"<div class='v-card{' soft' if soft else ''}'><div class='v-icon'>{icon}</div>"
            f"<h3>{title}</h3><p>{text}</p></div>")


def grid(isi, min_lebar=230):
    """Deretan kartu dalam grid CSS: tinggi sama, rapi, dan turun baris otomatis di layar sempit."""
    st.markdown(f"<div class='v-grid' style='--min:{min_lebar}px'>" + "".join(isi) + "</div>", unsafe_allow_html=True)


def stat(value, label, icon, warna=None):
    css_ = ("font-size:19px;" if len(str(value)) > 11 else "") + (f"color:{warna};" if warna else "")
    gaya = f" style='{css_}'" if css_ else ""
    return f"<div class='v-stat'><div style='font-size:21px;'>{icon}</div><b{gaya}>{value}</b><span>{label}</span></div>"


def warna_nyala(teks):
    """Hijau = nyala, merah = mati, abu-abu = belum ada laporan."""
    if teks == "MATI":
        return "#D9482B"
    if teks == "—":
        return "#858F6F"
    return "#1F9D55"          # NYALA, atau PWM pompa > 0


def section_title(title, sub=None):
    st.markdown(f"<div class='v-section-title'>{title}</div>", unsafe_allow_html=True)
    if sub:
        st.markdown(f"<div class='v-section-sub'>{sub}</div>", unsafe_allow_html=True)


def bar(label, value, color, tampil=None):
    pct = max(0.0, min(1.0, value)) * 100
    teks = tampil if tampil is not None else f"{pct:.1f}%"
    st.markdown(
        f"<div class='v-bar-label'><span>{label}</span><span>{teks}</span></div>"
        f"<div class='v-bar'><i style='width:{pct:.1f}%; background:{color};'></i></div>",
        unsafe_allow_html=True)


def gauge_svg(frac, color, teks, sub):
    r = 48
    c = 2 * 3.14159265 * r
    d = c * max(0.0, min(1.0, frac))
    return (
        "<svg width='122' height='122' viewBox='0 0 132 132'>"
        f"<circle cx='66' cy='66' r='{r}' fill='none' stroke='rgba(31,45,18,.10)' stroke-width='12'/>"
        f"<circle cx='66' cy='66' r='{r}' fill='none' stroke='{color}' stroke-width='12' stroke-linecap='round' "
        f"stroke-dasharray='{d:.1f} {c:.1f}' transform='rotate(-90 66 66)'/>"
        f"<text x='66' y='68' text-anchor='middle' font-size='23' font-weight='800' fill='#1F2D12'>{teks}</text>"
        f"<text x='66' y='86' text-anchor='middle' font-size='11' fill='#56644A'>{sub}</text></svg>")


@st.cache_resource
def maskot_kecil():
    sp = BASE_DIR / "Image" / "maskot_sprite.png"
    if not sp.exists():
        return "<div style='font-size:44px'>\U0001F331</div>"
    b64 = base64.b64encode(sp.read_bytes()).decode()
    return f"<div class='t-spr' style=\"background-image:url(data:image/png;base64,{b64})\"></div>"


@st.cache_resource
def maskot_html():
    """Maskot Terra (animasi) dari folder Image/; bila berkas tidak ada, pakai ilustrasi bawaan."""
    sp = BASE_DIR / "Image" / "maskot_sprite.png"
    if sp.exists():  # strip 9 frame digeser CSS: pasti bergerak di semua browser
        b64 = base64.b64encode(sp.read_bytes()).decode()
        return (f"<div class='t-mascot'><div class='t-spr' role='img' aria-label='Maskot Terra' "
                f"style=\"background-image:url(data:image/png;base64,{b64})\"></div>"
                f"<span>Hai, aku {NAMA_APP}! \U0001F331</span></div>")
    for nama, mime in (("maskot_terra.webp", "image/webp"), ("maskot_terra.png", "image/png")):
        p = BASE_DIR / "Image" / nama
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            return (f"<div class='t-mascot'><img src='data:{mime};base64,{b64}' alt='Maskot Terra'/>"
                    f"<span>Hai, aku {NAMA_APP}! 🌱</span></div>")
    return None


HERO_ART = (
    "<svg class='t-art' viewBox='0 0 240 240' fill='none'>"
    "<circle cx='120' cy='120' r='104' stroke='white' stroke-opacity='.18' stroke-width='1.5'/>"
    "<circle cx='120' cy='120' r='76' stroke='white' stroke-opacity='.22' stroke-width='1.5' stroke-dasharray='4 6'/>"
    "<path d='M120 178V108' stroke='#E6F4B8' stroke-width='5' stroke-linecap='round'/>"
    "<path d='M120 124c-26 0-40-14-42-38 26 0 42 12 42 38z' fill='white' fill-opacity='.18' stroke='#E6F4B8' stroke-width='4' stroke-linejoin='round'/>"
    "<path d='M120 108c0-24 14-38 40-40 0 24-14 38-40 40z' fill='white' fill-opacity='.18' stroke='#E6F4B8' stroke-width='4' stroke-linejoin='round'/>"
    "<path d='M92 188c10 6 46 6 56 0' stroke='white' stroke-opacity='.6' stroke-width='4' stroke-linecap='round'/>"
    "<path d='M176 150c0 8-6 14-12 14s-12-6-12-14c0-9 12-22 12-22s12 13 12 22z' fill='#A8E7F5' fill-opacity='.8'/>"
    "</svg>")


def page_home():
    bundle, _ = get_model()
    st.markdown(
        "<div class='t-hero'>" + (maskot_html() or HERO_ART) +
        "<div class='t-copy'><div class='t-eyebrow'>Irigasi tetes cerdas · IoT + AI</div>"
        f"<h1>{NAMA_APP}</h1>"
        f"<div style='font-size:21px;font-style:italic;font-weight:700;margin:-2px 0 6px;letter-spacing:.01em'>“{SLOGAN}”</div>"
        f"<div style='font-size:15px;opacity:.92;margin:-4px 0 10px;font-weight:600'>{KEPANJANGAN} · by Tim {NAMA_TIM}</div>"
        "<p>Pompa menyiram <b>seperlunya</b>. Sensor kelembapan tanah dan suhu dibaca ESP32, model machine "
        "learning menilai apakah tanah <i>sangat kering</i>, <i>agak kering</i>, <i>cukup</i>, atau "
        "<i>terlalu basah</i>, lalu kekuatan pompa diatur lewat PWM.</p>"
        "<span class='t-pill'>🌱 Petani kecil &amp; lahan sempit</span>"
        "<span class='t-pill'>💧 Hemat air</span>"
        "<span class='t-pill'>🧠 Model ML di Streamlit</span>"
        "<span class='t-pill'>🤖 Asisten AI</span></div></div>",
        unsafe_allow_html=True)

    callout("info", "👉 <b>Monitoring</b> menampilkan kondisi kebun dan penjelasan sederhananya, <b>Kontrol</b> untuk mengatur "
                    "kipas dan pompa, <b>Asisten</b> untuk bertanya dengan bahasa biasa, dan <b>QnA</b> berisi panduan serta "
                    "nomor teknisi. Belum punya alat? Nyalakan <b>Mode demo</b> di Monitoring.")
    dash = BASE_DIR / "Image" / "Dashboard.png"
    if dash.exists():
        show_image(str(dash))

    section_title(f"Filosofi logo {NAMA_APP}")
    st.markdown(
        "<div class='t-philo'><div class='t-philo-q'>“A little character for a cleaner, greener world — celebrating "
        "sustainability, caring for nature, and protecting our environment together.”</div>"
        "<div class='t-philo-id'>Karakter kecil untuk dunia yang lebih bersih dan hijau: merayakan keberlanjutan, "
        "merawat alam, dan bersama-sama menjaga lingkungan kita.</div></div>",
        unsafe_allow_html=True)

    section_title(f"Mengapa {NAMA_APP}?", "Air makin sulit didapat, sementara petani kecil sering menyiram berdasarkan perkiraan.")
    grid([
        card("🌾", "Ketahanan pangan",
             "Kekeringan menurunkan hasil panen. Petani kecil paling rentan karena tidak punya sistem irigasi "
             "yang terukur."),
        card("💧", "Air terbuang",
             "Menyiram tanpa mengukur membuat air terbuang saat tanah sudah cukup basah, atau terlambat saat "
             "tanaman sudah layu."),
        card("🔧", "Alat terjangkau",
             "Memakai ESP32 dan sensor murah. Keputusan diambil model di komputer atau server, bukan di "
             "perangkat mahal.")])

    section_title("Cara kerja", "Empat tahap dari tanah sampai penjelasan untuk petani.")
    grid([
        card("📟", "1 · Sensor membaca",
             "ESP32 membaca kelembapan tanah (kapasitif) dan suhu serta kelembapan udara (DHT11), lalu "
             "mengirimnya lewat MQTT.", True),
        card("🧠", "2 · Model memutuskan",
             "Streamlit menghitung VPD, memprediksi satu dari empat kelas tanah (dan kelas suhu), lalu menolak memberi "
             "label bila keyakinan di bawah 60%.", True),
        card("🚰", "3 · Pompa dan kipas dikendalikan",
             "Perintah <code>pwm</code> dan <code>durasi</code> pompa dikirim ke ESP32 lewat MQTT. Kipas menyala "
             "mengikuti prediksi suhu model, batas suhu min/maks, atau tombol manual.", True),
        card("🤖", "4 · Asisten menjelaskan",
             "Hasil prediksi diterjemahkan LLM menjadi bahasa sederhana untuk petani dan bisa ditanyakan lewat chat. "
             "Fitur ini opsional dan tidak menggerakkan pompa.", True)])

    section_title("Fitur aplikasi", "Empat halaman yang bisa langsung dipakai.")
    grid([
        card("📊", "Monitoring", "Data sensor terbaru, status koneksi, prediksi, penjelasan sederhana, dan grafik riwayat."),
        card("🎛️", "Kontrol", "Tombol ON/OFF kipas dan pompa, batas suhu, serta kekuatan dan lama penyiraman manual."),
        card("💬", "Asisten", "Tanya kondisi kebun dengan bahasa biasa. Tetap bisa dipakai walau data sensor belum ada."),
        card("📘", "QnA", "Panduan untuk petani, cara mengatasi masalah umum, dan nomor teknisi.")])

    section_title("Di balik layar")
    nama_model = bundle["info"]["model"].replace(" + suhu", "") if bundle else "Tabel acuan"
    punya_suhu = bool(bundle and bundle.get("suhu"))
    grid([
        stat("4 kelas", "Sangat Kering · Agak Kering · Cukup · Terlalu Basah", "🏷️"),
        stat(nama_model, ("model klasifikasi + prediksi suhu" if punya_suhu else "model klasifikasi saat ini") if bundle
             else "model ML belum dilatih", "🌲"),
        stat(f"{core.CONFIDENCE_THRESHOLD:.2f}", "ambang keyakinan “tidak yakin”", "🎯"),
        stat(f"{core.COOLDOWN_S // 60} menit", "masa resap antar penyiraman", "⏱️")])

    section_title("Batasan yang jujur")
    callout("warn",
            "<b>Prototipe skala kecil.</b> Model dilatih dari data satu jenis tanah dan satu pot di kondisi "
            "ruangan terbatas. Untuk lahan nyata, sensor perlu dikalibrasi ulang dan data dikumpulkan ulang. "
            "Sensor DHT11 hanya akurat sekitar ±2 °C dan ±5% RH.")
    callout("danger",
            "<b>Aturan keselamatan.</b> “Terlalu Basah” mengunci pompa. Saat model ragu atau data sensor tidak "
            "segar, pompa tidak dinyalakan. ESP32 harus mematikan pompa sendiri setelah durasi selesai, "
            "walaupun koneksi terputus.")
    callout("info",
            "<b>Hal lain yang perlu diketahui.</b> Penyiraman otomatis hanya berjalan selama aplikasi ini terbuka. "
            "Asisten AI bersifat opsional dan butuh internet; bila tidak tersedia, pompa, kipas, dan prediksi tetap bekerja. "
            "Jawaban asisten adalah saran, bukan pengganti pengecekan langsung di lahan.")


def _hasil_html(label_tampil, conf, sumber_txt, alasan):
    bg, br, ink, warna = WARNA[label_tampil]
    return (f"<div class='v-result' style='background:{bg};border-color:{br};'><div class='v-result-row'>"
            f"<div class='v-result-text'><div class='tag'>Hasil klasifikasi tanah</div>"
            f"<div class='big' style='color:{ink};'>{label_tampil}</div><p>{alasan}</p></div>"
            f"<div>{gauge_svg(conf, warna, f'{conf*100:.0f}%', 'keyakinan')}</div></div>"
            f"<div class='v-meta'>{sumber_txt}</div></div>")



KUNCI_JAM = {"Jam sekarang (WIB)": None, "Paksa siang (12.00)": 12, "Paksa malam (22.00)": 22}
SKENARIO = {"Sangat Kering": 10.0, "Agak Kering": 38.0, "Cukup": 62.0, "Terlalu Basah": 88.0}


# ============================================================
# KONEKSI & SIKLUS DATA
# ============================================================
def keep(fn, key, default, *args, **kw):
    """Widget yang nilainya tetap diingat saat berpindah halaman (widget yang tidak tampil dilupakan Streamlit)."""
    ss = st.session_state
    nilai = fn(*args, value=ss.get("s_" + key, default), key="w_" + key, **kw)
    ss["s_" + key] = nilai
    return nilai


def koneksi_ui():
    """Panel koneksi. Kembalikan dict konfigurasi."""
    ss = st.session_state
    with st.expander("⚙️ Koneksi MQTT", expanded=False):
        demo = keep(st.toggle, "demo", False, "Mode demo (data simulasi, tanpa ESP32)",
                    help="Untuk mencoba tampilan tanpa alat. Matikan saat memakai ESP32.")
        if demo:
            x, y = st.columns([2, 1])
            nama = list(SKENARIO)
            awal = x.selectbox("Kondisi tanah awal demo", nama, index=nama.index(ss.get("s_demo_awal", nama[0])),
                               key="w_demo_awal")
            ss["s_demo_awal"] = awal
            reset = y.button("Reset demo", key="w_demo_reset")
            if reset or ss.get("demo_dipakai") != awal:
                get_demo().reset(SKENARIO[awal])
                ss["demo_dipakai"] = awal
            st.caption("Demo: kipas dan pompa tiruan merespons perintah dari halaman Kontrol.")
        x, y, z = st.columns([2, 1.3, 1])
        host = keep(x.text_input, "mq_host", os.environ.get("TANIHEMAT_MQTT_HOST", "broker.emqx.io"), "Broker")
        pilihan = ["TCP", "WebSocket"]
        tr_nama = y.selectbox("Transport", pilihan, index=pilihan.index(ss.get("s_mq_tr", "TCP")), key="w_mq_tr",
                              help="TCP (port 1883) seperti ESP32. Bila 1883 gagal, pilih WebSocket (port 8884, aman).")
        ss["s_mq_tr"] = tr_nama
        transport = "websockets" if tr_nama == "WebSocket" else "tcp"
        port_awal = 8884 if transport == "websockets" else int(os.environ.get("TANIHEMAT_MQTT_PORT", "1883"))
        port = keep(z.number_input, "mq_port_" + transport, port_awal, "Port", min_value=1, max_value=65535)
        prefix = keep(st.text_input, "mq_prefix",
                      os.environ.get("TANIHEMAT_MQTT_PREFIX", "tanihemat/FourofaKind"), "Awalan topik",
                      help="Samakan dengan awalan topik di firmware ESP32.")
        u, p = st.columns(2)
        user = keep(u.text_input, "mq_user", os.environ.get("TANIHEMAT_MQTT_USER", ""), "Username (opsional)")
        pwd = keep(p.text_input, "mq_pwd", os.environ.get("TANIHEMAT_MQTT_PWD", ""), "Password (opsional)", type="password")
        st.caption("Broker publik terbuka untuk siapa saja. Pakai awalan topik yang unik dan sulit ditebak, "
                   "atau broker pribadi dengan login.")
    return {"demo": bool(demo), "host": host.strip(), "port": int(port), "transport": transport, "prefix": prefix.strip(),
            "user": user.strip(), "pwd": pwd}


def cfg_tersimpan():
    """Konfigurasi koneksi dari pengaturan terakhir (tanpa menampilkan panelnya), untuk halaman Asisten."""
    ss = st.session_state
    transport = "websockets" if ss.get("s_mq_tr", "TCP") == "WebSocket" else "tcp"
    port_awal = 8884 if transport == "websockets" else int(os.environ.get("TANIHEMAT_MQTT_PORT", "1883"))
    return {"demo": bool(ss.get("s_demo", False)),
            "host": str(ss.get("s_mq_host", os.environ.get("TANIHEMAT_MQTT_HOST", "broker.emqx.io"))).strip(),
            "port": int(ss.get("s_mq_port_" + transport, port_awal)), "transport": transport,
            "prefix": str(ss.get("s_mq_prefix", os.environ.get("TANIHEMAT_MQTT_PREFIX", "tanihemat/FourofaKind"))).strip(),
            "user": str(ss.get("s_mq_user", os.environ.get("TANIHEMAT_MQTT_USER", ""))).strip(),
            "pwd": ss.get("s_mq_pwd", os.environ.get("TANIHEMAT_MQTT_PWD", ""))}


def ambil_link(cfg):
    """(link, pesan_error). link = MqttBridge atau DemoBridge."""
    if cfg["demo"]:
        return get_demo(), None
    try:
        return get_bridge(cfg["host"], cfg["port"], cfg["prefix"], cfg["user"], cfg["pwd"], cfg["transport"]), None
    except ModuleNotFoundError:
        return None, ("<b>Library MQTT belum terpasang.</b> Jalankan <code>pip install paho-mqtt</code>, "
                      "lalu muat ulang halaman.")


def catat(perangkat, perintah, ok, pesan):
    ss = st.session_state
    ss.setdefault("log", []).insert(0, {"waktu": core.sekarang_wib().strftime("%H:%M:%S"), "perangkat": perangkat,
                                        "perintah": perintah, "hasil": "OK" if ok else "GAGAL", "keterangan": pesan})
    ss["log"] = ss["log"][:40]


def keputusan_kipas_model(sh):
    """Keputusan kipas dari kelas suhu model. -> (on|off|None, alasan).
    ON hanya bila Panas dengan keyakinan cukup; OFF bila Dingin/Normal (berapa pun keyakinannya); Panas yang ragu = dipertahankan."""
    persen = f"{sh['conf']*100:.0f}%"
    if sh["kipas_on"]:
        if sh["conf"] >= CONFIDENCE_THRESHOLD:
            return "on", f"Prediksi Panas (keyakinan {persen}): kipas dinyalakan."
        return None, (f"Prediksi Panas tetapi keyakinan baru {persen} (di bawah {CONFIDENCE_THRESHOLD*100:.0f}%): "
                      "kipas dibiarkan seperti keadaan terakhir.")
    return "off", f"Prediksi {sh['label']} (keyakinan {persen}): kipas dimatikan."


def _kipas_ikut_model(link, sh):
    """Kipas mengikuti kelas suhu model. Hanya mengirim saat keadaan alat berbeda dari keputusan."""
    ss = st.session_state
    want, alasan = keputusan_kipas_model(sh)
    ss["_kipas_model_ket"] = alasan
    if want is None:
        return
    dev, _ = link.get_status()
    if dev and dev.get("mode_kipas") == "manual" and bool(dev.get("kipas")) == (want == "on"):
        return                                              # alat sudah sesuai
    if time.time() - ss.get("_kipas_model_ts", 0) < 10:     # jangan membanjiri MQTT sambil menunggu laporan alat
        return
    lo, hi = float(_nilai("kipas_min", 26.0)), float(_nilai("kipas_max", 29.0))
    ok, pesan = link.publish_kipas("manual", lo, hi, want)
    ss["_kipas_model_ts"] = time.time()
    ss["_kipas_model_err"] = "" if ok else pesan
    ss["_kipas_model_last"] = f"{datetime.now(WIB):%H:%M:%S} → {want.upper()} ({'terkirim' if ok else 'GAGAL'})"
    catat("Kipas (model AI)", f"{want.upper()} (suhu {sh['label']})", ok, pesan)


def siklus(link):
    """Satu putaran: baca data -> prediksi -> keputusan pompa -> kirim otomatis bila diaktifkan.
    None bila belum ada data."""
    ss = st.session_state
    reading, umur = link.snapshot()
    if reading is None:
        return None
    bundle, _ = get_model()
    t0 = time.perf_counter()
    pred = core.predict(bundle, reading["soil_pct"], reading["temperature"], reading["humidity"])
    infer_ms = (time.perf_counter() - t0) * 1000
    now = core.sekarang_wib(KUNCI_JAM.get(ss.get("s_jam", "Jam sekarang (WIB)")))
    segar = umur is not None and umur <= core.DATA_KEDALUWARSA_S
    dec = core.decide_pump(pred, now, link.last_water_ts)
    if not segar:
        dec = {"pwm": 0, "durasi_s": 0, "boleh": False, "ditahan": "kedaluwarsa",
               "alasan": f"Data sensor tidak segar ({umur:.0f} detik): perintah ditahan."}
    auto = bool(ss.get("s_auto_pompa", True))
    if dec["boleh"] and auto:
        ok, pesan = link.publish_pompa(dec["pwm"], dec["durasi_s"])
        catat("Pompa (otomatis)", f"PWM {dec['pwm']}% / {dec['durasi_s']} dtk", ok, pesan)
    elif auto and segar and pred["status"] == "ok" and pred["label"] in ("Cukup", "Terlalu Basah"):
        # tanah sudah cukup/terlalu basah: bila pompa masih menyala, hentikan
        st_dev, _ = link.get_status()
        if st_dev and st_dev.get("pompa_pwm", 0) > 0:
            ok, pesan = link.publish_pompa(0, 0)
            catat("Pompa (otomatis)", f"Hentikan (tanah {pred['label']})", ok, pesan)
    sh = pred.get("suhu")
    if sh and ss.get("s_kipas_model", True) and segar:
        _kipas_ikut_model(link, sh)
    hasil = {"reading": reading, "umur": umur, "segar": segar, "pred": pred, "dec": dec, "now": now,
             "auto": auto, "bundle": bundle, "infer_ms": infer_ms}
    try:
        ss["ctx_llm"] = ringkas_konteks(link, hasil)      # bahan untuk Asisten AI (LLM), bukan bagian sistem inti
        ss["ctx_ui"] = {"kelas": "Tidak yakin" if pred["status"] == "tidak_yakin" else pred["label"],
                        "soil": reading["soil_pct"], "suhu": reading["temperature"], "udara": reading["humidity"],
                        "conf": pred["conf"], "segar": segar}
    except Exception:
        pass
    return hasil


def status_bar(link, umur):
    if link.demo:
        teks, bg, br, ink = "● Mode demo", "#FFF4D6", "#F0DCA0", "#6B4A0E"
        ket = "Data dan perangkat simulasi, bukan dari ESP32."
    elif link.connected:
        teks, bg, br, ink = "● Terhubung ke broker", "#E3F5EA", "#BFE3CE", "#1F6B45"
        ket = (f"Broker <code>{link.host}:{link.port}</code> · topik <code>{link.topic_sensor}</code> · "
               f"pesan valid {link.n_diterima}, ditolak {link.n_ditolak}")
    else:
        teks, bg, br, ink = "● Belum terhubung", "#FCE9E4", "#F3C4BA", "#8A2A15"
        ket = f"Broker <code>{link.host}:{link.port}</code>{' · ' + link.error if link.error else ''}"
    umur_txt = "belum ada data" if umur is None else f"data terakhir {umur:.0f} detik lalu"
    st.markdown(f"<div class='v-meta' style='margin:0 0 12px'><span class='v-badge' style='background:{bg};"
                f"border-color:{br};color:{ink};'>{teks}</span>&nbsp; {ket} · {umur_txt}</div>", unsafe_allow_html=True)


def status_ganda(link, umur):
    """Lencana status: koneksi data, alat di kebun, dan jam. Bahasa sederhana untuk petani."""
    WARNA_B = {"ok": ("#E3F5EA", "#BFE3CE", "#1F6B45"), "bad": ("#FCE9E4", "#F3C4BA", "#8A2A15"),
               "warn": ("#FFF4D6", "#F0DCA0", "#6B4A0E"), "off": ("#F0F3E4", "#DCE3C8", "#56644A")}

    def lencana(teks, jenis):
        bg, br, ink = WARNA_B[jenis]
        return f"<span class='v-badge' style='background:{bg};border-color:{br};color:{ink};'>{teks}</span>"

    now = datetime.now(WIB)
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"][now.month - 1]
    jam = lencana(f"{now.day} {bulan} {now.year} · {now:%H:%M:%S} WIB", "off")
    if link.demo:
        isi = lencana("● Mode contoh (data simulasi)", "warn")
    else:
        _, st_umur = link.get_status()
        esp_segar = (umur is not None and umur <= core.DATA_KEDALUWARSA_S) or (st_umur is not None and st_umur <= 30)
        b = lencana("Koneksi data: ● Tersambung" if link.connected else "Koneksi data: ● Terputus",
                    "ok" if link.connected else "bad")
        if not link.connected:
            e = lencana("Alat kebun: ● Belum diketahui", "off")
        elif esp_segar:
            e = lencana("Alat kebun: ● Aktif", "ok")
        elif umur is None and st_umur is None:
            e = lencana("Alat kebun: ● Belum mengirim data", "bad")
        else:
            e = lencana("Alat kebun: ● Tidak merespons", "bad")
        isi = b + e
    st.markdown(f"<div class='d-status'>{isi}{jam}</div>", unsafe_allow_html=True)


def dashboard_kosong(link):
    """Kerangka dashboard saat belum ada data sama sekali: kartu tampil dengan tanda hubung, bukan halaman kosong."""
    abu = "#A2AC8B"
    menunggu(link)
    d_row(d_card("Kelembapan Tanah", "—", "%", abu), d_card("Suhu", "—", "°C", abu),
          d_card("Kelembapan Udara", "—", "%RH", abu))
    d_row(d_box("Prediksi AI", "—", "belum ada data", abu), d_box("Kipas", "—", "belum ada laporan dari alat", abu),
          d_box("Pompa", "—", "belum ada laporan dari alat", abu))
    st.caption("Grafik dan riwayat akan muncul otomatis setelah data pertama diterima.")


def teks_perangkat(link):
    """(teks_kipas, ket_kipas, teks_pompa, ket_pompa) dari laporan status ESP32."""
    s, _ = link.get_status()
    kipas, ket_k, pompa, ket_p = "—", "belum ada laporan dari alat", "—", "belum ada laporan dari alat"
    if s:
        if "kipas" in s:
            kipas = "NYALA" if s["kipas"] else "MATI"
            ket_k = {"auto": "otomatis", "manual": "manual"}.get(str(s.get("mode_kipas", "")).lower(), "")
        if "pompa_pwm" in s:
            pompa = f"{s['pompa_pwm']}%" if s["pompa_pwm"] else "MATI"
            ket_p = "tenaga pompa" if s["pompa_pwm"] else "tidak menyiram"
    return kipas, ket_k, pompa, ket_p


def menunggu(link):
    if not link.demo and not link.connected:
        callout("danger", "<b>Aplikasi belum tersambung ke server data</b>, jadi belum bisa menerima kiriman dari alat di kebun. "
                          "Pastikan komputer ini terhubung ke internet. Kalau sudah, buka <b>Diagnostik konfigurasi</b> di atas "
                          "atau hubungi tim teknis.")
    callout("warn", "<b>Menunggu data dari alat di kebun.</b> Pastikan alat menyala dan terhubung ke WiFi. "
                    "Untuk mencoba tampilan tanpa alat, nyalakan <b>Mode demo</b> di panel Koneksi MQTT.")


def hasil_aksi(ok, pesan):
    callout("info" if ok else "danger", pesan)


def auto_refresh(fn, *args, setiap=2):
    """Jalankan fn dan segarkan tiap `setiap` detik.
    Streamlit >= 1.37: st.fragment. 1.33-1.36: st.experimental_fragment. Lebih lama: muat ulang halaman di akhir skrip."""
    frag = getattr(st, "fragment", None)
    if frag is not None:
        return frag(run_every=setiap)(fn)(*args)
    efrag = getattr(st, "experimental_fragment", None)
    if efrag is not None:
        try:
            return efrag(run_every=setiap)(fn)(*args)
        except TypeError:
            pass
    st.session_state["_muat_ulang"] = setiap
    return fn(*args)


def muat_ulang_bila_perlu():
    """Dipanggil di akhir main(): hanya dipakai pada Streamlit lama tanpa fragment."""
    detik = st.session_state.pop("_muat_ulang", None)
    if detik:
        time.sleep(detik)
        (getattr(st, "rerun", None) or st.experimental_rerun)()


# ============================================================
# HALAMAN: MONITORING
# ============================================================
def _grafik(link):
    riw = link.riwayat()[-150:]
    if len(riw) < 2:
        st.caption("Mengumpulkan data untuk grafik…")
        return
    ss = st.session_state
    df = pd.DataFrame(riw)
    df.index = pd.to_datetime(df["ts"], unit="s") + pd.Timedelta(hours=7)   # WIB
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("**Riwayat kelembapan tanah (%)**")
        d = df[["soil_pct"]].rename(columns={"soil_pct": "Tanah (%)"})
        d["Batas 25%"], d["Batas 50%"], d["Batas 75%"] = 25, 50, 75
        st.line_chart(d, height=230)
    with c2:
        st.markdown("**Riwayat suhu (°C)**")
        d = df[["temperature"]].rename(columns={"temperature": "Suhu (°C)"})
        d["Batas min kipas"] = ss.get("s_kipas_min", 26.0)
        d["Batas maks kipas"] = ss.get("s_kipas_max", 29.0)
        st.line_chart(d, height=230)
    with c3:
        st.markdown("**Riwayat kelembapan udara (%RH)**")
        st.line_chart(df[["humidity"]].rename(columns={"humidity": "Udara (%RH)"}), height=230)


def tes_mqtt(host, port, transport, prefix):
    """Sambungan paho langsung (diblokir ±8 detik) untuk mencari tahu kenapa app tidak tersambung."""
    hasil, log = [], []
    try:
        import paho.mqtt.client as mqtt
    except Exception as e:
        return [f"GAGAL impor paho: {type(e).__name__}: {e}"]
    pesan = []
    try:
        cid = f"tanihemat-tes-{random.randint(0, 0xFFFFFF):06x}"
        try:
            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, transport=transport)
        except AttributeError:
            c = mqtt.Client(client_id=cid, transport=transport)
        if int(port) in (8883, 8884):
            c.tls_set()

        def on_connect(cl, ud, *args):
            log.append(f"on_connect: {[str(x) for x in args]}")
            cl.subscribe(prefix + "/#")

        def on_message(cl, ud, m):
            pesan.append(f"{m.topic}: {m.payload[:80]!r}")

        c.on_connect, c.on_message = on_connect, on_message
        c.on_log = lambda cl, ud, lvl, buf: log.append(f"log: {buf}")
        c.connect(host, int(port), keepalive=30)
        c.loop_start()
        t0 = time.time()
        while time.time() - t0 < 8 and not pesan:
            time.sleep(0.5)
        c.loop_stop()
        c.disconnect()
    except Exception as e:
        hasil.append(f"GAGAL: {type(e).__name__}: {e}")
    hasil += log[-8:]
    hasil.append(f"Pesan diterima selama tes: {len(pesan)}" + (f" (contoh: {pesan[0]})" if pesan else ""))
    return hasil


def _diagnostik(link, cfg):
    with st.expander("Diagnostik konfigurasi", expanded=False):
        if link.demo:
            st.write("Mode demo: data simulasi, tidak memakai broker.")
            return
        st.markdown(
            f"- Broker: `{link.host}:{link.port}`\n"
            f"- Topik sensor: `{link.topic_sensor}`\n"
            f"- Topik status: `{link.topic_status}`\n"
            f"- Topik kipas / pompa: `{link.topic_kipas}` / `{link.topic_pompa}`\n"
            f"- Pesan valid: {link.n_diterima} · ditolak (format salah): {link.n_ditolak}\n"
            f"- Transport: {link.transport}\n"
            f"- Error terakhir: {link.error or '-'}")
        try:
            import paho
            from importlib.metadata import version as _ver
            st.caption(f"paho-mqtt terpasang: versi {_ver('paho-mqtt')}")
        except Exception as e:
            st.caption(f"paho-mqtt: tidak terbaca ({type(e).__name__})")
        st.markdown("**Kejadian koneksi terakhir** (terbaru di atas; klik tombol apa saja untuk menyegarkan)")
        st.code("\n".join(getattr(link, "events", [])) or "(belum ada kejadian)", language=None)
        t1, t2 = st.columns(2)
        if t2.button("Sambung ulang", key="w_sambung_ulang", help="Buang koneksi lama dan buat koneksi baru"):
            st.cache_resource.clear()
            st.success("Koneksi lama dibuang. Tunggu beberapa detik.")
        if t1.button("Tes MQTT langsung (±8 detik)", key="w_tes_mqtt"):
            with st.spinner("Menyambung dan mendengarkan..."):
                for baris in tes_mqtt(link.host, link.port, link.transport, link.topic_sensor.rsplit("/", 1)[0]):
                    st.write(baris)
        if st.button("Tes jaringan ke broker", key="w_tes_jaringan"):
            for nama, port in (("TCP 1883", 1883), ("WebSocket 8000", 8000), ("WebSocket aman 8884", 8884)):
                try:
                    dns = socket.gethostbyname(link.host)
                    socket.create_connection((link.host, port), timeout=4).close()
                    st.success(f"{nama}: bisa terhubung ({dns})")
                except Exception as e:
                    st.error(f"{nama}: gagal ({type(e).__name__}: {e})")


# ---------------- Dashboard bergaya kartu ----------------
try:
    import plotly.graph_objects as go
except Exception:          # plotly belum terpasang: grafik memakai st.line_chart
    go = None


def kotak():
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def plot_show(fig, key):
    for extra in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            return st.plotly_chart(fig, key=key, **extra)
        except Exception:
            continue


def d_card(judul, nilai, satuan, warna):
    return (f"<div class='d-card'><div class='d-title' style='color:{warna}'>{judul}</div>"
            f"<div class='d-big' style='color:{warna}'>{nilai}</div><div class='d-sub'>{satuan}</div></div>")


def d_box(judul, teks, ket, warna):
    return (f"<div class='d-box' style='background:{warna}'><div class='d-box-t'>{judul}</div>"
            f"<div class='d-box-b'>{teks}</div><div class='d-box-s'>{ket}</div></div>")


def d_row(*isi):
    st.markdown("<div class='d-row'>" + "".join(isi) + "</div>", unsafe_allow_html=True)


def _fig(judul, tinggi=300):
    fig = go.Figure()
    fig.update_layout(title=dict(text=judul, font=dict(size=15)), margin=dict(l=40, r=10, t=45, b=30),
                      height=tinggi, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#1F2D12"), legend=dict(orientation="h", y=-0.2), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E8F0D2")
    return fig


def _grafik_plotly(link, pred):
    riw = link.riwayat()[-150:]
    ss = st.session_state
    xs = [datetime.fromtimestamp(x["ts"], WIB) for x in riw]
    c1, c2 = st.columns([2, 1], gap="medium")
    with c1, kotak():
        f = _fig("Tren kelembapan tanah (%)")
        f.add_trace(go.Scatter(x=xs, y=[x["soil_pct"] for x in riw], mode="lines+markers", name="Tanah (%)",
                               line=dict(color="#4F7A0A", width=3), marker=dict(size=4)))
        for y, nm, wr in ((25, "25%", "#D9482B"), (50, "50%", "#B7791F"), (75, "75%", "#378ADD")):
            f.add_hline(y=y, line_dash="dot", line_color=wr, opacity=.6, annotation_text=nm,
                        annotation_position="top left")
        f.update_yaxes(range=[0, 100])
        plot_show(f, "g_tanah")
    with c2, kotak():
        d = go.Figure(go.Pie(labels=core.CLASSES, values=[pred["probs"][c] for c in core.CLASSES], hole=0.55,
                             sort=False, marker=dict(colors=[WARNA[c][3] for c in core.CLASSES]),
                             textinfo="label+percent"))
        d.update_layout(title=dict(text="Peluang kelas (AI)", font=dict(size=15)),
                        margin=dict(l=10, r=10, t=45, b=10), height=300, showlegend=False,
                        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#1F2D12"))
        plot_show(d, "g_donut")
    c3, c4 = st.columns(2, gap="medium")
    with c3, kotak():
        f = _fig("Riwayat suhu (°C)", 280)
        f.add_trace(go.Scatter(x=xs, y=[x["temperature"] for x in riw], mode="lines+markers", name="Suhu (°C)",
                               line=dict(color="#E07B00", width=3), marker=dict(size=4)))
        f.add_hline(y=ss.get("s_kipas_max", 29.0), line_dash="dot", line_color="#D9482B", opacity=.7,
                    annotation_text="kipas nyala", annotation_position="top left")
        f.add_hline(y=ss.get("s_kipas_min", 26.0), line_dash="dot", line_color="#4F7A0A", opacity=.7,
                    annotation_text="kipas mati", annotation_position="bottom left")
        plot_show(f, "g_suhu")
    with c4, kotak():
        f = _fig("Riwayat kelembapan udara (%RH)", 280)
        f.add_trace(go.Scatter(x=xs, y=[x["humidity"] for x in riw], mode="lines+markers", name="Udara (%RH)",
                               line=dict(color="#378ADD", width=3), marker=dict(size=4)))
        plot_show(f, "g_udara")


def _tabel_riwayat(link):
    riw = link.riwayat()[-8:]
    if not riw:
        return
    baris = "".join(
        f"<tr><td>{datetime.fromtimestamp(x['ts'], WIB):%H:%M:%S}</td><td>{x['soil_pct']:.1f}</td>"
        f"<td>{x['temperature']:.1f}</td><td>{x['humidity']:.0f}</td></tr>" for x in reversed(riw))
    st.markdown("<div class='d-section'>Riwayat data</div><div class='d-card'><table class='d-table'>"
                "<tr><th>Waktu (WIB)</th><th>Tanah (%)</th><th>Suhu (°C)</th><th>Udara (%RH)</th></tr>"
                + baris + "</table></div>", unsafe_allow_html=True)


def konfig_llm():
    """Penyedia, model, kunci, host dari pengaturan di halaman Asisten (atau bawaan / secrets.toml bila belum dibuka)."""
    ss = st.session_state
    nama = list(LLM_MODEL_AWAL)
    p = ss.get("s_llm_penyedia", nama[0])
    if p not in LLM_MODEL_AWAL:
        p = nama[0]
    model = ss.get("s_llm_model_" + p[:3]) or LLM_MODEL_AWAL[p]
    kunci, host = "", ""
    if p.startswith(("Claude", "Gemini")):
        kunci = ss.get("s_llm_kunci_" + p[:3]) or _kunci_gemini("ANTHROPIC_API_KEY" if p.startswith("Claude") else "GEMINI_API_KEY")
    else:
        host = ss.get("s_llm_host") or "http://localhost:11434"
    return p, model, kunci, host


def penjelasan_bagian(h):
    """Penjelasan untuk petani TANPA LLM (selalu tersedia). Kembalikan (kondisi tanah, tindakan alat)."""
    pred, dec, r = h["pred"], h["dec"], h["reading"]
    soil = r["soil_pct"]
    if pred["status"] == "tidak_yakin":
        kondisi = (f"Sistem belum yakin menilai kondisi tanah (kelembapan sekitar {soil:.0f}%). "
                   "Sebaiknya cek tanah langsung.")
    else:
        kondisi = {
            "Sangat Kering": f"Tanah sangat kering (kelembapan {soil:.0f}%). Tanaman butuh air segera.",
            "Agak Kering": f"Tanah mulai kering (kelembapan {soil:.0f}%). Tanaman perlu disiram sedikit.",
            "Cukup": f"Tanah cukup lembap (kelembapan {soil:.0f}%). Tanaman belum perlu disiram.",
            "Terlalu Basah": f"Tanah terlalu basah (kelembapan {soil:.0f}%). Jangan disiram dulu dan periksa genangan air.",
        }.get(pred["label"], f"Kelembapan tanah {soil:.0f}%.")
    ditahan = dec.get("ditahan")
    if not h["segar"]:
        tindakan = "Data dari alat belum diperbarui, jadi penyiraman ditunda sampai data baru masuk."
    elif pred["status"] != "tidak_yakin" and pred["label"] in ("Cukup", "Terlalu Basah"):
        tindakan = "Pompa tidak menyala karena memang belum perlu menyiram."
    elif dec["boleh"]:
        tenaga = "besar" if dec["pwm"] >= 80 else "sedang"
        tindakan = (f"Pompa menyiram dengan tenaga {tenaga} selama {dec['durasi_s']} detik." if h["auto"] else
                    "Pompa siap menyiram. Nyalakan penyiraman otomatis di halaman Kontrol, atau siram manual.")
    elif ditahan == "resap":
        tindakan = "Pompa baru saja menyiram, jadi sistem menunggu air meresap dulu sebelum menyiram lagi."
    elif ditahan == "malam":
        tindakan = "Sekarang malam hari, jadi penyiraman ditunda sampai pagi."
    elif ditahan == "tidak_yakin":
        tindakan = "Pompa tidak dinyalakan dulu demi keamanan tanaman."
    else:
        tindakan = "Pompa tidak menyiram."
    return kondisi, tindakan


def penjelasan_suhu(h):
    """Kalimat tentang suhu udara dari cabang suhu model (None bila model tidak punya cabang suhu)."""
    sh, r = h["pred"].get("suhu"), h["reading"]
    if not sh:
        return None
    t = r.get("temperature")
    ang = f" ({t:.1f} °C)" if isinstance(t, (int, float)) else ""
    return {"Dingin": f"Udara dingin{ang}. Kipas tidak perlu menyala.",
            "Normal": f"Udara normal{ang}. Kipas tidak perlu menyala.",
            "Panas": f"Udara panas{ang}. Kipas sebaiknya menyala untuk mendinginkan tanaman."}.get(sh["label"], f"Suhu udara{ang}.")


def penjelasan_dasar(h):
    k, t = penjelasan_bagian(h)
    u = penjelasan_suhu(h)
    return f"{k} {t}" + (f" {u}" if u else "")


def _blok_penjelasan(h):
    """Penjelasan hasil prediksi dengan bahasa mudah: bawaan (tanpa LLM) atau dari asisten AI bila diminta."""
    ss = st.session_state
    pred = h["pred"]
    kelas = "Tidak yakin" if pred["status"] == "tidak_yakin" else pred["label"]
    st.markdown("<div class='d-section'>🌱 Kata Terra untuk kebun Anda</div>", unsafe_allow_html=True)
    with st.container(border=True):
        slot = st.container()                       # teks diisi setelah tombol diproses, supaya langsung terbarui
        if st.button("✨ Tanya Terra lebih lengkap", key="w_penj_llm"):
            p, model, kunci, host = konfig_llm()
            with st.spinner("Terra sedang menyiapkan jawaban…"):
                ok, teks = tanya_llm(p, model, kunci, host, konteks_penuh(), [], PROMPT_JELASKAN)
            if ok:
                ss["penj_llm"] = {"teks": teks, "kelas": kelas, "waktu": f"{datetime.now(WIB):%H:%M}"}
                ss.pop("penj_err", None)
            else:
                ss["penj_err"] = teks
        pj = ss.get("penj_llm")
        with slot:
            if pj and pj["kelas"] == kelas:
                st.markdown(pj["teks"])
                st.caption(f"✨ Disusun Terra pukul {pj['waktu']} WIB.")
            else:
                kond, tind = penjelasan_bagian(h)
                st.markdown(f"<div class='kt-baris'><span class='kt-ik'>🌱</span><div><b>Kondisi tanah</b><br>{kond}</div></div>"
                            f"<div class='kt-baris'><span class='kt-ik'>💧</span><div><b>Yang dilakukan Terra</b><br>{tind}</div></div>"
                            + (f"<div class='kt-baris'><span class='kt-ik'>🌡️</span><div><b>Suhu udara</b><br>{penjelasan_suhu(h)}</div></div>"
                               if penjelasan_suhu(h) else ""),
                            unsafe_allow_html=True)
                if pj:
                    st.caption("Kondisi tanah sudah berubah sejak jawaban terakhir. Tekan tombol untuk jawaban terbaru.")
        if ss.get("penj_err"):
            st.caption(f"⚠️ {ss['penj_err']} Penjelasan bawaan tetap berlaku.")

def _blok_prediksi(h):
    """Hasil klasifikasi tanah + keputusan pompa (dulu di halaman Prediksi)."""
    pred, dec, r, bundle = h["pred"], h["dec"], h["reading"], h["bundle"]
    st.markdown("<div class='d-section'>Prediksi model & keputusan pompa</div>", unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        sumber_txt = (f"Model: {bundle['info']['model']} · dilatih {bundle['info']['dilatih']}" if bundle
                      else "Tabel acuan (model ML belum dilatih)")
        if pred["status"] == "tidak_yakin":
            teks = (f"Keyakinan tertinggi hanya {pred['conf']*100:.0f}% (kelas terdekat: {pred['label']}), "
                    "jadi aplikasi tidak memberi label.")
            st.markdown(_hasil_html("Tidak yakin", pred["conf"], sumber_txt, teks), unsafe_allow_html=True)
        else:
            st.markdown(_hasil_html(pred["label"], pred["conf"], sumber_txt,
                                    f"Berdasarkan data sensor terakhir ({h['umur']:.0f} detik lalu)."),
                        unsafe_allow_html=True)
    with right:
        judul = "Boleh menyiram" if dec["boleh"] else "Pompa ditahan"
        warna = "#1F9D55" if dec["boleh"] else "#858F6F"
        pwm_txt = f"{dec['pwm']}%"
        st.markdown(
            "<div class='v-card soft'><div class='v-result-row'><div class='v-result-text'>"
            f"<div style='font-size:20px;font-weight:800;color:#1F2D12;margin:0 0 6px'>{judul}</div>"
            f"<p>{dec['alasan']}</p></div>"
            f"<div>{gauge_svg(dec['pwm']/100, warna, pwm_txt, 'PWM')}</div></div></div>",
            unsafe_allow_html=True)
        if not h["auto"]:
            st.caption("Kirim otomatis ke ESP32: MATI (aktifkan di tab Kontrol).")
    sh = pred.get("suhu")
    if bundle and not sh and not pred.get("suhu_err"):
        callout("info", "🌡️ <b>Cabang suhu (Dingin/Normal/Panas) tidak ditemukan di model ini</b>, jadi label suhu belum bisa "
                        "ditampilkan. Isi berkas model: " + (", ".join(bundle["info"].get("isi", [])) or "tidak terbaca") + ".")
    if sh:
        ikon = {"Dingin": "❄️", "Normal": "🌤️", "Panas": "🔥"}.get(sh["label"], "🌡️")
        callout("warn" if sh["kipas_on"] else "info",
                f"{ikon} <b>Prediksi suhu: {sh['label']}</b> (keyakinan {sh['conf']*100:.0f}%). "
                + ("Model menyarankan <b>kipas ON</b>." if sh["kipas_on"] else "Model menyarankan <b>kipas OFF</b>.")
                + ((" " + st.session_state.get("_kipas_model_ket", "") +
                    (f" <b>Perintah gagal dikirim:</b> {st.session_state['_kipas_model_err']}" if st.session_state.get("_kipas_model_err") else "")
                    + (f"<br><small>Perintah terakhir ke alat: {st.session_state['_kipas_model_last']}.</small>"
                       if st.session_state.get("_kipas_model_last") else "<br><small>Belum ada perintah kipas yang dikirim sesi ini.</small>")
                    if st.session_state.get("s_kipas_model", True)
                    else " Kipas ikut batas suhu min/maks di halaman Kontrol.")))
    elif pred.get("suhu_err"):
        st.caption(f"⚠️ Cabang suhu model tidak bisa dipakai: {pred['suhu_err']}")


def _dashboard(cfg):
    link, err = ambil_link(cfg)
    if link is None:
        callout("danger", err)
        return
    h = siklus(link)
    umur = None if h is None else h["umur"]

    # --- status broker MQTT dan ESP32 ---
    status_ganda(link, umur)
    u_dht = link.dht_error_umur()
    if u_dht is not None and u_dht <= core.DATA_KEDALUWARSA_S:
        pakai = h is not None and not h["reading"].get("dht_ok", True)
        callout("danger", "<b>Sensor suhu dan kelembapan udara bermasalah.</b> "
                          + ("Angka suhu dan udara yang tampil adalah nilai terakhir yang valid; kelembapan tanah tetap terbaru. "
                             if pakai else "Prediksi dan penyiraman otomatis ditahan dulu. ")
                          + "Periksa kabel dan sambungan sensor di alat.")
    if h is None:
        dashboard_kosong(link)
        return
    r, pred = h["reading"], h["pred"]
    kelas = "Tidak yakin" if pred["status"] == "tidak_yakin" else pred["label"]
    warna_k = WARNA[kelas][3]
    kipas, ket_k, pompa, ket_p = teks_perangkat(link)
    lama = not h["segar"]
    ABU = "#A2AC8B"
    if lama:
        terakhir = datetime.fromtimestamp(time.time() - umur, WIB)
        lalu = f"{umur:.0f} detik" if umur < 120 else f"{umur/60:.0f} menit"
        callout("warn", f"<b>Data belum diperbarui.</b> Terakhir diterima pukul {terakhir:%H:%M:%S} WIB ({lalu} lalu). "
                        "Angka di bawah adalah data terakhir, bukan kondisi saat ini. Penyiraman otomatis ditunda sampai data baru masuk.")
        warna_k = ABU

    d_row(d_card("Kelembapan Tanah", f"{r['soil_pct']:.1f}", "%" + (" · data lama" if lama else ""), warna_k),
          d_card("Suhu", f"{r['temperature']:.1f}",
                 "°C" + (f" · {pred['suhu']['label']}" if pred.get("suhu") and not lama else "") + (" · data lama" if lama else ""),
                 ABU if lama else "#E07B00"),
          d_card("Kelembapan Udara", f"{r['humidity']:.0f}", "%RH" + (" · data lama" if lama else ""), ABU if lama else "#378ADD"))
    w_kipas, w_pompa = (ABU, ABU) if lama else (warna_nyala(kipas), warna_nyala(pompa))
    d_row(d_box("Prediksi AI", kelas, f"tingkat keyakinan {pred['conf']*100:.0f}%", warna_k),
          d_box("Kipas", kipas, ket_k + (" · status terakhir" if lama else ""), w_kipas),
          d_box("Pompa", pompa, ket_p + (" · status terakhir" if lama else ""), w_pompa))
    if kelas == "Terlalu Basah":
        callout("danger", "⚠️ <b>Peringatan: tanah terlalu basah.</b> Pompa dikunci dan tidak akan menyiram. "
                          "Periksa genangan air dan drainase.")
    st.markdown(f"<div class='d-last'>Data terakhir diterima pukul {datetime.fromtimestamp(time.time() - umur, WIB):%H:%M:%S} WIB"
                f" · penyiraman otomatis: {'aktif' if h['auto'] else 'mati'}</div>", unsafe_allow_html=True)

    _blok_penjelasan(h)
    _blok_prediksi(h)

    st.markdown("<div class='d-section'>Grafik sensor</div>", unsafe_allow_html=True)
    if len(link.riwayat()) < 2:
        st.caption("Mengumpulkan data untuk grafik…")
    elif go is None:
        _grafik(link)
        st.caption("Pasang plotly (pip install plotly) untuk grafik yang lebih lengkap.")
    else:
        _grafik_plotly(link, pred)
    _tabel_riwayat(link)


# ============================================================
# ASISTEN AI (LLM, opsional): menjelaskan hasil model. Sistem inti tidak bergantung padanya.
# ============================================================
LLM_SYSTEM = (
    "Kamu adalah asisten sistem irigasi tetes cerdas Terra (buatan Tim Four of a Kind) untuk PETANI AWAM. Aturan bahasa: pakai bahasa Indonesia "
    "sehari-hari, kalimat pendek, ramah, langsung ke inti (jawaban biasanya 2-5 kalimat). Hindari istilah teknis seperti "
    "VPD, PWM, confidence, MQTT, threshold, cooldown; bila terpaksa memakainya, jelaskan artinya dengan kata sederhana "
    "(mis. 'tenaga pompa', 'jeda menunggu air meresap', 'tingkat keyakinan'). Beri langkah praktis yang bisa dilakukan petani. "
    "Gunakan HANYA informasi pada bagian KONTEKS (INFO SISTEM dan DATA SAAT INI). Jangan mengarang nilai sensor, keyakinan, "
    "kelas prediksi, atau status perangkat. Bila data yang ditanyakan tidak ada di konteks, katakan datanya belum tersedia. "
    "Prediksi kelas berasal dari model machine learning (bukan darimu); tugasmu menerjemahkan hasilnya menjadi penjelasan "
    "yang mudah dipahami dan memberi saran. Saranmu hanya masukan berbasis data, bukan pengganti pengecekan langsung di lahan."
)
PROMPT_JELASKAN = (
    "Jelaskan hasil prediksi saat ini untuk petani awam dalam 3-4 kalimat pendek. Mulai dengan kesimpulan kondisi tanah "
    "(sangat kering / agak kering / cukup / terlalu basah) beserta angka kelembapan tanahnya. Lalu katakan apa yang sedang "
    "dilakukan sistem (menyiram, menunda, atau tidak menyiram) dan alasannya dengan kata sederhana. Tutup dengan satu saran "
    "praktis. Jangan memakai istilah teknis dan jangan membuat daftar.")
LLM_MODEL_AWAL = {"Gemini (API)": "gemini-3.6-flash", "Claude (API)": "claude-haiku-5-5", "Ollama (lokal)": "llama3.1"}


def info_sistem():
    """Penjelasan tetap tentang sistem (tidak butuh data sensor), dibuat dari konstanta aplikasi."""
    rencana = "; ".join(f"{k}: " + (f"pompa PWM {v['pwm']}% selama {v['durasi_s']} detik" if v["pwm"] else "pompa mati")
                        for k, v in PUMP_PLAN.items())
    return (
        "Sistem Terra (kepanjangan: Tani Efisien Responsif Ramah Air, buatan Tim Four of a Kind): ESP32 membaca kelembapan tanah (sensor kapasitif) serta suhu dan kelembapan udara (DHT11), "
        "mengirimnya lewat MQTT ke aplikasi Streamlit. Model machine learning (scikit-learn) di aplikasi menggolongkan "
        "tanah menjadi 4 kelas: Sangat Kering, Agak Kering, Cukup, Terlalu Basah. Fitur model: kelembapan tanah, suhu, "
        "kelembapan udara, dan VPD (seberapa haus udara; VPD tinggi membuat tanah lebih cepat kering).\n"
        f"Rencana pompa per kelas: {rencana}. 'Terlalu Basah' mengunci pompa dan memunculkan peringatan.\n"
        f"Pengaman: bila keyakinan model di bawah {CONFIDENCE_THRESHOLD*100:.0f}% hasilnya 'Tidak yakin' dan pompa tidak menyala; "
        f"jeda minimal antar penyiraman {COOLDOWN_S//60} menit (masa resap); tidak menyiram pukul "
        f"{JAM_MALAM_MULAI}.00-0{JAM_MALAM_SELESAI}.00 WIB; data sensor lebih tua dari {DATA_KEDALUWARSA_S} detik dianggap tidak segar; "
        f"durasi satu perintah pompa maksimal {MAKS_DURASI_S} detik; ESP32 mematikan pompa sendiri setelah durasi habis atau MQTT putus.\n"
        f"Kipas: menyala otomatis di suhu >= batas maks dan mati di <= batas min (bisa diatur {SUHU_BATAS[0]:.0f}-{SUHU_BATAS[1]:.0f} C), "
        "atau dikendalikan manual dari halaman Kontrol.\n"
        "Halaman aplikasi: Monitoring (data dan prediksi), Kontrol (kipas dan pompa), Asisten (tanya-jawab)."
    )


def ringkas_konteks(link, h):
    """Teks konteks untuk LLM, dibuat hanya dari data yang benar-benar ada."""
    r, p, d = h["reading"], h["pred"], h["dec"]
    kelas = "Tidak yakin" if p["status"] == "tidak_yakin" else p["label"]
    baris = [
        f"Waktu (WIB): {h['now']:%Y-%m-%d %H:%M:%S}",
        f"Umur data sensor: {h['umur']:.0f} detik ({'segar' if h['segar'] else 'TIDAK segar'})",
        f"Kelembapan tanah: {r['soil_pct']:.1f} %",
        f"Suhu udara: {r['temperature']:.1f} C",
        f"Kelembapan udara: {r['humidity']:.0f} %RH",
        f"VPD: {p['vpd']:.2f} kPa",
        f"Prediksi model ({p['sumber']}): {kelas}, keyakinan {p['conf']*100:.0f}%",
        "Peluang tiap kelas: " + ", ".join(f"{k} {v*100:.0f}%" for k, v in p["probs"].items()),
        f"Keputusan pompa: {d['alasan']}",
        f"Pompa otomatis di aplikasi: {'aktif' if h['auto'] else 'mati'}",
    ]
    st_dev, _ = link.get_status()
    if st_dev:
        if "kipas" in st_dev:
            baris.append(f"Kipas: {'nyala' if st_dev['kipas'] else 'mati'} (mode {st_dev.get('mode_kipas', '?')})")
        if "pompa_pwm" in st_dev:
            baris.append(f"Pompa: PWM {st_dev['pompa_pwm']}%")
    else:
        baris.append("Status kipas/pompa dari ESP32: belum ada laporan")
    rw = link.riwayat()
    if len(rw) >= 2:
        soil = [x["soil_pct"] for x in rw]
        menit = (rw[-1]["ts"] - rw[0]["ts"]) / 60
        baris.append(f"Riwayat {len(rw)} sampel (~{menit:.1f} menit): tanah awal {soil[0]:.1f}% -> akhir {soil[-1]:.1f}%, "
                     f"min {min(soil):.1f}%, maks {max(soil):.1f}%, rata-rata {sum(soil)/len(soil):.1f}%; "
                     f"suhu rata-rata {sum(x['temperature'] for x in rw)/len(rw):.1f} C")
    else:
        baris.append("Riwayat: belum cukup sampel")
    return "\n".join(baris)


def _http_json(url, payload, headers, timeout=90):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tanya_llm(penyedia, model, kunci, host, konteks, riwayat_chat, pertanyaan):
    """Kembalikan (ok, teks). Tidak pernah melempar error: kegagalan jadi pesan biasa."""
    sistem = f"{LLM_SYSTEM}\n\nKONTEKS:\n{konteks}"
    riwayat_chat = [m for m in riwayat_chat if not m["text"].startswith("⚠️")]     # jangan kirim pesan error sebagai konteks
    try:
        if penyedia.startswith("Claude"):
            if not kunci:
                return False, "API key Claude belum diisi."
            msgs = [{"role": "user" if m["role"] == "user" else "assistant", "content": m["text"]} for m in riwayat_chat[-6:]]
            while msgs and msgs[0]["role"] != "user":       # Claude mewajibkan percakapan diawali pesan pengguna
                msgs.pop(0)
            msgs.append({"role": "user", "content": pertanyaan})
            data = _http_json("https://api.anthropic.com/v1/messages",
                              {"model": model, "max_tokens": 700, "system": sistem, "messages": msgs},
                              {"x-api-key": kunci, "anthropic-version": "2023-06-01"})
            teks = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()
        elif penyedia.startswith("Gemini"):
            if not kunci:
                return False, "API key Gemini belum diisi."
            isi = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["text"]}]}
                   for m in riwayat_chat[-6:]]
            isi.append({"role": "user", "parts": [{"text": pertanyaan}]})
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            badan = {"system_instruction": {"parts": [{"text": sistem}]}, "contents": isi}
            try:        # penalaran "low" supaya jawaban cepat; bila model menolak parameter ini, ulangi tanpa itu
                data = _http_json(url, {**badan, "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}}},
                                  {"x-goog-api-key": kunci})
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                data = _http_json(url, badan, {"x-goog-api-key": kunci})
            bagian = data["candidates"][0]["content"]["parts"]
            teks = "".join(b.get("text", "") for b in bagian).strip()
        else:
            msgs = [{"role": "system", "content": sistem}]
            msgs += [{"role": "user" if m["role"] == "user" else "assistant", "content": m["text"]} for m in riwayat_chat[-6:]]
            msgs.append({"role": "user", "content": pertanyaan})
            data = _http_json(host.rstrip("/") + "/api/chat", {"model": model, "messages": msgs, "stream": False}, {}, timeout=120)
            teks = data["message"]["content"].strip()
        return (True, teks) if teks else (False, "LLM mengembalikan jawaban kosong.")
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:
            detail = ""
        return False, f"LLM menolak permintaan (HTTP {e.code}). {detail[:200]}"
    except (TimeoutError, socket.timeout):
        return False, ("Waktu tunggu habis: layanan LLM tidak menjawab dalam 90 detik. Periksa internet atau firewall, "
                       "atau coba model yang lebih cepat (mis. gemini-3.5-flash-lite) di Pengaturan LLM.")
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout)):
            return False, "Waktu tunggu habis saat menyambung ke layanan LLM. Periksa internet atau firewall."
        return False, f"Tidak bisa menghubungi layanan LLM (periksa internet / alamat): {e.reason}"
    except Exception as e:
        return False, f"Gagal memproses jawaban LLM ({type(e).__name__})."


def _kunci_gemini(nama="GEMINI_API_KEY"):
    k = os.environ.get(nama, "")
    if not k and any(p.is_file() for p in (Path.home() / ".streamlit" / "secrets.toml",
                                            BASE_DIR / ".streamlit" / "secrets.toml", Path.cwd() / ".streamlit" / "secrets.toml")):
        try:                      # st.secrets hanya disentuh bila berkasnya ada (kalau tidak, Streamlit menampilkan kotak error)
            k = str(st.secrets.get(nama, ""))
        except Exception:
            k = ""
    return k


def tombol_lebar(label, **kw):
    for extra in ({"width": "stretch"}, {"use_container_width": True}):
        try:
            return st.button(label, **extra, **kw)
        except TypeError:
            continue
    return st.button(label, **kw)


SARAN_TANYA = [
    "Kenapa prediksinya seperti ini?", "Apa yang sebaiknya saya lakukan sekarang?", "Ringkas kondisi tanah beberapa menit terakhir",
    "Apakah tanah saya perlu disiram sekarang?", "Kenapa pompa belum menyala?", "Seberapa yakin model dengan prediksinya?",
    "Apakah suhu dan kelembapan udara saat ini wajar?", "Apa arti VPD pada data saya?", "Apakah tren kelembapan tanah naik atau turun?",
    "Apakah kipas sedang menyala, dan kenapa?", "Apakah ada data yang tidak tersedia atau tidak segar?",
    "Jelaskan kondisi kebun saya dengan bahasa sederhana",
]


def _avatar_terra():
    p = BASE_DIR / "Image" / "maskot_terra.png"
    return str(p) if p.exists() else "🌱"


def _gulir_ke_bawah():
    """Gulirkan halaman ke pesan terbaru (best effort; tidak memengaruhi fungsi bila gagal)."""
    try:
        import streamlit.components.v1 as components
        components.html(
            "<script>const d=window.parent.document;"
            "for(const q of ['[data-testid=\"stMain\"]','[data-testid=\"stAppViewContainer\"] section.main','section.main']){"
            "const e=d.querySelector(q); if(e) e.scrollTo({top:e.scrollHeight,behavior:'smooth'});}</script>", height=0)
    except Exception:
        pass


def _kolom_chat():
    """st.chat_input bila ada (menempel di bawah halaman seperti chatbot umumnya); selain itu formulir biasa."""
    if hasattr(st, "chat_input"):
        return st.chat_input("Ketik pertanyaan tentang kebun Anda…")
    with st.form("w_llm_form", clear_on_submit=True):
        t = st.text_input("Pertanyaan")
        return t.strip() if st.form_submit_button("Kirim") and t.strip() else None


def konteks_penuh():
    """INFO SISTEM (selalu ada) + DATA SAAT INI (hanya bila ESP32/demo sudah mengirim data)."""
    data = st.session_state.get("ctx_llm") or ("Belum ada data sensor dari ESP32. Nilai sensor, prediksi, keyakinan, dan "
                                                 "status kipas/pompa saat ini TIDAK tersedia; jangan menyebut angka apa pun.")
    return f"INFO SISTEM:\n{info_sistem()}\n\nDATA SAAT INI:\n{data}"


def panel_asisten():
    ss = st.session_state
    chat = ss.setdefault("chat_llm", [])
    ui = ss.get("ctx_ui")
    nama = list(LLM_MODEL_AWAL)
    penyedia = ss.get("s_llm_penyedia", nama[0])
    if penyedia not in LLM_MODEL_AWAL:
        penyedia = nama[0]
    model = ss.get("s_llm_model_" + penyedia[:3], LLM_MODEL_AWAL[penyedia])

    # ---- kepala ringkas + status data langsung ----
    if ui:
        chips = [f"🏷️ {ui['kelas']}", f"🌱 Tanah {ui['soil']:.0f}%", f"🌡️ {ui['suhu']:.0f} °C",
                 f"💧 Udara {ui['udara']:.0f}%", f"🎯 Yakin {ui['conf']*100:.0f}%"]
        if not ui["segar"]:
            chips.append("⚠️ data tidak segar")
    else:
        chips = ["⏳ Belum ada data sensor · asisten tetap bisa menjelaskan sistem"]
    st.markdown("<div class='as-hero as-compact'><h2>🤖 Asisten Terra</h2>"
                "<div class='as-chips'>" + "".join(f"<span class='as-chip'>{c}</span>" for c in chips) + "</div></div>",
                unsafe_allow_html=True)

    # ---- pengaturan & konteks (kotak lipat) ----
    with st.expander(f"⚙️ Pengaturan LLM · {penyedia} · {model}", expanded=not any(ss.get("s_llm_kunci_" + p) for p in ("Cla", "Gem"))):
        penyedia = st.selectbox("Penyedia", nama, index=nama.index(penyedia), key="w_llm_penyedia")
        ss["s_llm_penyedia"] = penyedia
        model = keep(st.text_input, "llm_model_" + penyedia[:3], LLM_MODEL_AWAL[penyedia], "Nama model")
        kunci, host = "", ""
        if penyedia.startswith(("Claude", "Gemini")):
            claude = penyedia.startswith("Claude")
            env = "ANTHROPIC_API_KEY" if claude else "GEMINI_API_KEY"
            kunci = keep(st.text_input, "llm_kunci_" + penyedia[:3], _kunci_gemini(env), f"API key {'Claude' if claude else 'Gemini'}",
                         type="password", help=f"Atau set variabel lingkungan {env} / .streamlit/secrets.toml. Jangan taruh key di kode atau laporan.")
        else:
            host = keep(st.text_input, "llm_host", "http://localhost:11434", "Alamat Ollama")
        st.caption("Kunci hanya disimpan di sesi ini dan tidak ditulis ke berkas.")
        if st.button("🔌 Tes koneksi LLM", key="w_llm_tes"):
            t0 = time.perf_counter()
            with st.spinner("Menguji…"):
                ok_t, balas = tanya_llm(penyedia, model, kunci, host, "Ini hanya tes koneksi.", [], "Balas dengan satu kata: OK")
            dt = time.perf_counter() - t0
            callout("info" if ok_t else "danger", (f"✅ Tersambung ({dt:.1f} detik). Jawaban: {balas[:80]}" if ok_t else f"⚠️ {balas}"))
    with st.expander("📋 Data yang dikirim ke asisten sebagai konteks"):
        st.code(konteks_penuh(), language="text")
        st.caption("Diperbarui setiap Anda mengirim pertanyaan. Tanpa data sensor, asisten tetap bisa menjelaskan cara kerja sistem.")

    # ---- pertanyaan cepat ----
    pilih = None

    def _grid_saran(prefix):
        global_pilih = None
        for baris in range(0, len(SARAN_TANYA), 3):
            cols = st.columns(3, gap="small")
            for j, q in enumerate(SARAN_TANYA[baris:baris + 3]):
                with cols[j]:
                    if tombol_lebar(q, key=f"w_llm_{prefix}{baris + j}"):
                        global_pilih = q
        return global_pilih

    if not chat:
        st.markdown("<div class='as-welcome'><b>Mau tahu apa tentang kebun Anda hari ini?</b>"
                    "<p>Pilih salah satu pertanyaan atau ketik sendiri di kolom bawah. Asisten memakai data nyata dari alat, "
                    "dan akan bilang bila datanya belum ada. Tanpa data pun ia tetap bisa menjelaskan cara kerja sistem.</p></div>", unsafe_allow_html=True)
        pilih = _grid_saran("s")
    else:
        for m in chat:
            if m["role"] == "user":
                with st.chat_message("user", avatar="🧑\u200d🌾"):
                    st.markdown("<span class='as-u'></span>" + m["text"], unsafe_allow_html=True)
            else:
                with st.chat_message("assistant", avatar=_avatar_terra()):
                    st.markdown(m["text"])
        with st.expander("💡 Saran pertanyaan"):
            pilih = _grid_saran("t")
        if st.button("🗑️ Hapus percakapan", key="w_llm_clear"):
            ss["chat_llm"] = []
            st.rerun()
    st.caption("Jawaban asisten adalah saran berbasis data yang tampil, bukan pengganti sistem keselamatan. "
               "Pompa dan kipas tetap berjalan tanpa LLM.")
    if ss.pop("_gulir_chat", False):
        _gulir_ke_bawah()

    # ---- kolom ketik (menempel di bawah) lalu proses pertanyaan ----
    ketik = _kolom_chat()
    pertanyaan = pilih or (ketik.strip() if ketik and ketik.strip() else None)
    if pertanyaan:
        with st.spinner("Menyusun jawaban…"):
            ok, jawab = tanya_llm(penyedia, model, kunci, host, konteks_penuh(), chat, pertanyaan)
        chat.append({"role": "user", "text": pertanyaan})
        chat.append({"role": "model", "text": jawab if ok else f"⚠️ {jawab}"})
        ss["_gulir_chat"] = True
        st.rerun()


def page_asisten(cfg):
    link, err = ambil_link(cfg)
    if link is None:
        callout("danger", err)
    else:
        siklus(link)                      # segarkan konteks (data sensor, prediksi) sebelum bertanya
    panel_asisten()


def page_monitoring(cfg):
    st.markdown("<div class='v-section-title' style='margin-top:10px;'>Monitoring</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-section-sub'>Nilai sensor dan status perangkat yang diterima dari ESP32 lewat MQTT.</div>",
                unsafe_allow_html=True)
    bundle, pesan = get_model()
    if bundle is None:
        callout("warn", f"<b>Model ML belum tersedia</b> ({pesan}). Sementara ini keputusan memakai <b>tabel acuan</b> "
                        "(batas 25/50/75% + pergeseran VPD), bukan machine learning.")
    elif bundle["info"].get("sumber_data") == "simulasi":
        callout("danger", "<b>Model ini dilatih dari data SIMULASI.</b> Hanya untuk menguji alur. "
                          "Latih ulang dengan data sensor asli.")
    link, _err = ambil_link(cfg)
    if link is not None:
        _diagnostik(link, cfg)          # di luar fragment supaya tidak menutup sendiri tiap 2 detik
    auto_refresh(_dashboard, cfg)
    panel_kelas()


def panel_kelas():
    info = {
        "Sangat Kering": ("Tanah berdebu atau retak, tidak menggumpal saat diremas, terasa kering di ujung jari.",
                          "di bawah 25% (30% bila VPD ≥ 1,2 kPa)"),
        "Agak Kering": ("Tanah terasa sedikit lembap dan dingin, menggumpal lemah lalu hancur saat disentuh.", "25–50%"),
        "Cukup": ("Tanah lembap, menggumpal bila diremas, tidak mengeluarkan air.", "50–75%"),
        "Terlalu Basah": ("Tanah mengilap dan lengket, air menetes saat diremas, atau ada genangan.", "75% ke atas"),
    }
    section_title("Arti empat kelas", "Label data berasal dari <b>tes sentuh</b> saat pengumpulan data, bukan dari ambang sensor. "
                                       "Angka soil_pct hanya acuan pembanding.")
    col_a, col_b = st.columns(2, gap="medium")
    for i, nama in enumerate(core.CLASSES):
        rencana = core.PUMP_PLAN[nama]
        bg, br, ink, _ = WARNA[nama]
        aksi = (f"PWM {rencana['pwm']}% selama {rencana['durasi_s']} detik" if rencana["pwm"] else
                ("Pompa dikunci (tidak pernah menyiram)" if nama == "Terlalu Basah" else "Tidak menyiram"))
        with (col_a if i % 2 == 0 else col_b):
            with st.expander(f"{i + 1}. {nama}", expanded=True):
                st.markdown(f"<span class='v-badge' style='background:{bg};border-color:{br};color:{ink};'>{aksi}</span>",
                            unsafe_allow_html=True)
                st.markdown(f"**Tes sentuh:** {info[nama][0]}")
                st.markdown(f"**Acuan soil_pct:** {info[nama][1]}")
    section_title("Aturan penjaga", "Dijalankan setelah prediksi. Aturan ini hanya boleh menahan penyiraman.")
    aturan = pd.DataFrame([
        ["Keyakinan model", f"di bawah {core.CONFIDENCE_THRESHOLD:.2f}", "Tampil “Tidak yakin”, pompa mati"],
        ["Kelas", "Cukup atau Terlalu Basah", "Pompa mati (Terlalu Basah dikunci)"],
        ["Jam", f"{core.JAM_MALAM_MULAI}.00–0{core.JAM_MALAM_SELESAI}.00 WIB", "Penyiraman ditahan"],
        ["Masa resap", f"{core.COOLDOWN_S // 60} menit sejak penyiraman terakhir", "Penyiraman ditahan"],
        ["Data sensor", f"lebih tua dari {core.DATA_KEDALUWARSA_S} detik", "Perintah ditahan"],
        ["Durasi perintah", f"maksimal {core.MAKS_DURASI_S} detik", "Dipotong oleh aplikasi"],
        ["Failsafe di ESP32", "durasi habis atau koneksi putus", "ESP32 mematikan pompa sendiri"],
    ], columns=["Aturan", "Kondisi", "Akibat"])
    df_show(aturan, hide_index=True)
    callout("warn", "Nilai PWM, durasi, dan masa resap adalah <b>nilai awal</b>. Sesuaikan setelah pengujian pompa dan emitter "
                    "(ubah <code>PUMP_PLAN</code> dan <code>COOLDOWN_S</code> di bagian logika inti <code>app.py</code>).")


# ============================================================
# HALAMAN: KONTROL
# ============================================================
def _status_kontrol(cfg):
    link, err = ambil_link(cfg)
    if link is None:
        callout("danger", err)
        return
    h = siklus(link)
    status_bar(link, None if h is None else h["umur"])
    if h is None:
        menunggu(link)
        return
    kipas, ket_k, pompa, ket_p = teks_perangkat(link)
    pred = h["pred"]
    m = st.columns(4, gap="small")
    m[0].markdown(stat(f"{h['reading']['temperature']:.0f} °C", "suhu sekarang", "🌡️"), unsafe_allow_html=True)
    m[1].markdown(stat(kipas, f"kipas · {ket_k}", "🌀", warna_nyala(kipas)), unsafe_allow_html=True)
    m[2].markdown(stat(pompa, f"pompa · {ket_p}", "🚰", warna_nyala(pompa)), unsafe_allow_html=True)
    kelas = "Tidak yakin" if pred["status"] == "tidak_yakin" else pred["label"]
    m[3].markdown(stat(kelas, f"kelas tanah · {h['reading']['soil_pct']:.0f}%", "🏷️"), unsafe_allow_html=True)


def _sinkron(key, nilai_dev, kunci_last, awal=False):
    """Samakan toggle dengan keadaan perangkat, hanya saat laporan ESP32 berubah (agar klik pengguna tidak tertimpa)."""
    ss = st.session_state
    if key not in ss:
        ss[key] = awal if nilai_dev is None else bool(nilai_dev)
        ss[kunci_last] = nilai_dev
    elif nilai_dev is not None and ss.get(kunci_last) != nilai_dev:
        ss[key] = bool(nilai_dev)
        ss[kunci_last] = nilai_dev


def _nilai(key, default):
    ss = st.session_state
    return ss.get("w_" + key, ss.get("s_" + key, default))


def _flip(key, cb=None, args=()):
    ss = st.session_state
    ss[key] = not bool(ss.get(key, False))
    if cb:
        cb(*args)


def tombol_bulat(label, key, cb=None, args=(), disabled=False, ket=None):
    """Tombol bulat ON/OFF: merah saat mati, hijau saat nyala. Nilainya disimpan di session_state[key]."""
    on = bool(st.session_state.get(key, False))
    st.markdown(f"<div class='tb-label tbm tbm-{'on' if on else 'off'}'>{label}</div>", unsafe_allow_html=True)
    st.button("ON" if on else "OFF", key=f"tb_{'on' if on else 'off'}_{key}", on_click=_flip,
              args=(key, cb, args), disabled=disabled)
    if ket:
        st.markdown(f"<div class='tb-ket'>{ket}</div>", unsafe_allow_html=True)


def _kirim_kipas(cfg, nama):
    ss = st.session_state
    link, _ = ambil_link(cfg)
    if link is None:
        return False, "Library MQTT belum terpasang."
    lo, hi = _nilai("kipas_min", 26.0), _nilai("kipas_max", 29.0)
    if ss.get("w_kipas_auto", True):
        ok, pesan = link.publish_kipas("auto", lo, hi)
    else:
        ok, pesan = link.publish_kipas("manual", lo, hi, state="on" if ss.get("w_kipas_on") else "off")
    catat("Kipas", nama, ok, pesan)
    return ok, pesan


def _cb_batas(cfg):
    """Nilai suhu min/maks diubah di kartu Mode otomatis -> langsung dikirim ke ESP32 bila valid."""
    ss = st.session_state
    lo, hi = float(_nilai("kipas_min", 26.0)), float(_nilai("kipas_max", 29.0))
    _, err = core.kipas_payload("auto", lo, hi)
    if err:
        ss["_hasil_kipas"] = (False, err)
        return
    ss["_hasil_kipas"] = _kirim_kipas(cfg, "Batas suhu dikirim")


def _cb_kipas_model(cfg):
    """Tombol 'Kipas ikut model AI' dimatikan -> kembalikan kipas ke mode otomatis (batas suhu) di ESP32."""
    ss = st.session_state
    if ss.get("s_kipas_model"):
        ss["_hasil_kipas"] = (True, "Kipas sekarang mengikuti prediksi suhu model AI.")
        return
    link, _ = ambil_link(cfg)
    if link is None:
        return
    lo, hi = float(_nilai("kipas_min", 26.0)), float(_nilai("kipas_max", 29.0))
    ok, pesan = link.publish_kipas("auto", lo, hi)
    catat("Kipas", "Kembali ke mode otomatis (batas suhu)", ok, pesan)
    ss["_hasil_kipas"] = (ok, pesan)


def _cb_kipas(cfg, nama):
    st.session_state["_hasil_kipas"] = _kirim_kipas(cfg, nama)


def malam_sekarang():
    """True bila aturan malam (18.00-05.00 WIB) sedang berlaku, memakai jam uji bila dipilih."""
    ss = st.session_state
    return core.is_malam(core.sekarang_wib(KUNCI_JAM.get(ss.get("s_jam", "Jam sekarang (WIB)"))))


PESAN_MALAM = (f"Pompa tidak bisa dinyalakan pukul {JAM_MALAM_MULAI}.00-0{JAM_MALAM_SELESAI}.00 WIB "
               "(aturan malam). Coba lagi besok pagi.")


def _cb_pompa(cfg):
    ss = st.session_state
    link, _ = ambil_link(cfg)
    if link is None:
        return
    pwm, dur = int(_nilai("man_pwm", 60)), int(_nilai("man_dur", 5))
    if ss.get("w_pompa_man") and malam_sekarang():
        ss["w_pompa_man"] = False
        ss["_hasil_pompa"] = (False, PESAN_MALAM)
        catat("Pompa", "Manual NYALA ditolak (malam)", False, PESAN_MALAM)
        return
    if ss.get("w_pompa_man"):
        ok, pesan = link.publish_pompa(pwm, dur)
        catat("Pompa", f"Manual NYALA PWM {pwm}% / {dur} dtk", ok, pesan)
        if not ok:
            ss["w_pompa_man"] = False        # perintah gagal: kembalikan toggle
    else:
        ok, pesan = link.publish_pompa(0, 0)
        catat("Pompa", "Manual MATI", ok, pesan)
    ss["_hasil_pompa"] = (ok, pesan)


def _ctrl_kipas(cfg):
    ss = st.session_state
    link, err = ambil_link(cfg)
    if link is None:
        callout("danger", err)
        return
    s, _ = link.get_status()
    _sinkron("w_kipas_auto", None if not s or "mode_kipas" not in s else s["mode_kipas"] == "auto",
             "_dev_kipas_auto", awal=True)
    _sinkron("w_kipas_on", None if not s or "kipas" not in s else bool(s["kipas"]), "_dev_kipas_on")
    bundle, _ = get_model()
    punya_suhu = bool(bundle and bundle.get("suhu"))
    ikut = punya_suhu and bool(ss.get("s_kipas_model", True))
    if punya_suhu:
        ss.setdefault("s_kipas_model", True)
        _, mid, _ = st.columns([1, 1, 1])
        with mid:
            tombol_bulat("Kipas ikut model AI", "s_kipas_model", _cb_kipas_model, (cfg,),
                         ket="Panas → nyala, Dingin/Normal → mati")
        if ikut:
            callout("info", "🤖 Kipas dikendalikan <b>model AI</b>: menyala saat model memprediksi suhu <b>Panas</b>, mati saat "
                            "<b>Dingin</b> atau <b>Normal</b>. Matikan tombol di atas untuk memakai batas suhu atau kontrol manual.")
    a, b = st.columns(2, gap="medium")
    with a:
        tombol_bulat("Mode otomatis", "w_kipas_auto", _cb_kipas, (cfg, "Mode kipas diubah"),
                     disabled=ikut, ket="ikut batas suhu")
        aktif_batas = bool(ss.get("w_kipas_auto")) and not ikut
        st.markdown("<div class='tb-sub'>Batas suhu mode otomatis</div>", unsafe_allow_html=True)
        x, y = st.columns(2, gap="small")
        smin = keep(x.number_input, "kipas_min", 26.0, "Suhu min (kipas mati) °C", min_value=core.SUHU_BATAS[0],
                    max_value=core.SUHU_BATAS[1], step=0.5, format="%.1f", on_change=_cb_batas, args=(cfg,),
                    disabled=not aktif_batas)
        smax = keep(y.number_input, "kipas_max", 29.0, "Suhu maks (kipas nyala) °C", min_value=core.SUHU_BATAS[0],
                    max_value=core.SUHU_BATAS[1], step=0.5, format="%.1f", on_change=_cb_batas, args=(cfg,),
                    disabled=not aktif_batas)
        _, err_k = core.kipas_payload("auto", smin, smax)
        if not aktif_batas:
            st.markdown("<div class='tb-ket'>Nyalakan Mode otomatis (dan matikan Kipas ikut model AI) untuk mengubah batas.</div>",
                        unsafe_allow_html=True)
        elif err_k:
            callout("danger", err_k)
        else:
            tersimpan = None
            if s and "suhu_min" in s and "suhu_max" in s:
                try:
                    tersimpan = (float(s["suhu_min"]), float(s["suhu_max"]))
                except (TypeError, ValueError):
                    tersimpan = None
            if tersimpan is None:
                st.markdown(f"<div class='tb-ket'>Kipas <b>nyala</b> di ≥ {smax:.1f} °C dan <b>mati</b> di ≤ {smin:.1f} °C. "
                            "Nilai dikirim otomatis setelah diubah.</div>", unsafe_allow_html=True)
            elif abs(tersimpan[0] - smin) < 0.05 and abs(tersimpan[1] - smax) < 0.05:
                st.markdown(f"<div class='tb-ket'>✅ ESP32 memakai batas {tersimpan[0]:.1f} / {tersimpan[1]:.1f} °C</div>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='tb-ket'>⏳ ESP32 masih memakai {tersimpan[0]:.1f} / {tersimpan[1]:.1f} °C. "
                            "Tekan tombol kirim ulang.</div>", unsafe_allow_html=True)
        st.markdown("<div class='tbs'></div>", unsafe_allow_html=True)
        if st.button("📤 Kirim ulang batas suhu", key="w_btn_kipas_simpan", disabled=bool(err_k) or not aktif_batas):
            ss["_hasil_kipas"] = _kirim_kipas(cfg, "Batas suhu dikirim")
    with b:
        tombol_bulat("Kipas (manual)", "w_kipas_on", _cb_kipas, (cfg, "Kipas manual diubah"),
                     disabled=ikut or bool(ss.get("w_kipas_auto")),
                     ket="aktif bila mode otomatis OFF")
    if ss.get("_hasil_kipas"):
        ok, pesan = ss["_hasil_kipas"]
        st.caption(("✅ " if ok else "⚠️ ") + pesan)


def _ctrl_pompa(cfg):
    ss = st.session_state
    link, err = ambil_link(cfg)
    if link is None:
        callout("danger", err)
        return
    s, _ = link.get_status()
    _sinkron("w_pompa_man", None if not s or "pompa_pwm" not in s else s["pompa_pwm"] > 0, "_dev_pompa")
    ss.setdefault("s_auto_pompa", True)
    a, b = st.columns(2, gap="medium")
    with a:
        tombol_bulat("Pompa otomatis", "s_auto_pompa", ket="ikut keputusan model AI")
    with b:
        malam = malam_sekarang()
        tombol_bulat("Pompa (manual)", "w_pompa_man", _cb_pompa, (cfg,), disabled=malam and not ss.get("w_pompa_man"),
                     ket="terkunci di malam hari" if malam else "memakai PWM dan durasi di atas")
    if malam_sekarang():
        callout("warn", f"🌙 <b>Aturan malam aktif ({JAM_MALAM_MULAI}.00-0{JAM_MALAM_SELESAI}.00 WIB).</b> Pompa tidak bisa "
                        "dinyalakan, baik otomatis maupun manual, supaya tanaman tidak terlalu basah dan air tidak terbuang.")
    if ss["s_auto_pompa"]:
        callout("warn", "Mode otomatis <b>aktif</b>: aplikasi mengirim perintah pompa saat model memutuskan tanah perlu "
                        "disiram, dan menghentikan pompa saat tanah Cukup atau Terlalu Basah.")
    if ss.get("_hasil_pompa"):
        ok, pesan = ss["_hasil_pompa"]
        st.caption(("✅ " if ok else "⚠️ ") + pesan)


def _penjelasan_suhu_kipas(smin, smax):
    """Penjelasan pengaturan suhu kipas (dua cara kerja: batas suhu min/maks atau prediksi suhu model AI)."""
    lo_b, hi_b = core.SUHU_BATAS
    with st.expander("ℹ️ Penjelasan pengaturan suhu kipas", expanded=False):
        st.markdown(
            "**Singkatnya:** kipas dijalankan agar udara di sekitar tanaman tidak terlalu panas. Ada dua cara mengaturnya, "
            "pilih salah satu.\n\n"
            "**1. Batas suhu (Suhu min dan Suhu maks)**\n"
            f"- **Suhu maks** adalah suhu saat kipas **mulai menyala**. Sekarang diatur **{smax:.1f} °C**.\n"
            f"- **Suhu min** adalah suhu saat kipas **kembali mati**. Sekarang diatur **{smin:.1f} °C**.\n"
            f"- Contoh dengan pengaturan sekarang: suhu naik sampai {smax:.1f} °C, kipas menyala. Kipas tetap menyala sampai suhu turun "
            f"ke {smin:.1f} °C, baru mati. Di antara dua angka itu kipas **tidak berubah** (tetap seperti keadaan sebelumnya), "
            "supaya tidak hidup-mati terus.\n"
            f"- Rentang yang bisa dipilih {lo_b:.0f} sampai {hi_b:.0f} °C. Suhu maks harus minimal {core.KIPAS_MIN_SELISIH:.0f} °C di atas suhu min.\n"
            "- Pengaturan ini disimpan di alat, jadi kipas tetap bekerja walau aplikasi ditutup atau internet putus.\n"
            "- Setelah mengubah angka, tekan **Simpan & kirim batas suhu**.\n\n"
            "**2. Kipas ikut model AI** (muncul bila model punya prediksi suhu)\n"
            "- Model menggolongkan suhu udara menjadi **Dingin**, **Normal**, atau **Panas** dari data latihnya. "
            "Kipas **menyala** saat **Panas**, dan **mati** saat Dingin atau Normal.\n"
            "- Saat cara ini aktif, tombol mode otomatis dan kipas manual terkunci, dan batas suhu di atas tidak dipakai untuk "
            "menyalakan kipas. Aplikasi harus tetap terbuka karena perintah dikirim dari aplikasi.\n"
            "- Matikan tombol **Kipas ikut model AI** untuk kembali memakai batas suhu atau kontrol manual.\n\n"
            "**Tips memilih angka:** suhu maks yang lebih rendah membuat kipas lebih sering menyala (tanaman lebih sejuk tetapi "
            "lebih boros listrik). Jarak min dan maks yang lebih lebar membuat kipas jarang hidup-mati. "
            "Sensor suhu hanya akurat sekitar ±2 °C, jadi jangan mengatur kedua angka terlalu dekat.")


def page_kontrol(cfg):
    ss = st.session_state
    st.markdown("<div class='v-section-title' style='margin-top:10px;'>Kontrol Perangkat</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-section-sub'>Tekan tombol bulat untuk mengirim perintah ke ESP32 lewat MQTT. "
                "Status di bawah dilaporkan balik oleh ESP32.</div>", unsafe_allow_html=True)
    auto_refresh(_status_kontrol, cfg)
    link, err = ambil_link(cfg)
    if link is None:
        callout("danger", err)
        return

    # ---------------- Kipas ----------------
    section_title("Kipas (kontrol suhu)", "Mode otomatis: ESP32 menyalakan kipas saat suhu ≥ batas maks dan mematikannya saat "
                                          "suhu ≤ batas min. Matikan mode otomatis untuk menyalakan/mematikan kipas manual.")
    with kotak():
        auto_refresh(_ctrl_kipas, cfg)
    _penjelasan_suhu_kipas(_nilai("kipas_min", 26.0), _nilai("kipas_max", 29.0))
    st.caption("Perintah kipas dikirim sebagai pesan retained, jadi ESP32 menerimanya juga setelah restart.")

    # ---------------- Pompa ----------------
    section_title("Pompa (irigasi)", "Otomatis: aplikasi mengirim keputusan model. Manual: atur PWM dan durasi lalu tekan tombol "
                                     "(tidak memeriksa kelas tanah, jam, atau masa resap).")
    with kotak():
        p1, p2 = st.columns(2, gap="medium")
        keep(p1.slider, "man_pwm", 60, "PWM manual (kekuatan pompa, %)", min_value=10, max_value=100, step=5)
        keep(p2.slider, "man_dur", 5, "Durasi nyala (detik)", min_value=1, max_value=core.MAKS_DURASI_S, step=1)
        auto_refresh(_ctrl_pompa, cfg)
    st.caption("Pompa mati sendiri setelah durasi habis, dan tombol ikut kembali ke OFF.")

    with st.expander("🕒 Uji aturan malam (untuk demo)"):
        nama = list(KUNCI_JAM)
        pilih = st.selectbox("Jam yang dipakai aturan penjaga", nama, index=nama.index(ss.get("s_jam", nama[0])), key="w_jam")
        ss["s_jam"] = pilih
        st.caption("Memengaruhi keputusan otomatis dan tombol pompa manual di aplikasi ini, bukan jam di ESP32.")

    with st.expander("📜 Log perintah"):
        if ss.get("log"):
            df_show(pd.DataFrame(ss["log"]), hide_index=True)
        else:
            st.caption("Belum ada perintah yang dikirim pada sesi ini.")

    with st.expander("🔌 Kontrak MQTT untuk firmware ESP32"):
        st.markdown(
            "Awalan topik mengikuti panel Koneksi MQTT (`<awalan>`).\n\n"
            "| Arah | Topik | Isi |\n|---|---|---|\n"
            "| ESP32 → aplikasi | `<awalan>/sensor` | `{\"soil_pct\":42.5,\"temp\":29,\"hum\":71}` |\n"
            "| ESP32 → aplikasi | `<awalan>/status` | `{\"kipas\":1,\"mode_kipas\":\"auto\",\"pompa_pwm\":0}` |\n"
            "| aplikasi → ESP32 | `<awalan>/kipas` (retained) | `{\"mode\":\"auto\",\"suhu_min\":28,\"suhu_max\":32}` atau "
            "`{\"mode\":\"manual\",\"state\":\"on\",\"suhu_min\":28,\"suhu_max\":32}` |\n"
            f"| aplikasi → ESP32 | `<awalan>/pompa` | `{{\"pwm\":60,\"durasi_s\":8}}` (maks {core.MAKS_DURASI_S} detik) |\n\n"
            "Yang harus dilakukan ESP32: (1) kipas otomatis dengan histeresis min/maks, (2) pompa PWM dimatikan sendiri "
            "setelah `durasi_s` atau bila perintah baru `pwm:0`, (3) laporkan `status` setiap beberapa detik dan setiap ada perubahan.")


# Kontak teknisi: GANTI nomor di bawah (atau set variabel lingkungan TANIHEMAT_TEKNISI_NAMA / TANIHEMAT_TEKNISI_NOMOR).
NAMA_TEKNISI = os.environ.get("TANIHEMAT_TEKNISI_NAMA", "Teknisi Terra")
NOMOR_TEKNISI = os.environ.get("TANIHEMAT_TEKNISI_NOMOR", "08xx-xxxx-xxxx")


def _kartu_teknisi():
    digit = "".join(c for c in NOMOR_TEKNISI if c.isdigit())
    valid = len(digit) >= 9 and "x" not in NOMOR_TEKNISI.lower()
    wa = ""
    if valid:
        wa_no = "62" + digit[1:] if digit.startswith("0") else digit
        wa = (f"<a href='https://wa.me/{wa_no}' target='_blank' style='display:inline-block;margin-top:10px;padding:9px 18px;"
              "background:#1F9D55;color:#fff;border-radius:999px;font-weight:700;text-decoration:none;'>💬 Chat lewat WhatsApp</a>")
    st.markdown(
        "<div class='as-hero as-compact' style='margin-top:6px'>"
        f"<h2>📞 Butuh bantuan? Hubungi {NAMA_TEKNISI}</h2>"
        f"<p style='font-size:22px;font-weight:800;margin-top:6px'>{NOMOR_TEKNISI}</p>"
        "<p>Sebelum menelepon, siapkan info ini: tulisan di <b>Koneksi data</b> dan <b>Alat kebun</b> (bagian atas halaman Monitoring), "
        "dan apa yang terlihat di alat (lampu menyala atau tidak, pompa berbunyi atau tidak).</p>"
        f"{wa}</div>", unsafe_allow_html=True)


def _panduan_petani():
    st.markdown("<div class='v-section-title' style='margin-top:18px;'>Panduan untuk Petani</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-section-sub'>Panduan dengan bahasa sehari-hari. Tidak perlu paham alatnya untuk memakai Terra.</div>",
                unsafe_allow_html=True)
    with st.expander("🌱 Apa yang dilakukan Terra untuk kebun saya?", expanded=True):
        st.markdown(
            "Terra **mengecek kebasahan tanah** setiap beberapa detik, lalu **menyiram sendiri secukupnya**.\n\n"
            "- Tanah **sangat kering** → pompa menyiram dengan tenaga besar.\n"
            "- Tanah **agak kering** → pompa menyiram dengan tenaga sedang.\n"
            "- Tanah **cukup lembap** → pompa tidak menyala.\n"
            "- Tanah **terlalu basah** → pompa tidak menyala dan muncul peringatan.\n\n"
            "Hasilnya hemat air karena tanaman hanya disiram saat butuh.")
    with st.expander("🔧 Mengenal alat-alatnya"):
        st.markdown(
            "- **Sensor tanah**: batang yang ditancapkan ke tanah. Tugasnya mengukur seberapa basah tanah.\n"
            "- **Sensor suhu dan udara**: kotak kecil (biru) yang mengukur panas dan lembapnya udara.\n"
            "- **Kotak pengendali**: \"otak\" alat. Ia membaca sensor, mengirim datanya lewat WiFi, dan menyalakan pompa serta kipas. "
            "Harus selalu mendapat listrik dan sinyal WiFi.\n"
            "- **Pompa air**: mengalirkan air ke tanaman. **Jangan sampai pompa menyala tanpa air** di wadahnya, karena bisa rusak.\n"
            "- **Kipas**: menyala sendiri saat suhu terlalu panas, supaya sekitar tanaman lebih sejuk.")
    with st.expander("👀 Cara membaca layar aplikasi"):
        st.markdown(
            "- **Koneksi data: Tersambung** (hijau) berarti aplikasi bisa menerima kiriman dari alat. Kalau **Terputus** (merah), cek internet komputer.\n"
            "- **Alat kebun: Aktif** (hijau) berarti alat di kebun sedang mengirim data. Kalau **Tidak merespons**, cek listrik dan WiFi di alat.\n"
            "- **Kelembapan tanah** makin kecil artinya makin kering. Warna kartu mengikuti kondisi tanah.\n"
            "- Tombol bulat di halaman **Kontrol**: **merah OFF** = mati, **hijau ON** = menyala.\n"
            "- Kotak **Kata Terra untuk kebun Anda** di Monitoring menjelaskan kondisi tanah dengan kalimat biasa. "
            "Tekan **Tanya Terra lebih lengkap** untuk penjelasan yang lebih lengkap.")
    with st.expander("🌡️ Apa arti pengaturan suhu kipas?"):
        st.markdown(
            "Di halaman **Kontrol** ada dua angka suhu untuk kipas:\n\n"
            "- **Suhu maks**: kalau udara sudah sepanas angka ini, kipas **menyala**.\n"
            "- **Suhu min**: kalau udara sudah turun sampai angka ini, kipas **mati**.\n\n"
            "Contoh: maks 29 °C dan min 26 °C. Kipas menyala di 29 °C dan baru mati di 26 °C. "
            "Di antara keduanya kipas tidak berubah, supaya tidak hidup-mati terus.\n\n"
            "Ada juga tombol **Kipas ikut model AI**. Bila aktif, Terra menilai udara **Dingin**, **Normal**, atau **Panas**, "
            "lalu kipas menyala hanya saat **Panas**. Angka suhu min dan maks tidak dipakai selama tombol itu aktif.\n\n"
            "Tidak yakin harus memilih angka berapa? Biarkan nilai awal (min 26 °C, maks 29 °C) atau tanyakan ke teknisi.")
    with st.expander("✅ Yang perlu dijaga supaya alat bekerja baik"):
        st.markdown(
            "- Pastikan **ada air** di wadah atau tandon yang disedot pompa.\n"
            "- Pastikan alat **menyala dan tersambung WiFi**.\n"
            "- Tancapkan sensor tanah **sampai garis batas**, jangan di dekat selang atau tempat air menggenang.\n"
            "- Jangan sampai kabel sensor **tertarik atau terkena air** di bagian sambungannya.\n"
            "- Penyiraman otomatis hanya berjalan selama **aplikasi ini tetap terbuka** di komputer. Jangan ditutup bila ingin penyiraman otomatis.\n"
            "- Bersihkan sensor dari kotoran dan lumpur secara berkala.")
    with st.expander("🛠️ Kalau ada masalah"):
        st.markdown(
            "| Yang terlihat | Yang bisa dicoba |\n|---|---|\n"
            "| **Koneksi data: Terputus** | Cek internet di komputer ini, lalu muat ulang halaman. |\n"
            "| **Alat kebun: Tidak merespons** | Cek listrik alat dan WiFi. Cabut colokan 10 detik, lalu pasang lagi. |\n"
            "| Pompa tidak menyala padahal tanah kering | Cek: tombol penyiraman otomatis **ON** di Kontrol, bukan malam hari, "
            "ada air di wadah, dan pompa baru saja menyiram (sistem menunggu air meresap beberapa menit). |\n"
            "| Kelembapan tanah 0% atau 100% terus | Sensor mungkin terlepas, kotor, atau kabelnya longgar. Cabut lalu tancapkan ulang. |\n"
            "| Muncul **Sensor suhu bermasalah** | Cek kabel dan sambungan sensor suhu di alat. |\n"
            "| Kipas tidak menyala | Cek tombol Mode otomatis di Kontrol dan batas suhu yang diatur. |\n\n"
            "Kalau sudah dicoba dan belum beres, hubungi teknisi (nomor di atas).")
    st.warning("⚠️ **Keselamatan:** matikan listrik dan cabut colokan sebelum menyentuh kotak alat atau kabelnya. "
               "Jangan memegang kabel listrik dengan tangan basah.")


def page_faq():
    st.markdown("<div class='v-section-title' style='margin-top:10px;'>Pertanyaan Umum</div>", unsafe_allow_html=True)
    _kartu_teknisi()
    _panduan_petani()
    st.markdown("<div class='v-section-title' style='margin-top:22px;'>Tentang Sistem (untuk yang ingin tahu lebih dalam)</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-section-sub'>Seputar Terra, cara kerja, dan batasannya.</div>", unsafe_allow_html=True)
    with st.expander("Apa itu Terra?"):
        st.write("Sistem irigasi tetes yang menyiram sesuai kebutuhan tanah. ESP32 membaca sensor, model machine learning "
                 "di Streamlit mengklasifikasikan tanah menjadi empat kelas, lalu kekuatan pompa diatur lewat PWM. "
                 "Kipas dikendalikan dari batas suhu yang Anda atur.")
    with st.expander("Dari mana label model berasal?"):
        st.write("Dari tes sentuh pada tanah saat pengumpulan data, satu label per sesi. Label tidak dihitung dari nilai "
                 "sensor, supaya model tidak sekadar menghafal ambang batas.")
    with st.expander("Apa arti “Tidak yakin”?"):
        st.write(f"Bila peluang tertinggi model di bawah {core.CONFIDENCE_THRESHOLD:.2f}, aplikasi tidak memberi label dan "
                 "pompa tidak dinyalakan. Lebih aman menunda daripada menyiram berdasarkan tebakan.")
    with st.expander("Apa itu VPD dan kenapa dipakai?"):
        st.write("VPD (Vapor Pressure Deficit) menunjukkan seberapa haus udara, dihitung dari suhu dan kelembapan udara. "
                 "VPD tinggi membuat tanah lebih cepat kering. Nilainya dihitung dari data DHT11, tanpa sensor tambahan.")
    with st.expander("Siapa yang mengendalikan kipas dan pompa?"):
        st.write("Kipas: ESP32 sendiri, berdasarkan batas suhu min/maks yang dikirim dari halaman Kontrol, sehingga tetap "
                 "bekerja saat halaman ditutup. Pompa: aplikasi mengirim perintah PWM dan durasi, lalu ESP32 mematikan pompa "
                 "sendiri saat durasi habis. Model berjalan di Streamlit, jadi mode otomatis pompa hanya bekerja selama "
                 "halaman Monitoring atau Kontrol terbuka.")
    with st.expander("Kenapa pompa tidak menyala saat malam?"):
        st.write(f"Aturan penjaga menahan penyiraman pukul {core.JAM_MALAM_MULAI}.00–0{core.JAM_MALAM_SELESAI}.00 WIB. "
                 "Aturan ini berjalan setelah prediksi dan hanya bisa menahan, tidak mengubah hasil model. Tombol manual "
                 "di halaman Kontrol tidak terkena aturan ini.")
    with st.expander("Seberapa andal hasilnya?"):
        st.write("Ini prototipe. Model dilatih dari data terbatas pada satu jenis tanah dan sensor DHT11 yang kurang "
                 "presisi. Lakukan kalibrasi ulang sebelum dipakai "
                 "di lahan lain.")


# ============================================================
# MAIN
# ============================================================
def main():
    selected = option_menu(
        menu_title=None,
        options=["Home", "Monitoring", "Kontrol", "Asisten", "QnA"],
        icons=["house-fill", "speedometer2", "sliders", "chat-dots-fill", "question-circle-fill"],
        default_index=0, orientation="horizontal",
        styles={
            "container": {"padding": "6px", "background-color": "#FFFFFF", "border": "1px solid #DCE8BE", "border-radius": "16px"},
            "icon": {"color": "#4F7A0A", "font-size": "16px"},
            "nav-link": {"font-size": "15px", "font-weight": "600", "color": "#1F2D12", "border-radius": "12px",
                         "margin": "0 3px", "--hover-color": "#F0F7D9"},
            "nav-link-selected": {"background-color": "#4F7A0A", "color": "#FFFFFF"},
        },
    )
    if selected in ("Monitoring", "Kontrol"):
        cfg = koneksi_ui()
        {"Monitoring": page_monitoring, "Kontrol": page_kontrol}[selected](cfg)
    elif selected == "Asisten":
        page_asisten(cfg_tersimpan())          # tanpa panel Koneksi MQTT: memakai pengaturan terakhir
    elif selected == "Home":
        page_home()
    else:
        page_faq()
    st.markdown(f"<div class='v-footer'>{NAMA_APP} by Tim {NAMA_TIM} · “{SLOGAN}”<br>Samsung Innovation Campus 8 · "
                "Prototipe irigasi cerdas, bukan produk siap pakai</div>", unsafe_allow_html=True)
    muat_ulang_bila_perlu()


if __name__ == "__main__":
    main()
