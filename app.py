import numpy as np
from scipy.linalg import hadamard

# ---------- S-box AES (untuk validasi penguji) ----------
def gf_mul(a, b, poly=0x11B):          # x^8 + x^4 + x^3 + x + 1
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1
        if a & 0x100: a ^= poly
        b >>= 1
    return r

def gf_inv(a):
    if a == 0: return 0
    return next(b for b in range(1, 256) if gf_mul(a, b) == 1)

def rotl8(x, n):
    return ((x << n) | (x >> (8 - n))) & 0xFF

def make_aes_sbox():
    sbox = []
    for a in range(256):
        x = gf_inv(a)
        sbox.append(x ^ rotl8(x,1) ^ rotl8(x,2) ^ rotl8(x,3) ^ rotl8(x,4) ^ 0x63)
    return sbox

# ---------- Fungsi uji kekuatan ----------
H = hadamard(256)
PAR = np.array([bin(i).count("1") & 1 for i in range(256)])
X = np.arange(256)

def walsh_all(S):
    """Spektrum Walsh semua komponen b (1..255): baris = b-1, kolom = a."""
    S = np.asarray(S)
    F = np.array([PAR[S & b] for b in range(1, 256)])
    return (1 - 2 * F) @ H

def is_bijective(S):
    return len(set(int(v) for v in S)) == 256

def nonlinearity(S):
    W = walsh_all(S)
    return int(128 - np.abs(W).max() / 2)

def bic_nl(S):
    W = walsh_all(S)
    idx = [b - 1 for b in range(1, 256) if bin(b).count("1") == 2]  # XOR pasangan bit output
    return int(128 - np.abs(W[idx]).max() / 2)

def lap(S):
    W = walsh_all(S)
    return np.abs(W[:, 1:]).max() / 512

def dap(S):
    S = np.asarray(S)
    best = 0
    for dx in range(1, 256):
        d = S ^ S[X ^ dx]
        best = max(best, np.bincount(d, minlength=256).max())
    return best / 256

def sac(S):
    S = np.asarray(S)
    M = np.zeros((8, 8))
    for i in range(8):
        d = S ^ S[X ^ (1 << i)]
        for j in range(8):
            M[i, j] = ((d >> j) & 1).mean()
    return M.mean(), M

def bic_sac(S):
    S = np.asarray(S)
    vals = []
    for j in range(8):
        for k in range(j + 1, 8):
            per_i = []
            for i in range(8):
                d = S ^ S[X ^ (1 << i)]
                per_i.append((((d >> j) ^ (d >> k)) & 1).mean())
            vals.append(np.mean(per_i))
    return float(np.mean(vals))

def evaluate(S, name="S-box", verbose=True):
    S = np.asarray(S)
    assert is_bijective(S), "Bukan permutasi 0-255!"
    nl, bnl = nonlinearity(S), bic_nl(S)
    s, _ = sac(S)
    bs = bic_sac(S)
    l, d = lap(S), dap(S)
    sv = (120 - nl) + abs(0.5 - s) + (120 - bnl) + abs(0.5 - bs)   # rumus SV paper (ideal = 0)
    if verbose:
        print(f"== {name} ==")
        print(f"NL      : {nl}")
        print(f"SAC     : {s:.5f}")
        print(f"BIC-NL  : {bnl}")
        print(f"BIC-SAC : {bs:.5f}")
        print(f"LAP     : {l:.4f}")
        print(f"DAP     : {d:.6f}")
        print(f"SV      : {sv:.5f}  (makin kecil makin baik)\n")
    return dict(NL=nl, SAC=s, BIC_NL=bnl, BIC_SAC=bs, LAP=l, DAP=d, SV=sv)

MUL = {k: np.array([gf_mul(a, k) for a in range(256)], dtype=np.uint8) for k in (2, 3, 9, 11, 13, 14)}
SHIFT = np.array([4 * ((c + r) % 4) + r for c in range(4) for r in range(4)])
INV_SHIFT = np.argsort(SHIFT)
RCON = [1, 2, 4, 8, 16, 32, 64, 128, 27, 54]

def expand_key(key, S):
    w = [list(key[4*i:4*i+4]) for i in range(4)]
    for i in range(4, 44):
        t = w[i-1][:]
        if i % 4 == 0:
            t = t[1:] + t[:1]
            t = [S[b] for b in t]
            t[0] ^= RCON[i // 4 - 1]
        w.append([w[i-4][k] ^ t[k] for k in range(4)])
    return [np.array(sum(w[4*r:4*r+4], []), dtype=np.uint8) for r in range(11)]

class AES128:
    def __init__(self, key, sbox):
        assert len(key) == 16
        self.S  = np.array(sbox, dtype=np.uint8)
        self.Si = np.zeros(256, dtype=np.uint8); self.Si[self.S] = np.arange(256, dtype=np.uint8)
        self.rk = expand_key(list(key), [int(v) for v in sbox])

    @staticmethod
    def _mix(st, m):                 # st: (N,16), kolom-major; m = (a,b,c,d) pengali baris pertama
        s = st.reshape(-1, 4, 4)
        a0, a1, a2, a3 = s[:, :, 0], s[:, :, 1], s[:, :, 2], s[:, :, 3]
        M = lambda k, v: MUL[k][v] if k > 1 else v
        o = np.empty_like(s)
        a, b, c, d = m
        o[:, :, 0] = M(a, a0) ^ M(b, a1) ^ M(c, a2) ^ M(d, a3)
        o[:, :, 1] = M(d, a0) ^ M(a, a1) ^ M(b, a2) ^ M(c, a3)
        o[:, :, 2] = M(c, a0) ^ M(d, a1) ^ M(a, a2) ^ M(b, a3)
        o[:, :, 3] = M(b, a0) ^ M(c, a1) ^ M(d, a2) ^ M(a, a3)
        return o.reshape(-1, 16)

    def enc_blocks(self, st):
        st = st ^ self.rk[0]
        for r in range(1, 10):
            st = self.S[st][:, SHIFT]
            st = self._mix(st, (2, 3, 1, 1)) ^ self.rk[r]
        return self.S[st][:, SHIFT] ^ self.rk[10]

    def dec_blocks(self, st):
        st = st ^ self.rk[10]
        for r in range(9, 0, -1):
            st = self.Si[st[:, INV_SHIFT]] ^ self.rk[r]
            st = self._mix(st, (14, 11, 13, 9))
        return self.Si[st[:, INV_SHIFT]] ^ self.rk[0]

# ---- Mode operasi ----
def pkcs7_pad(b):
    n = 16 - len(b) % 16
    return np.concatenate([b, np.full(n, n, dtype=np.uint8)])

def pkcs7_unpad(b): return b[:-int(b[-1])]

def cbc_encrypt(aes, data, iv):
    p = pkcs7_pad(np.asarray(data, dtype=np.uint8)).reshape(-1, 16)
    out = np.empty_like(p); prev = np.frombuffer(iv, dtype=np.uint8)[None, :]
    for i in range(len(p)):
        prev = aes.enc_blocks(p[i:i+1] ^ prev)
        out[i] = prev[0]
    return out.ravel()

def cbc_decrypt(aes, ct, iv):
    c = np.asarray(ct, dtype=np.uint8).reshape(-1, 16)
    prevs = np.vstack([np.frombuffer(iv, dtype=np.uint8)[None, :], c[:-1]])
    return pkcs7_unpad((aes.dec_blocks(c) ^ prevs).ravel())

def ctr_keystream(aes, n, nonce):
    nb = (n + 15) // 16
    ctr = np.zeros((nb, 16), dtype=np.uint8)
    ctr[:, :8] = np.frombuffer(nonce, dtype=np.uint8)
    cnt = np.arange(nb, dtype=np.uint64)
    for k in range(8): ctr[:, 15 - k] = ((cnt >> np.uint64(8 * k)) & np.uint64(255)).astype(np.uint8)
    return aes.enc_blocks(ctr).ravel()[:n]

def ctr_crypt(aes, data, nonce):      # enkripsi = dekripsi
    d = np.asarray(data, dtype=np.uint8)
    return d ^ ctr_keystream(aes, len(d), nonce)

# =====================================================================
#  Aplikasi Streamlit
# =====================================================================
import json, io
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BASE = Path(__file__).parent

def entropy(a):
    p = np.bincount(np.asarray(a).ravel(), minlength=256) / np.size(a)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def adj_corr(img, dx, dy):
    h, w = img.shape
    a = img[:h-dy, :w-dx].ravel().astype(float)
    b = img[dy:, dx:].ravel().astype(float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def channels(img):
    return [img] if img.ndim == 2 else [img[..., k] for k in range(img.shape[2])]

def corr_mean(img, dx, dy):
    return float(np.mean([adj_corr(c, dx, dy) for c in channels(img)]))

def npcr_uaci(c1, c2):
    c1 = c1.astype(int); c2 = c2.astype(int)
    return float(np.mean(c1 != c2) * 100), float(np.mean(np.abs(c1 - c2)) / 255 * 100)

@st.cache_data
def load_sbox():
    d = json.load(open(BASE / "sbox_final.json"))
    return d["sbox"], d["inv_sbox"]

@st.cache_data
def sbox_metrics(sbox):
    r = evaluate(list(sbox), verbose=False)
    ok_bal, counts = balance_test(list(sbox))
    r["Bijektif"] = is_bijective(list(sbox)); r["Balance"] = ok_bal
    return r

def balance_test(S):
    S = np.asarray(S)
    counts = [int(((S >> j) & 1).sum()) for j in range(8)]
    return all(c == 128 for c in counts), counts

def parse_hex(txt, nbytes, label):
    txt = txt.strip().replace(" ", "")
    try:
        b = bytes.fromhex(txt)
    except ValueError:
        st.error(f"{label} harus heksadesimal."); st.stop()
    if len(b) != nbytes:
        st.error(f"{label} harus {nbytes*2} karakter heksadesimal ({nbytes} byte)."); st.stop()
    return b

def run_pipeline(img, aes_obj, mode, iv):
    shape = img.shape
    flat = img.ravel()
    if mode == "CBC":
        full = cbc_encrypt(aes_obj, flat, iv)
        show = full[:flat.size].reshape(shape)
        dec = cbc_decrypt(aes_obj, full, iv).reshape(shape)
    else:
        full = ctr_crypt(aes_obj, flat, iv[:8])
        show = full.reshape(shape)
        dec = ctr_crypt(aes_obj, full, iv[:8]).reshape(shape)
    # NPCR/UACI: ubah 1 nilai piksel pertama
    img2 = img.copy(); idx = (0,) * img.ndim
    img2[idx] = (int(img2[idx]) + 1) % 256
    f2 = img2.ravel()
    show2 = (cbc_encrypt(aes_obj, f2, iv)[:f2.size] if mode == "CBC" else ctr_crypt(aes_obj, f2, iv[:8])).reshape(shape)
    npcr, uaci = npcr_uaci(show, show2)
    m = {"Dekripsi benar": bool(np.array_equal(dec, img)),
         "Entropi": entropy_mean(show), "Korelasi H": corr_mean(show, 1, 0),
         "Korelasi V": corr_mean(show, 0, 1), "Korelasi D": corr_mean(show, 1, 1),
         "NPCR (%)": npcr, "UACI (%)": uaci}
    return show, dec, m

def entropy_mean(img):
    return float(np.mean([entropy(c) for c in channels(img)]))

def hist_fig(img, title):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    if img.ndim == 2:
        ax.hist(img.ravel(), bins=256, range=(0, 255), color="#555555")
    else:
        for k, col in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
            ax.hist(img[..., k].ravel(), bins=256, range=(0, 255), color=col, alpha=.5)
    ax.set_title(title, fontsize=9); ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig

def to_png(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="PNG"); return buf.getvalue()

# ---------------------------------------------------------------------
# ===== ISI DATA KELOMPOK DI SINI (nama, NIM) =====
ANGGOTA = [
    ("Pinkan Sofia Zahra", "2404130037"),
    ("M. Ammar Yusuf Habibi", "2404130074"),
    ("Dea Maysa Pramaysty", "2404130119"),
    ("Manda Sari", "4611421016"),
]
# ==================================================

st.set_page_config(page_title="AES + S-box Custom", layout="wide")
st.title("S-box Hasil Optimasi (GA Hibrid) dan Demo AES-128 CBC")
st.caption("Project Kriptografi. S-box dibangun dengan GA hibrid (matriks affine + konstanta di atas fungsi invers GF(2^8)).")

SBOX, INV_SBOX = load_sbox()
AES_STD = make_aes_sbox()

def fixed_points(S):
    S = list(S)
    return sum(1 for x in range(256) if S[x] == x), sum(1 for x in range(256) if S[x] == x ^ 255)

with st.sidebar:
    st.header("S-box GA Hibrid + AES")
    st.caption("S-box = A * inv(x) + c di GF(2^8). Matriks affine invertible A dicari dengan algoritma genetika "
               "(fitness: SAC dan BIC-SAC). NL, LAP, dan DAP mengikuti struktur fungsi invers, sehingga sama dengan AES.")
    _mc, _ma = sbox_metrics(tuple(SBOX)), sbox_metrics(tuple(AES_STD))
    st.metric("NL", int(_mc["NL"]), delta=f"{int(_mc['NL']) - int(_ma['NL']):+d} vs AES", delta_color="off")
    st.metric("SAC", f"{_mc['SAC']:.5f}",
              delta=f"simpangan {abs(_mc['SAC'] - 0.5):.5f} (AES {abs(_ma['SAC'] - 0.5):.5f})", delta_color="off")
    st.metric("BIC-SAC", f"{_mc['BIC_SAC']:.5f}",
              delta=f"simpangan {abs(_mc['BIC_SAC'] - 0.5):.5f} (AES {abs(_ma['BIC_SAC'] - 0.5):.5f})", delta_color="off")
    _du, _dua = int(round(_mc["DAP"] * 256)), int(round(_ma["DAP"] * 256))
    _fp, _fpa = fixed_points(SBOX)[0], fixed_points(AES_STD)[0]
    st.metric("DU / titik tetap", f"{_du} / {_fp}", delta=f"AES: {_dua} / {_fpa}", delta_color="off")
    st.divider()
    st.markdown("**Kelompok**")
    for _n, _nim in ANGGOTA:
        st.caption(f"{_n} ({_nim})")


tab_pipe, tab_sbox, tab_txt, tab_img, tab_about = st.tabs(["1. Pipeline & Benchmark", "2. Evaluasi & Inspeksi S-box", "3. Demo Enkripsi Teks (AES-128 CBC)", "4. Demo Enkripsi Gambar (AES-128 CBC)", "Tentang"])


@st.cache_data
def load_pipeline():
    p = BASE / "pipeline_results.json"
    return json.load(open(p)) if p.exists() else None

with tab_pipe:
    pr = load_pipeline()
    st.subheader("Ringkasan pipeline optimasi S-box")
    if pr is None:
        st.info("File pipeline_results.json belum ada. Jalankan notebook lalu letakkan file hasilnya di folder aplikasi.")
    else:
        se, sr = pr["surrogate_eng"], pr["surrogate_raw"]
        rg = pr["random_vs_ga"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Kandidat acak (dataset)", f"{pr['n_candidates']:,}")
        m2.metric("Kandidat acak dengan loss < 0,001", f"{pr['frac_lt_1e3']*100:.2f}%")
        m3.metric("Spearman surrogate (fitur rekayasa)", f"{se['spearman']:.3f}")
        m4.metric("Evaluasi sampai loss < 0,001", f"acak {rg['random_evals_to_1e3_median']:.0f} / GA {rg['ga_evals_to_1e3']}")
        st.caption("loss = |SAC - 0,5| + |BIC-SAC - 0,5|. Ruang pencarian: matriks affine 8x8 invertible di atas fungsi invers GF(2^8).")

        g1, g2, g3 = st.columns(3)
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        edges = np.array(pr["hist_edges"]); ax.bar(edges[:-1], pr["hist_counts"], width=np.diff(edges), align="edge", color="#2F6F8F")
        ax.set_title("Distribusi loss kandidat acak", fontsize=9); ax.set_xlabel("loss", fontsize=8); ax.tick_params(labelsize=7); fig.tight_layout()
        g1.pyplot(fig)
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        ax.plot(pr["ga_history"], color="#E07A3F"); ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_title("Konvergensi GA", fontsize=9); ax.set_xlabel("generasi", fontsize=8); ax.tick_params(labelsize=7); fig.tight_layout()
        g2.pyplot(fig)
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        ax.scatter(pr["scatter_pred"], pr["scatter_actual"], s=5, alpha=.5)
        ax.set_title("Surrogate: prediksi vs sebenarnya", fontsize=9); ax.set_xlabel("prediksi", fontsize=8); ax.set_ylabel("sebenarnya", fontsize=8); ax.tick_params(labelsize=7); fig.tight_layout()
        g3.pyplot(fig)

        st.subheader("Eksperimen surrogate ML")
        st.table(pd.DataFrame({"Bit mentah": sr, "Fitur rekayasa": se}).T.rename(columns={
            "r2": "R2", "spearman": "Spearman", "top100_mean": "Loss rata-rata top-100 prediksi",
            "rand_mean": "Loss rata-rata acak", "lift": "Lift"}).round(5).astype(str))
        st.subheader("Perbandingan S-box")
        st.table(pd.DataFrame(pr["sbox_metrics"]).T[["NL", "SAC", "BIC_NL", "BIC_SAC", "LAP", "DAP", "SV"]].round(5).astype(str))
        st.markdown("**Temuan:**")
        st.markdown(f"""
- Konstanta `c` tidak memengaruhi SAC dan BIC-SAC (terverifikasi: **{pr['c_invariant']}**), jadi yang dicari adalah matriks `A`.
- Ruang pencarian mudah: sebagian kecil kandidat acak sudah hampir sempurna, sehingga pencarian acak pun cepat mencapai target. GA berperan menyempurnakan hasil.
- Surrogate ML lemah (R2 {se['r2']:.3f}, Spearman {se['spearman']:.3f}). Fungsi tujuannya sendiri murah dihitung, jadi surrogate tidak memberi keuntungan berarti.
- Permutasi murni tanpa struktur aljabar hanya mencapai NL sekitar 98, sehingga NL 112 membutuhkan struktur aljabar.
""")

with tab_txt:
    st.subheader("Demo enkripsi teks (AES-128 CBC)")
    t1, t2 = st.columns(2)
    key_t = t1.text_input("Kunci AES-128 (32 hex)", "000102030405060708090a0b0c0d0e0f", key="t_key")
    iv_t = t2.text_input("IV (32 hex)", "6465666768696a6b6c6d6e6f70717273"[:32], key="t_iv")
    sb_t = st.radio("S-box", ["Custom (hasil GA)", "AES standar"], horizontal=True, key="t_sb")
    plain = st.text_area("Teks asli", "Halo, ini pesan rahasia untuk Project Kriptografi.", key="t_plain")
    if st.button("Enkripsi dan dekripsi teks", type="primary", key="t_go"):
        kb = parse_hex(key_t, 16, "Kunci"); ivb = parse_hex(iv_t, 16, "IV")
        pb = np.frombuffer(plain.encode("utf-8"), dtype=np.uint8)
        if pb.size == 0:
            st.warning("Teks tidak boleh kosong.")
        else:
            sbx = SBOX if sb_t.startswith("Custom") else AES_STD
            aes_t = AES128(kb, sbx)
            ct = cbc_encrypt(aes_t, pb, ivb)
            back = bytes(cbc_decrypt(aes_t, ct, ivb)).decode("utf-8", errors="replace")
            st.markdown("**Ciphertext (heksadesimal):**"); st.code(bytes(ct).hex(), language=None)
            st.markdown("**Hasil dekripsi:**"); st.code(back, language=None)
            st.success("Dekripsi cocok dengan teks asli.") if back == plain else st.error("Dekripsi tidak cocok.")
            ct_other = cbc_encrypt(AES128(kb, AES_STD if sb_t.startswith("Custom") else SBOX), pb, ivb)
            st.markdown("**Perbandingan dengan S-box " + ("AES standar" if sb_t.startswith("Custom") else "custom") + ":**")
            st.code(bytes(ct_other).hex(), language=None)
            # efek avalanche: ubah 1 bit plaintext
            p2 = pb.copy(); p2[0] ^= 1
            ct2 = cbc_encrypt(aes_t, p2, ivb)
            diff = int(np.unpackbits(ct ^ ct2).sum()); total = ct.size * 8
            st.metric("Efek avalanche: bit ciphertext yang berubah saat 1 bit plaintext diubah", f"{diff/total*100:.1f}%", help="Ideal mendekati 50%")
    st.markdown("---")
    st.subheader("Dekripsi dari ciphertext heksadesimal")
    ct_in = st.text_area("Ciphertext (hex)", "", key="t_ctin")
    if st.button("Dekripsi", key="t_dec"):
        kb = parse_hex(key_t, 16, "Kunci"); ivb = parse_hex(iv_t, 16, "IV")
        try:
            raw = np.frombuffer(bytes.fromhex(ct_in.strip().replace(" ", "")), dtype=np.uint8)
            if raw.size == 0 or raw.size % 16:
                raise ValueError("Panjang ciphertext harus kelipatan 16 byte.")
            aes_d = AES128(kb, SBOX if sb_t.startswith("Custom") else AES_STD)
            st.code(bytes(cbc_decrypt(aes_d, raw, ivb)).decode("utf-8", errors="replace"), language=None)
        except Exception as e:
            st.error(f"Gagal dekripsi: {e}. Pastikan kunci, IV, dan pilihan S-box sama dengan saat enkripsi.")

with tab_sbox:
    st.subheader("S-box custom (16x16, desimal)")
    st.dataframe(pd.DataFrame(np.array(SBOX).reshape(16, 16),
                 index=[f"{i:X}" for i in range(16)], columns=[f"{i:X}" for i in range(16)]), width="stretch")
    with st.expander("Inverse S-box"):
        st.dataframe(pd.DataFrame(np.array(INV_SBOX).reshape(16, 16),
                     index=[f"{i:X}" for i in range(16)], columns=[f"{i:X}" for i in range(16)]), width="stretch")
    st.subheader("Kekuatan S-box")
    with st.spinner("Menghitung metrik..."):
        mc, ma = sbox_metrics(tuple(SBOX)), sbox_metrics(tuple(AES_STD))
    keys = ["NL", "SAC", "BIC_NL", "BIC_SAC", "LAP", "DAP", "SV", "Bijektif", "Balance"]
    df = pd.DataFrame({"S-box custom": [mc[k] for k in keys], "AES standar": [ma[k] for k in keys]}, index=keys).astype(str)
    st.table(df)

with tab_img:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Pengaturan")
        mode = st.radio("Mode operasi", ["CBC", "CTR"], horizontal=True)
        sbox_choice = st.radio("S-box", ["Custom (hasil GA)", "AES standar"], horizontal=True)
        key_hex = st.text_input("Kunci AES-128 (32 hex)", "000102030405060708090a0b0c0d0e0f")
        iv_hex = st.text_input("IV (32 hex; CTR memakai 8 byte pertama sebagai nonce)", "6465666768696a6b6c6d6e6f70717273"[:32])
        max_side = st.select_slider("Ukuran maksimum sisi citra (piksel)", [64, 128, 256, 512], value=256)
        color_mode = st.radio("Mode warna", ["Grayscale", "RGB"], horizontal=True)
        compare = st.checkbox("Bandingkan juga dengan AES standar")
        st.markdown("---")
        up = st.file_uploader("Upload citra (PNG/JPG)", type=["png", "jpg", "jpeg"])
        samples = sorted(p.name for p in (BASE / "samples").glob("*.png"))
        sample = st.selectbox("...atau pilih citra contoh", samples)
        go = st.button("Enkripsi dan analisis", type="primary")

    with right:
        if not go:
            st.info("Atur pengaturan di kiri, lalu klik **Enkripsi dan analisis**.")
        else:
            key = parse_hex(key_hex, 16, "Kunci"); iv = parse_hex(iv_hex, 16, "IV")
            im = Image.open(up) if up is not None else Image.open(BASE / "samples" / sample)
            im = im.convert("L" if color_mode == "Grayscale" else "RGB")
            im.thumbnail((max_side, max_side))
            img = np.array(im, dtype=np.uint8)
            st.write(f"Ukuran citra yang diproses: **{'x'.join(map(str, img.shape))}** ({img.size} byte, {(img.size+15)//16} blok AES)")

            schemes = [("S-box custom" if sbox_choice.startswith("Custom") else "AES standar",
                        SBOX if sbox_choice.startswith("Custom") else AES_STD)]
            if compare:
                other = ("AES standar", AES_STD) if sbox_choice.startswith("Custom") else ("S-box custom", SBOX)
                schemes.append(other)

            results = []
            with st.spinner("Mengenkripsi..."):
                for name, sb in schemes:
                    aes_obj = AES128(key, sb)
                    results.append((name, *run_pipeline(img, aes_obj, mode, iv)))

            name0, cipher, dec, m0 = results[0]
            c1, c2, c3 = st.columns(3)
            c1.image(img, caption="Citra asli", width="stretch", clamp=True)
            c2.image(cipher, caption=f"Terenkripsi ({name0}, {mode})", width="stretch", clamp=True)
            c3.image(dec, caption="Terdekripsi", width="stretch", clamp=True)

            h1, h2, h3 = st.columns(3)
            h1.pyplot(hist_fig(img, "Histogram asli"))
            h2.pyplot(hist_fig(cipher, "Histogram terenkripsi"))
            h3.pyplot(hist_fig(dec, "Histogram terdekripsi"))

            st.subheader("Metrik")
            tbl = pd.DataFrame({n: m for n, _, _, m in results}).T
            ref = pd.DataFrame({"Ideal": {"Dekripsi benar": True, "Entropi": "mendekati 8", "Korelasi H": "mendekati 0",
                                          "Korelasi V": "mendekati 0", "Korelasi D": "mendekati 0",
                                          "NPCR (%)": "sekitar 99,6" if mode == "CBC" else "(lihat catatan)",
                                          "UACI (%)": "sekitar 33,46" if mode == "CBC" else "(lihat catatan)"}}).T
            show_tbl = pd.concat([tbl, ref]).astype(object)
            for col in ["Entropi", "Korelasi H", "Korelasi V", "Korelasi D", "NPCR (%)", "UACI (%)"]:
                show_tbl[col] = [f"{v:.5f}" if isinstance(v, float) else v for v in show_tbl[col]]
            st.table(show_tbl.astype(str))
            if mode == "CTR":
                st.warning("Pada mode CTR, mengubah 1 byte plaintext hanya mengubah 1 byte ciphertext, sehingga NPCR/UACI mendekati 0. "
                           "Itu sifat mode CTR, bukan kelemahan S-box. Gunakan CBC untuk analisis NPCR/UACI.")

            d1, d2 = st.columns(2)
            d1.download_button("Unduh citra terenkripsi (PNG)", to_png(cipher), "terenkripsi.png", "image/png")
            d2.download_button("Unduh citra terdekripsi (PNG)", to_png(dec), "terdekripsi.png", "image/png")

with tab_about:
    st.markdown("""
**Konstruksi S-box.** S-box = `A * inv(x) + c` (mod 2) di GF(2^8) dengan polinomial x^8+x^4+x^3+x+1.
Algoritma genetika mencari matriks affine A (8x8, invertible) dan konstanta c yang meminimalkan |SAC-0,5| + |BIC-SAC-0,5|.
Representasi ini menjamin S-box bijektif dan balance.

**AES-128.** Implementasi lengkap dengan S-box custom pada SubBytes dan key schedule, serta inverse S-box untuk dekripsi.
Divalidasi dengan vektor uji FIPS-197 menggunakan S-box standar.

**Keterbatasan.** NL, LAP, dan DAP tidak berubah oleh transformasi affine, jadi nilainya sama dengan AES.
S-box ini masih ekuivalen-affine dengan fungsi invers.
""")
