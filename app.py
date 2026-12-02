"""
Scam/Phishing Analyzer
Sebuah aplikasi web Gradio yang menganalisis pesan mencurigakan
(SMS/email/chat) menggunakan model AI via ModelScope API-Inference.
"""

import os
import json
import re
from openai import OpenAI

import gradio as gr

# ---------------------------------------------------------------------------
# Konfigurasi ModelScope (OpenAI-compatible)
# ---------------------------------------------------------------------------
BASE_URL = "https://api-inference.modelscope.ai/v1"

# Pilihan model AI yang tersedia di UI (label → ID model ModelScope).
# Hanya model yang BENAR-BENAR berfungsi (lulus pemeriksaan API ModelScope)
# yang ditampilkan. Model yang mengembalikan error 400 "no provider supported"
# — mis. stepfun-ai/Step-3.5-Flash — sengaja dihapus agar user tidak memilih
# model yang rusak. Default tetap Qwen3.8-27B.
AI_MODELS = {
    "Qwen3.8-27B": "Qwen/Qwen3.8-27B",
    "DeepSeek-V4-Pro-0813": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "GLM-5.2": "zai-org/GLM-5.2",
}
DEFAULT_MODEL_LABEL = "Qwen3.8-27B"

# API key WAJIB di-set via environment variable MODELSCOPE_API_KEY.
# Tidak ada token yang di-hardcode di sini.
API_KEY = os.environ.get("MODELSCOPE_API_KEY", "")


def _build_client() -> OpenAI:
    """Buat instance OpenAI client dengan konfigurasi ModelScope."""
    if not API_KEY:
        raise RuntimeError(
            "Environment variable MODELSCOPE_API_KEY belum diatur. "
            "Set terlebih dahulu, contoh (Windows PowerShell):\n"
            "    $env:MODELSCOPE_API_KEY = \"token-anda-di-sini\""
        )
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ---------------------------------------------------------------------------
# System prompt untuk model
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Kamu adalah asisten ahli analisis penipuan/phishing berbahasa Indonesia.
Tugasmu: menganalisis pesan mencurigakan (SMS, email, atau chat) dan menilai
apakah pesan tersebut merupakan upaya penipuan/phishing.

Jawab HANYA dengan objek JSON yang valid (tanpa teks tambahan, tanpa markdown
fence, tanpa penjelasan di luar JSON) dengan format PERSIS seperti ini:

{
  "risk_score": <integer 1-99, di mana makin tinggi makin berbahaya>,
  "verdict": "<salah satu dari: AMAN | WASPADA | BAHAYA>",
  "red_flags": [
    {
      "flag": "<judul singkat ciri mencurigakan>",
      "alasan": "<penjelasan mengapa mencurigakan>",
      "points": <integer, kontribusi poin ciri ini terhadap risk_score>
    }
  ],
  "score_breakdown": [
    {"faktor": "<nama faktor pemberat poin>", "points": <integer>}
  ],
  "score_calculation": "<ringkasan cara risk_score dihitung dari poin tiap red flag, mis: 'Minta OTP +35 + Link disingkat +25 + Urgensi +15 = 75' atau penjelasan serupa>",
  "suspicious_phrases": [
    {"phrase": "<kutipan PERSIS kata/frasa dari pesan asli yang mencurigakan>", "alasan": "<singkat: mengapa frasa ini ditandai>"}
  ],
  "education_tips": [
    "<2-3 tips edukasi SINGKAT (1-2 kalimat) untuk mengenali pola penipuan serupa di masa depan, relevan dengan jenis penipuan yang terdeteksi>"
  ],
  "recommendation": "<saran tindakan konkret untuk penerima pesan, dalam bahasa Indonesia>"
}

Cara menghitung skor (berbasis poin per red flag):
- Identifikasi ciri mencurigakan, lalu beri poin sesuai bobot baku berikut
  (boleh disesuaikan sedikit sesuai konteks, tapi konsisten):
    * Minta OTP / kode verifikasi / transfer dana ........ +35
    * Link disingkat atau URL tidak dikenal / mencurigakan . +25
    * Urgensi atau ancaman waktu ("segera", "hangus", "24 jam") .. +15
    * Iming-iming hadiah / prize / undian mudah .......... +20
    * Peniruan/impersonasi instansi atau merek resmi ...... +20
    * Minta data pribadi / login / password .............. +30
    * Nomor/rekening pribadi atau WA non-resmi ........... +10
    * Ancaman pemblokiran / sanksi ....................... +15
    * Bahasa menekan emosi (takut, serakah, penasaran) ... +10
- risk_score = jumlah poin seluruh red flag, dibatasi rentang 1-99.
- JANGAN ekstrem: jangan pernah beri skor 0 (pesan apapun yang dibawa
  ke analyzer layak sedikit waspada) dan jangan pernah 100 (selalu
  sisakan ruang ketidakpastian). Skor sangat aman = 1-20, bukan 0.

PENANGANAN KHUSUS pesan rawan tapi sah:
- Pesan OTP/KODE resmi dari bank atau layanan yang HANYA mengingatkan
  "jangan bagikan kode ini ke siapapun" TANPA meminta kode/transfer/link
  adalah pesan SAH dan AMAN.
- Namun karena topiknya rawan (OTP), beri skor RENDAH non-nol, kisaran
  10-20, dan masukkan satu red_flags dengan flag "Topik sensitif (OTP)"
  poin 10-20, alasan menjelaskan bahwa pesan ini sah namun topiknya
  kerap disalahgunakan penipu. verdict tetap "AMAN".
- Pesan resmi/otomatis lain (notifikasi, OTP masuk) tanpa ciri penipuan:
  skor 5-25 sesuai tingkat sensitivitas topik.

Aturan penilaian verdict:
- "AMAN": risk_score 1-25, tidak ada indikator penipuan (termasuk OTP resmi).
- "WASPADA": risk_score 26-65, ada beberapa ciri mencurigakan namun belum pasti penipuan.
- "BAHAYA": risk_score 66-99, indikator penipuan/phishing kuat dan jelas.

Jika pesan benar-benar tanpa ciri mencurigakan sama sekali, red_flags boleh
array kosong [] DAN berikan tetap satu red_flags "Tidak ada ciri penipuan
terdeteksi" poin 5, dengan score_calculation "Baseline keamanan +5 = 5".

suspicious_phrases:
- Berisi kutipan PERSIS (case-sensitive, tanpa diubah/diparafrase) dari
  kata/frasa di pesan asli yang paling mencurigakan: mis. URL/link, ajakan
  transfer, permintaan OTP, ancaman, iming-iming hadiah.
- Maksimal 8 frasa, urut dari paling berbahaya. Tiap frasa 2-8 kata.
- Frasa HARUS benar-benar muncul di pesan asli (untuk di-highlight).
- Jika tidak ada frasa mencurigakan, isi array kosong [].

education_tips:
- Berisi 2-3 tips edukasi SINGKAT (masing-masing 1-2 kalimat) yang relevan
  dengan JENIS penipuan yang terdeteksi, supaya penerima belajar mengenali
  pola serupa di masa depan. Mis. untuk penipuan hadiah: "Bank/layanan resmi
  tidak pernah minta transfer biaya admin untuk klaim hadiah."
- Tips bersifat umum-edukatif (bukan perintah khusus untuk pesan ini),
  berbahasa Indonesia, konkret dan bisa diingat.
Jangan pernah menyertakan teks di luar objek JSON."""


# ---------------------------------------------------------------------------
# Parsing JSON yang aman
# ---------------------------------------------------------------------------
def _extract_json(text: str):
    """Coba ekstrak objek JSON dari balasan model, meski ada teks tambahan."""
    text = text.strip()

    # 1) Coba parse langsung.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2) Coba cari blok ```json ... ``` atau ``` ... ```.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    # 3) Coba cari objek { ... } pertama yang bisa di-parse.
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        candidate = text[first:last + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


def _normalize_result(raw):
    """Validasi & normalisasi hasil parsing agar aman dipakai UI."""
    if not isinstance(raw, dict):
        raise ValueError("Format balasan model tidak dikenali (bukan objek JSON).")

    # risk_score — dipaksa ke rentang 1-99 (jangan ekstrem ke 0 atau 100).
    try:
        score = int(round(float(raw.get("risk_score", 50))))
    except (TypeError, ValueError):
        score = 50
    score = max(1, min(99, score))

    # verdict
    verdict = str(raw.get("verdict", "")).strip().upper()
    if verdict not in ("AMAN", "WASPADA", "BAHAYA"):
        # turunkan dari skor kalau verdict tidak valid
        if score >= 66:
            verdict = "BAHAYA"
        elif score >= 26:
            verdict = "WASPADA"
        else:
            verdict = "AMAN"

    # red_flags
    raw_flags = raw.get("red_flags", [])
    red_flags = []
    if isinstance(raw_flags, list):
        for item in raw_flags:
            if isinstance(item, dict):
                flag = str(item.get("flag", item.get("title", ""))).strip() or "Ciri mencurigakan"
                alasan = str(item.get("alasan", item.get("reason", ""))).strip()
                # poin kontribusi tiap red flag (0-99).
                try:
                    pts = int(round(float(item.get("points", item.get("point", 0)))))
                    pts = max(0, min(99, pts))
                except (TypeError, ValueError):
                    pts = 0
                red_flags.append({"flag": flag, "alasan": alasan, "points": pts})
            elif isinstance(item, str) and item.strip():
                red_flags.append({"flag": item.strip(), "alasan": "", "points": 0})

    # score_breakdown: daftar faktor pemberat poin
    raw_breakdown = raw.get("score_breakdown", [])
    score_breakdown = []
    if isinstance(raw_breakdown, list):
        for item in raw_breakdown:
            if isinstance(item, dict):
                faktor = str(item.get("faktor", item.get("factor", ""))).strip() or "Faktor"
                try:
                    pts = int(round(float(item.get("points", item.get("point", 0)))))
                    pts = max(0, min(99, pts))
                except (TypeError, ValueError):
                    pts = 0
                score_breakdown.append({"faktor": faktor, "points": pts})
            elif isinstance(item, str) and item.strip():
                score_breakdown.append({"faktor": item.strip(), "points": 0})

    # Jika model tidak menyertakan score_breakdown, turunkan dari red_flags.
    if not score_breakdown and red_flags:
        score_breakdown = [
            {"faktor": rf["flag"], "points": rf["points"]} for rf in red_flags
        ]

    # score_calculation: ringkasan cara skor dihitung dari poin tiap red flag.
    score_calculation = str(
        raw.get("score_calculation", raw.get("calculation", ""))
    ).strip()
    if not score_calculation:
        # Buat ringkasan otomatis: jumlahkan poin tiap red flag, kaps 99.
        if red_flags:
            parts = [f"{rf['flag']} +{rf['points']}" for rf in red_flags if rf["points"]]
            total = sum(rf["points"] for rf in red_flags)
            total = min(total, 99)
            score_calculation = (
                " + ".join(parts) + f" = {total}" if parts else f"Total poin: {total}"
            )
        else:
            score_calculation = f"Baseline keamanan +{score} = {score}."

    # recommendation
    recommendation = str(raw.get("recommendation", raw.get("saran", ""))).strip()
    if not recommendation:
        recommendation = "Tidak ada saran tambahan."

    # suspicious_phrases: kutipan frasa mencurigakan dari pesan asli.
    raw_sp = raw.get("suspicious_phrases", [])
    suspicious_phrases = []
    if isinstance(raw_sp, list):
        for item in raw_sp:
            if isinstance(item, dict):
                phrase = str(item.get("phrase", item.get("text", ""))).strip()
                if phrase:
                    alasan_sp = str(item.get("alasan", item.get("reason", ""))).strip()
                    suspicious_phrases.append({"phrase": phrase, "alasan": alasan_sp})
            elif isinstance(item, str) and item.strip():
                suspicious_phrases.append({"phrase": item.strip(), "alasan": ""})

    # education_tips: 2-3 tips edukasi singkat untuk mengenali pola serupa.
    raw_tips = raw.get("education_tips", [])
    education_tips = []
    if isinstance(raw_tips, list):
        for item in raw_tips:
            if isinstance(item, dict):
                tip = str(item.get("tip", item.get("text", ""))).strip()
                if tip:
                    education_tips.append(tip)
            elif isinstance(item, str) and item.strip():
                education_tips.append(item.strip())
    # Batasi maksimal 3 tips.
    education_tips = education_tips[:3]

    return {
        "risk_score": score,
        "verdict": verdict,
        "red_flags": red_flags,
        "score_breakdown": score_breakdown,
        "score_calculation": score_calculation,
        "suspicious_phrases": suspicious_phrases,
        "education_tips": education_tips,
        "recommendation": recommendation,
    }


def _esc(text):
    """Escape karakter HTML agar aman ditampilkan."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


# ---------------------------------------------------------------------------
# Highlight frasa mencurigakan di pesan asli
# ---------------------------------------------------------------------------
def _render_highlighted_message(message, suspicious_phrases):
    """Tampilkan ulang pesan dengan frasa mencurigakan di-highlight.

    Memakai concatenation/"".join() — bukan f-string triple-quote panjang —
    agar aman dari SyntaxError Python 3.14.
    """
    if not message:
        return ""

    # Kumpulkan frasa unik (case-insensitive dedup, simpan teks asli dari model).
    seen = set()
    phrases = []
    for sp in suspicious_phrases:
        p = sp.get("phrase", "")
        key = p.lower()
        if p and key not in seen:
            seen.add(key)
            phrases.append(sp)

    # Pindai pesan: cari semua kemunculan frasa (case-insensitive), tandai
    # rentangnya, lalu bangun HTML per-segmen.
    lower_msg = message.lower()
    matches = []  # list of (start, end, alasan)
    for sp in phrases:
        needle = sp["phrase"].lower()
        if not needle:
            continue
        start = 0
        while True:
            idx = lower_msg.find(needle, start)
            if idx == -1:
                break
            matches.append((idx, idx + len(needle), sp.get("alasan", "")))
            start = idx + len(needle)

    if not matches:
        # Tidak ada frasa cocok → tampilkan pesan apa adanya.
        return _esc(message)

    # Urutkan & buang overlap (frasa yang tumpang-tindih).
    matches.sort()
    clean = []
    last_end = -1
    for s, e, alasan in matches:
        if s < last_end:
            continue  # overlap, lewati
        clean.append((s, e, alasan))
        last_end = e

    # Bangun HTML dengan join.
    parts = []
    cursor = 0
    for s, e, alasan in clean:
        if s > cursor:
            parts.append(_esc(message[cursor:s]))
        title_attr = (" title='" + _esc(alasan) + "'") if alasan else ""
        mark = (
            "<mark style='background:#ffe066;color:#111;border-radius:3px;"
            "padding:0 2px;font-weight:600;border:1px solid #d4a017;'" + title_attr + ">"
            + _esc(message[s:e]) + "</mark>"
        )
        parts.append(mark)
        cursor = e
    if cursor < len(message):
        parts.append(_esc(message[cursor:]))

    return "".join(parts)


# ---------------------------------------------------------------------------
# Styling verdict berdasarkan level risiko (KODE SEMANTIK — logika tidak diubah).
# Mapping label verdict -> warna, ikon, dan label tampilan yang ramah pengguna.
# Status SELALU diwakili ikon + teks, bukan warna saja.
# ---------------------------------------------------------------------------
_VERDICT_STYLE = {
    "AMAN": {
        "color": "#35C98B",       # hijau
        "color_dark": "#1F8F5A",
        "icon": "OK",
        "label": "Aman",
        "summary": "Pesan ini tidak menunjukkan ciri penipuan yang berarti. Tetap waspada jika ragu.",
    },
    "WASPADA": {
        "color": "#F5B83D",       # amber
        "color_dark": "#C8931F",
        "icon": "!",
        "label": "Perlu Diwaspadai",
        "summary": "Pesan memiliki beberapa ciri mencurigakan. Periksa kembali sebelum menanggapi.",
    },
    "BAHAYA": {
        "color": "#F06464",       # merah
        "color_dark": "#C73E3E",
        "icon": "!",
        "label": "Risiko Tinggi",
        "summary": "Pesan ini menunjukkan indikasi penipuan/phishing yang kuat. Hindari menanggapi.",
    },
}


def _render_card(result, message_type, message):
    """Render hasil analisis sebagai kartu dashboard cybersecurity.

    Hierarki (dari paling menonjol ke paling teknis):
      1. VERDICT  - ikon status + label besar + skor besar + risk meter + ringkasan
      2. BUKTI    - "Mengapa pesan ini ditandai?" (list red flags, ikon + judul + alasan)
      3. SARAN    - saran tindakan menonjol (background sesuai level)
      4. DETAIL   - rincian skor poin (collapsible, kurang menonjol dari verdict)
      5. PESAN    - pesan asli dengan frasa mencurigakan di-highlight
      6. TIPS     - tips edukasi mengenali pola serupa

    Seluruh HTML dibangun dengan concatenation / ''.join() - BUKAN f-string
    triple-quote dengan kutip bersarang - agar aman dari SyntaxError Python 3.14.
    Kartu hasil utama memakai latar terang #F5F8FA dengan teks gelap.
    """
    style = _VERDICT_STYLE[result["verdict"]]
    score = result["risk_score"]
    verdict = result["verdict"]
    color = style["color"]
    label = style["label"]
    icon = style["icon"]
    summary = style["summary"]
    dark = style["color_dark"]

    # Warna teks gelap di atas kartu terang.
    text_dark = "#0D1B2A"
    text_dark_sec = "#3D556F"
    result_card = "#FFFFFF"
    result_border = "#E2E8F0"
    result_bg = "#F5F8FA"

    # --- 1. VERDICT - elemen terkuat ---
    # Ikon status dalam lingkaran + label besar + skor besar + risk meter.
    verdict_head = []
    verdict_head.append(
        "<div class='sa-verdict' style='display:flex;align-items:center;gap:18px;"
        "flex-wrap:wrap;'>"
    )
    # Lingkaran ikon status.
    verdict_head.append(
        "<div style='flex:0 0 auto;width:60px;height:60px;border-radius:50%;"
        "display:flex;align-items:center;justify-content:center;"
        "background:" + color + ";color:#fff;font-size:22px;font-weight:800;"
        "line-height:1;flex-shrink:0;'>"
        + _esc(icon) + "</div>"
    )
    # Label + skor.
    verdict_head.append(
        "<div style='flex:1 1 240px;min-width:200px;'>"
        "<div style='font-size:12px;font-weight:600;color:" + text_dark_sec
        + ";text-transform:uppercase;letter-spacing:0.6px;margin-bottom:2px;'>"
        "Verdict</div>"
        "<div style='font-size:22px;font-weight:800;color:" + dark
        + ";line-height:1.2;'>" + _esc(label) + "</div>"
        "</div>"
    )
    # Skor besar.
    verdict_head.append(
        "<div style='flex:0 0 auto;text-align:right;'>"
        "<div style='font-size:12px;font-weight:600;color:" + text_dark_sec
        + ";text-transform:uppercase;letter-spacing:0.6px;'>Skor Risiko</div>"
        "<div style='font-size:40px;font-weight:800;color:" + dark
        + ";line-height:1;font-family:JetBrains Mono,Menlo,monospace;'>"
        + str(score) + "<span style='font-size:18px;color:" + text_dark_sec
        + ";font-weight:700;'>/99</span></div>"
        "</div>"
    )
    verdict_head.append("</div>")

    # Risk meter / progress bar.
    meter = (
        "<div style='margin-top:14px;'>"
        "<div style='display:flex;justify-content:space-between;font-size:11px;"
        "color:" + text_dark_sec + ";margin-bottom:5px;font-weight:500;'>"
        "<span>Aman</span><span>Waspada</span><span>Risiko Tinggi</span></div>"
        "<div style='position:relative;height:10px;border-radius:6px;overflow:hidden;"
        "background:#E6ECF2;'>"
        "<div style='width:" + str(score) + "%;height:100%;background:" + color
        + ";border-radius:6px;transition:width 0.4s ease;'></div>"
        "</div></div>"
    )

    # Ringkasan 1 kalimat.
    summary_html = (
        "<div style='margin-top:12px;font-size:14px;color:" + text_dark
        + ";line-height:1.6;'>" + _esc(summary) + "</div>"
    )

    verdict_block = (
        "<div style='padding:20px 22px;background:" + result_card
        + ";border:1px solid " + result_border + ";border-radius:12px;"
        "border-left:4px solid " + color + ";'>"
        + "".join(verdict_head) + meter + summary_html + "</div>"
    )

    # --- 2. BUKTI - "Mengapa pesan ini ditandai?" (list red flags) ---
    evidence_items = []
    if result["red_flags"]:
        for rf in result["red_flags"]:
            pts = rf.get("points", 0)
            badge = (
                "<span style='display:inline-block;margin-left:6px;padding:1px 8px;"
                "font-size:12px;font-weight:700;color:#fff;background:" + color
                + ";border-radius:10px;vertical-align:middle;'>+" + str(pts) + "</span>"
            )
            alasan = rf["alasan"]
            alasan_html = ""
            if alasan:
                alasan_html = (
                    "<div style='font-size:13px;color:" + text_dark_sec
                    + ";margin-top:3px;line-height:1.5;'>" + _esc(alasan) + "</div>"
                )
            evidence_items.append(
                "<li style='margin-bottom:10px;padding-left:28px;position:relative;"
                "list-style:none;'>"
                "<span style='position:absolute;left:0;top:0;width:20px;height:20px;"
                "border-radius:50%;background:" + color + "22;color:" + dark
                + ";font-size:11px;font-weight:800;display:flex;align-items:center;"
                "justify-content:center;'>!</span>"
                "<div style='font-size:14px;font-weight:700;color:" + text_dark
                + ";line-height:1.4;'>" + _esc(rf["flag"]) + badge + "</div>"
                + alasan_html + "</li>"
            )
        evidence_list = (
            "<ul style='margin:0;padding:0;list-style:none;'>" + "".join(evidence_items) + "</ul>"
        )
    else:
        evidence_list = (
            "<div style='font-size:13px;color:" + text_dark_sec + ";'>"
            "Tidak ada ciri mencurigakan yang terdeteksi pada pesan ini.</div>"
        )

    evidence_block = (
        "<div style='margin-top:16px;'>"
        "<div style='font-size:11px;font-weight:700;color:" + text_dark_sec
        + ";text-transform:uppercase;letter-spacing:0.6px;margin-bottom:10px;'>"
        "Mengapa pesan ini ditandai?</div>"
        + evidence_list + "</div>"
    )

    # --- 3. SARAN TINDAKAN - section menonjol sesuai level ---
    recommendation = result["recommendation"]
    rec_block = (
        "<div style='margin-top:16px;padding:14px 16px;background:" + color + "14;"
        "border:1px solid " + color + "55;border-radius:10px;'>"
        "<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px;'>"
        "<span style='font-size:16px;'>[i]</span>"
        "<span style='font-size:12px;font-weight:700;color:" + dark
        + ";text-transform:uppercase;letter-spacing:0.5px;'>Saran Tindakan</span>"
        "</div>"
        "<div style='font-size:14px;color:" + text_dark + ";line-height:1.6;'>"
        + _esc(recommendation) + "</div></div>"
    )

    # --- 4. DETAIL TEKNIS - rincian skor poin (collapsible) ---
    breakdown = result.get("score_breakdown", [])
    calc_text = result.get("score_calculation", "")
    bd_items = []
    for b in breakdown:
        bd_items.append(
            "<li style='margin-bottom:4px;display:flex;justify-content:space-between;"
            "gap:12px;font-size:13px;'><span style='color:" + text_dark + ";'>"
            + _esc(b["faktor"]) + "</span><span style='color:" + dark
            + ";font-weight:700;font-family:JetBrains Mono,Menlo,monospace;'>+"
            + str(b["points"]) + "</span></li>"
        )
    if bd_items:
        breakdown_html = (
            "<ul style='margin:8px 0 0 0;padding:0;list-style:none;'>"
            + "".join(bd_items) + "</ul>"
        )
    else:
        if verdict == "AMAN":
            bd_placeholder = "Tidak ada faktor risiko yang berkontribusi - pesan terindikasi aman."
        else:
            bd_placeholder = "Tidak ada rincian faktor poin untuk pesan ini."
        breakdown_html = (
            "<div style='margin-top:8px;font-size:13px;color:" + text_dark_sec
            + ";'>" + _esc(bd_placeholder) + "</div>"
        )
    calc_html = (
        "<div style='margin-top:10px;padding:8px 12px;background:#F0F4F8;border-radius:8px;"
        "font-size:13px;color:" + text_dark + ";font-family:JetBrains Mono,Menlo,monospace;'>"
        + _esc(calc_text) + "</div>"
    )
    # Collapsible via <details> native - kurang menonjol dari verdict.
    detail_block = (
        "<details style='margin-top:16px;border:1px solid " + result_border
        + ";border-radius:10px;overflow:hidden;'>"
        "<summary style='cursor:pointer;padding:12px 16px;font-size:13px;font-weight:700;"
        "color:" + text_dark_sec + ";background:#F0F4F8;list-style:none;"
        "display:flex;align-items:center;justify-content:space-between;'>"
        "<span>[+] Rincian Skor &amp; Faktor Poin</span>"
        "<span style='font-size:11px;font-weight:600;color:" + text_dark_sec
        + ";'>Buka detail</span></summary>"
        "<div style='padding:14px 16px;'>" + breakdown_html + calc_html + "</div>"
        "</details>"
    )

    # --- 5. PESAN dengan highlight frasa mencurigakan ---
    highlighted = _render_highlighted_message(message, result.get("suspicious_phrases", []))
    msg_block = (
        "<div style='margin-top:16px;'>"
        "<div style='font-size:11px;font-weight:700;color:" + text_dark_sec
        + ";text-transform:uppercase;letter-spacing:0.6px;margin-bottom:8px;'>"
        "Pesan Diperiksa</div>"
        "<div style='font-size:14px;color:" + text_dark + ";white-space:pre-wrap;"
        "line-height:1.6;background:#F0F4F8;padding:12px 14px;border-radius:8px;"
        "border:1px solid " + result_border + ";'>" + highlighted + "</div>"
        "<div style='font-size:12px;color:" + text_dark_sec + ";margin-top:6px;'>"
        "Jenis pesan: <strong style='color:" + text_dark + ";'>"
        + _esc(message_type) + "</strong> - Frasa berbahaya ditandai "
        "<mark style='background:#ffe066;color:#111;'>kuning</mark>.</div>"
        "</div>"
    )

    # --- 6. TIPS edukasi mengenali pola serupa ---
    tips = result.get("education_tips", [])
    if tips:
        tip_items = []
        for tip in tips:
            tip_items.append(
                "<li style='margin-bottom:6px;padding-left:24px;position:relative;"
                "list-style:none;font-size:13px;color:" + text_dark + ";line-height:1.5;'>"
                "<span style='position:absolute;left:0;top:0;color:" + color
                + ";font-weight:800;'>&gt;</span>" + _esc(tip) + "</li>"
            )
        tips_html = (
            "<ul style='margin:0;padding:0;list-style:none;'>" + "".join(tip_items) + "</ul>"
        )
    else:
        tips_html = (
            "<div style='font-size:13px;color:" + text_dark_sec + ";'>"
            "Tidak ada tips tambahan untuk kasus ini.</div>"
        )
    tips_block = (
        "<div style='margin-top:16px;padding:14px 16px;background:" + result_card
        + ";border:1px solid " + result_border + ";border-radius:10px;'>"
        "<div style='display:flex;align-items:center;gap:8px;margin-bottom:8px;'>"
        "<span style='font-size:16px;'>[tip]</span>"
        "<span style='font-size:12px;font-weight:700;color:" + text_dark_sec
        + ";text-transform:uppercase;letter-spacing:0.5px;'>"
        "Tips Mengenali Penipuan Serupa</span></div>"
        + tips_html + "</div>"
    )

    # --- Susun kartu utama ---
    card_parts = []
    card_parts.append(
        "<div style='background:" + result_bg + ";border:1px solid " + result_border
        + ";border-radius:16px;padding:24px;font-family:Plus Jakarta Sans,Inter,"
        "system-ui,Arial,sans-serif;color:" + text_dark + ";box-shadow:0 2px 8px rgba(0,0,0,0.04);'>"
    )
    card_parts.append(verdict_block)
    card_parts.append(evidence_block)
    card_parts.append(rec_block)
    card_parts.append(detail_block)
    card_parts.append(msg_block)
    card_parts.append(tips_block)
    card_parts.append("</div>")

    return "".join(card_parts)


# ---------------------------------------------------------------------------
# Fungsi utama analisis
# ---------------------------------------------------------------------------
def analyze_message(message, message_type, model_choice):
    """Analisis pesan dan kembalikan (kartu_html, status).

    model_choice: label model dari dropdown UI (key di AI_MODELS).
    """
    message = (message or "").strip()
    if not message:
        return "", "⚠️ Mohon tempel pesan yang ingin dianalisis terlebih dahulu."

    # Resolusi label → ID model. Fallback ke default kalau label tidak dikenal.
    model_id = AI_MODELS.get(model_choice, AI_MODELS[DEFAULT_MODEL_LABEL])
    model_label = model_choice if model_choice in AI_MODELS else DEFAULT_MODEL_LABEL

    try:
        client = _build_client()
    except RuntimeError as exc:
        return "", f"❌ Konfigurasi bermasalah: {exc}"

    user_prompt = (
        f"Jenis pesan: {message_type}\n\n"
        f"Pesan yang harus dianalisis:\n\"\"\"\n{message}\n\"\"\"\n\n"
        "Analisis pesan di atas dan jawab dengan objek JSON sesuai format yang diminta."
    )

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        # ModelScope mengembalikan error 400 "has no provider supported" untuk
        # model yang tidak aktif/tidak didukung. Beri pesan yang jelas supaya
        # user tahu penyebabnya dan bisa memilih model lain.
        if "no provider supported" in msg.lower():
            return "", (
                f"❌ Model '{model_label}' saat ini tidak didukung oleh "
                "ModelScope (no provider supported). Silakan pilih model lain "
                "pada dropdown."
            )
        return "", f"❌ Gagal memanggil model AI ({model_label}). Detail: {exc}"

    raw = _extract_json(content)
    if raw is None:
        # Fallback: tampilkan balasan mentah agar user tahu model membalas apa.
        preview = content.strip()[:300]
        return "", (
            "⚠️ Model membalas di luar format JSON yang diharapkan, "
            "sehingga hasil tidak bisa ditampilkan sebagai kartu. "
            f"Balasan mentah (dipotong):\n\n{preview}"
        )

    try:
        result = _normalize_result(raw)
    except ValueError as exc:
        return "", f"❌ Gagal memahami hasil analisis model: {exc}"

    card_html = _render_card(result, message_type, message)
    status = (
        f"Analisis selesai dengan {model_label}. "
        f"Verdict: {result['verdict']} (skor {result['risk_score']}/99)."
    )
    return card_html, status


# ---------------------------------------------------------------------------
# Contoh pesan penipuan untuk gr.Examples
# ---------------------------------------------------------------------------
EXAMPLES = [
    [
        "Selamat! Anda mendapatkan hadiah mobil Toyota Avanza dari program undian GOTO 2024. "
        "Untuk klaim hadiah, silakan transfer biaya administrasi Rp 275.000 ke rekening BCA "
        "0881234567 a.n. Budi Santoso. Konfirmasi ke WA 081234567890. Mohon segera, "
        "hadiah hangus dalam 2 jam.",
        "SMS",
    ],
    [
        "Yth. Nasabah Bank Mandiri, akun Anda akan diblokir dalam 24 jam karena aktivitas "
        "mencurigakan. Verifikasi sekarang di: mandiri-secure-verify.xyz/login "
        "untuk menghindari pemblokiran. Abaikan pesan ini jika sudah memverifikasi.",
        "Email",
    ],
    [
        "Kode OTP BCA Anda: 829174. Demi keamanan, JANGAN bagikan kode ini kepada siapapun, "
        "termasuk pihak yang mengaku dari BCA. BCA tidak pernah meminta kode OTP via telepon "
        "atau WhatsApp.",
        "SMS",
    ],
]


# ---------------------------------------------------------------------------
# UI Gradio
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Palet warna Teal/Cyan (menggantikan tema ungu default)
# ---------------------------------------------------------------------------
_DS = {
    "bg": "#07111F", "surface": "#0D1B2A", "elevated": "#13263A", "input": "#101F31",
    "border": "#24384F", "primary": "#16C7B5", "primary_hover": "#0FA99A",
    "primary_pressed": "#087F78", "info": "#58A6FF",
    "text": "#F7FAFC", "text_sec": "#A8B5C7",
    "safe": "#35C98B", "warn": "#F5B83D", "danger": "#F06464",
    "result_bg": "#F5F8FA", "result_card": "#FFFFFF", "result_border": "#E2E8F0",
}


def _build_theme():
    """Bangun tema Gradio kustom: dashboard cybersecurity gelap + teal."""
    theme = gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50="#E6FBF8", c100="#C4F4EC", c200="#8FE8DC", c300="#5BDBCB",
            c400="#16C7B5", c500="#0FA99A", c600="#087F78", c700="#066861",
            c800="#04504C", c900="#033F3B", c950="#022B28",
        ),
        secondary_hue=gr.themes.Color(
            c50="#EFF6FF", c100="#DBEAFE", c200="#BFDBFE", c300="#93C5FD",
            c400="#58A6FF", c500="#3B82F6", c600="#2563EB", c700="#1D4ED8",
            c800="#1E40AF", c900="#1E3A8A", c950="#172554",
        ),
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Plus Jakarta Sans"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
        radius_size="lg",
    )
    theme.set(
        body_background_fill=_DS["bg"],
        body_background_fill_dark=_DS["bg"],
        body_text_color=_DS["text"],
        body_text_color_dark=_DS["text"],
        body_text_color_subdued=_DS["text_sec"],
        body_text_color_subdued_dark=_DS["text_sec"],
        block_background_fill=_DS["surface"],
        block_background_fill_dark=_DS["surface"],
        block_border_color=_DS["border"],
        block_border_color_dark=_DS["border"],
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="16px",
        block_padding="28px",
        block_title_text_color=_DS["text"],
        block_title_text_color_dark=_DS["text"],
        block_title_text_weight="700",
        block_label_text_color=_DS["text_sec"],
        block_label_text_color_dark=_DS["text_sec"],
        block_label_text_weight="600",
        block_label_margin="0 0 8px 0",
        input_background_fill=_DS["input"],
        input_background_fill_dark=_DS["input"],
        input_border_color=_DS["border"],
        input_border_color_dark=_DS["border"],
        input_border_color_focus=_DS["primary"],
        input_border_color_focus_dark=_DS["primary"],
        input_border_width="1px",
        input_border_width_dark="1px",
        input_placeholder_color="#6B7C95",
        input_placeholder_color_dark="#6B7C95",
        input_radius="10px",
        input_text_size="14px",
        input_text_weight="400",
        button_primary_background_fill=_DS["primary"],
        button_primary_background_fill_dark=_DS["primary"],
        button_primary_background_fill_hover=_DS["primary_hover"],
        button_primary_background_fill_hover_dark=_DS["primary_hover"],
        button_primary_text_color="#07111F",
        button_primary_text_color_dark="#07111F",
        button_primary_border_color="transparent",
        button_primary_border_color_hover="transparent",
        button_large_radius="10px",
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_hover=_DS["elevated"],
        button_secondary_border_color=_DS["border"],
        button_secondary_text_color=_DS["text_sec"],
        checkbox_background_color=_DS["input"],
        checkbox_background_color_selected=_DS["primary"],
        checkbox_border_color=_DS["border"],
        checkbox_border_color_selected=_DS["primary"],
        checkbox_label_text_color=_DS["text"],
        checkbox_label_text_color_dark=_DS["text"],
        block_shadow="0 4px 16px rgba(0,0,0,0.25)",
    )
    return theme


_APP_CSS = """
:root{
  --bg:#07111F; --surface:#0D1B2A; --elevated:#13263A; --input:#101F31;
  --border:#24384F; --primary:#16C7B5; --primary-hover:#0FA99A; --primary-pressed:#087F78;
  --text:#F7FAFC; --text-sec:#A8B5C7; --info:#58A6FF;
  --safe:#35C98B; --warn:#F5B83D; --danger:#F06464;
}
*{ box-sizing:border-box; }
.gradio-container, .gradio-container-app{
  background:var(--bg) !important;
  max-width:1280px !important;
  font-family:'Plus Jakarta Sans',Inter,system-ui,Arial,sans-serif !important;
}
footer{ display:none !important; }

/* === HEADER === */
.sa-header{ display:flex; align-items:center; gap:12px; padding:6px 0 2px; }
.sa-header .sa-shield{
  width:64px; height:64px; border-radius:14px;
  background:linear-gradient(135deg,#16C7B5,#087F78);
  display:flex; align-items:center; justify-content:center;
  font-size:36px; color:#07111F; flex:0 0 auto;
  box-shadow:0 4px 12px rgba(22,199,181,0.35);
}
.sa-header .sa-brand{ display:flex; flex-direction:column; line-height:1.2; }
.sa-header .sa-brand .sa-name{
  font-size:30px; font-weight:800; color:var(--text); letter-spacing:-0.2px;
}
.sa-header .sa-brand .sa-sub{
  font-size:14px; color:var(--text-sec); font-weight:700; letter-spacing:1px;
}

/* === HERO === */
.sa-hero{ padding:28px 0 22px; border-bottom:1px solid var(--border); margin-bottom:24px; }
.sa-hero .sa-eyebrow{
  font-size:12px; font-weight:700; color:var(--primary);
  text-transform:uppercase; letter-spacing:1.4px; margin-bottom:8px;
}
.sa-hero .sa-title{
  font-size:42px; font-weight:800; color:var(--text);
  line-height:1.1; letter-spacing:-0.6px; margin:0 0 10px 0;
}
.sa-hero .sa-subtitle{
  font-size:15px; color:var(--text-sec); line-height:1.55; max-width:560px; margin-top:0;
}
.sa-trust{ display:flex; flex-wrap:wrap; gap:8px 18px; font-size:13px; color:var(--text-sec); font-weight:500; }
.sa-trust .sa-trust-item{ display:flex; align-items:center; gap:6px; }
.sa-trust .sa-trust-item .sa-dot{
  width:6px; height:6px; border-radius:50%; background:var(--primary); display:inline-block;
}

/* === CARDS generik === */
.sa-card, .gradio-container .form{
  background:var(--surface) !important;
  border:1px solid var(--border) !important;
  border-radius:16px !important;
  padding:24px !important;
  box-shadow:0 4px 16px rgba(0,0,0,0.25);
}

/* === INPUT card === */
.sa-card-title{ font-size:18px; font-weight:700; color:var(--text); margin:0 0 4px; }
.sa-card-desc{ font-size:13px; color:var(--text-sec); line-height:1.5; margin:0 0 18px; }

.sa-input textarea{
  min-height:220px !important; font-size:14px !important; line-height:1.6 !important;
  background:var(--input) !important; color:var(--text) !important;
  border:1px solid var(--border) !important; border-radius:10px !important;
  padding:12px 14px !important;
}
.sa-input textarea:focus{
  border-color:var(--primary) !important;
  box-shadow:0 0 0 3px rgba(22,199,181,0.18) !important;
  outline:none !important;
}
.gradio-container label, .gradio-container .gr-block > label{
  color:var(--text) !important; font-weight:600 !important; font-size:14px !important;
}

.sa-privacy{
  display:flex; align-items:flex-start; gap:8px;
  margin-top:14px; padding:10px 12px;
  background:var(--input); border:1px solid var(--border); border-radius:8px;
  font-size:13px; color:var(--text-sec); line-height:1.5;
}
.sa-privacy .sa-lock{ flex:0 0 auto; color:var(--primary); font-size:14px; margin-top:1px; }

.sa-analyze-btn button, .gradio-container .button-primary{
  width:100% !important;
  background:var(--primary) !important; color:#07111F !important;
  font-size:15px !important; font-weight:700 !important;
  border:none !important; border-radius:10px !important;
  min-height:48px !important; padding:14px 20px !important;
  box-shadow:0 4px 14px rgba(22,199,181,0.28);
  display:flex; align-items:center; justify-content:center; gap:8px;
}
.sa-analyze-btn button:hover{ background:var(--primary-hover) !important; }
.sa-analyze-btn button:active{ background:var(--primary-pressed) !important; }

.sa-status textarea, .sa-status input{
  background:var(--input) !important; color:var(--text) !important;
  border:1px solid var(--border) !important; border-radius:8px !important;
  font-size:13px !important; font-family:inherit !important;
}

/* === EMPTY STATE hasil === */
/* Tinggi min 420px + height 100% agar kolom kanan sejajar dengan kolom input kiri. */
.sa-empty{
  display:flex; flex-direction:column; align-items:center; justify-content:flex-start;
  text-align:center; padding:32px; min-height:420px; height:100%; color:var(--text-sec);
  box-sizing:border-box;
}
.sa-empty .sa-empty-icon{
  width:56px; height:56px; border-radius:14px;
  background:rgba(22,199,181,0.12); border:1px solid rgba(22,199,181,0.25);
  display:flex; align-items:center; justify-content:center;
  font-size:48px; line-height:1; color:var(--primary); margin-bottom:14px;
}
.sa-empty .sa-empty-title{ font-size:18px; font-weight:700; color:var(--text); margin:0 0 6px; }
.sa-empty .sa-empty-desc{ font-size:13px; color:var(--text-sec); line-height:1.5; margin:0; }
/* Garis pemisah tipis. */
.sa-empty .sa-empty-divider{
  width:100%; border-top:1px solid var(--border); margin:20px 0;
}
/* Heading kecil "Yang diperiksa AI:". */
.sa-empty .sa-empty-heading{
  font-size:12px; font-weight:700; color:var(--primary);
  text-transform:uppercase; letter-spacing:0.6px; margin:0 0 14px;
}
/* List item: flex ikon kiri + teks kanan. List rata kiri. */
.sa-empty .sa-empty-list{
  list-style:none; margin:0; padding:0; width:100%;
  display:flex; flex-direction:column; align-items:flex-start;
}
.sa-empty .sa-empty-list li{
  display:flex; align-items:center; gap:10px; margin-bottom:12px;
  font-size:13px; color:var(--text-sec); line-height:1.5;
}
.sa-empty .sa-empty-list li .sa-li-icon{
  flex:0 0 auto; font-size:18px; line-height:1;
}

/* === SPINNER === */
.sa-spinner-wrap{ text-align:center; padding:40px 8px; }
.sa-spinner{
  display:inline-block; width:42px; height:42px;
  border:4px solid var(--border); border-top-color:var(--primary);
  border-radius:50%; animation:sa-spin 0.8s linear infinite;
}
.sa-spinner-text{
  margin-top:14px; color:var(--primary); font-size:14px; font-weight:600;
  font-family:'Plus Jakarta Sans',Inter,sans-serif;
}
@keyframes sa-spin{ to{ transform:rotate(360deg); } }

/* === HIGHLIGHT frasa mencurigakan === */
mark{
  background:#ffe066; color:#111; border-radius:3px; padding:0 3px;
  font-weight:700; border:1px solid #d4a017; cursor:help;
}

/* === ERROR STATE - kartu merah lembut === */
.sa-error-card{
  display:flex; align-items:flex-start; gap:14px;
  padding:20px 22px; border-radius:12px;
  background:rgba(240,100,100,0.10); border:1px solid rgba(240,100,100,0.35);
}
.sa-error-card .sa-err-icon{
  flex:0 0 auto; width:40px; height:40px; border-radius:50%;
  background:rgba(240,100,100,0.18); color:var(--danger);
  display:flex; align-items:center; justify-content:center;
  font-size:20px; font-weight:800;
}
.sa-error-card .sa-err-body{ flex:1; }
.sa-error-card .sa-err-title{ font-size:16px; font-weight:700; color:#F7B0B0; margin:0 0 4px; }
.sa-error-card .sa-err-msg{ font-size:14px; color:var(--text); line-height:1.6; margin:0 0 12px; }
.sa-error-card .sa-err-retry{
  display:inline-block; padding:10px 20px; border-radius:10px;
  background:var(--danger); color:#fff; font-size:13px; font-weight:700;
  border:none; cursor:pointer; font-family:inherit; min-height:44px;
}

/* === FOOTER === */
.sa-footer{ margin-top:36px; padding:28px 0 8px; border-top:1px solid var(--border); }
.sa-footer .sa-foot-top{ display:flex; align-items:flex-start; gap:14px; flex-wrap:wrap; margin-bottom:18px; }
.sa-footer .sa-foot-shield{
  width:36px; height:36px; border-radius:8px; background:var(--elevated);
  display:flex; align-items:center; justify-content:center;
  font-size:18px; color:var(--primary); flex:0 0 auto;
}
.sa-footer .sa-foot-name{ font-size:15px; font-weight:700; color:var(--text); margin:0 0 2px; }
.sa-footer .sa-foot-desc{
  font-size:13px; color:var(--text-sec); line-height:1.5; max-width:520px; margin:0;
}
/* Baris tombol footer (gr.Row ber-class sa-foot-links) - tampil sebagai link teks. */
.sa-foot-links{ display:flex; flex-wrap:wrap; align-items:center; gap:8px 20px; font-size:13px; color:var(--text-sec); }
/* Tombol footer tampil sebagai link teks (bukan tombol ber-background). */
.sa-foot-links button,
.sa-foot-link button{
  background:transparent !important; border:none !important;
  color:var(--text-sec) !important; font-size:13px !important; font-weight:500 !important;
  padding:8px 4px !important; min-height:36px !important; cursor:pointer !important;
  text-decoration:none; font-family:inherit !important; box-shadow:none !important;
}
.sa-foot-links button:hover,
.sa-foot-link button:hover{ color:var(--primary) !important; text-decoration:underline !important; }
.sa-footer .sa-foot-legal{ margin-top:14px; font-size:12px; color:#6B7C95; line-height:1.5; }

/* === INFO PANEL (konten footer yang muncul saat tombol diklik) === */
.sa-info-panel{
  background:var(--surface) !important; border:1px solid var(--border) !important;
  border-radius:16px !important; padding:24px 28px !important; margin-bottom:16px;
  box-shadow:0 4px 16px rgba(0,0,0,0.25);
}
.sa-info-panel .close-btn-wrap{ display:flex; justify-content:flex-end; margin-bottom:8px; }
.sa-info-panel .close-btn-wrap button{
  background:transparent !important; border:1px solid var(--border) !important;
  color:var(--text-sec) !important; font-size:12px !important; font-weight:600 !important;
  padding:6px 14px !important; border-radius:8px !important; min-height:36px !important;
  cursor:pointer !important; font-family:inherit !important; box-shadow:none !important;
}
.sa-info-panel .close-btn-wrap button:hover{
  border-color:var(--primary) !important; color:var(--primary) !important;
}
/* Markdown di dalam panel: teks terang, kontras cukup. */
.sa-info-panel { color:var(--text) !important; }
.sa-info-panel h2, .sa-info-panel h3{ color:var(--text) !important; }
.sa-info-panel p, .sa-info-panel li{ color:var(--text-sec) !important; line-height:1.6; }
.sa-info-panel strong{ color:var(--primary) !important; }

/* === Contoh (gr.Examples) === */
.gradio-container .examples, .gradio-container .gr-examples{
  background:var(--surface) !important; border:1px solid var(--border) !important;
  border-radius:16px !important; padding:20px !important;
}
.gradio-container .gr-examples-header{ color:var(--text) !important; font-weight:700 !important; }

/* === RESPONSIF === */
@media (max-width:768px){
  .sa-hero .sa-title{ font-size:30px; }
  .sa-input textarea{ min-height:180px !important; }
  .gradio-container{ padding:12px !important; }
  .sa-card, .gradio-container .form{ padding:18px !important; }
}

/* === Aksesibilitas: focus keyboard terlihat === */
:focus-visible{ outline:2px solid var(--primary); outline-offset:2px; }
.gradio-container button:focus-visible, .gradio-container a:focus-visible{
  outline:2px solid var(--primary); outline-offset:2px;
}
"""


# HTML empty-state hasil: konten edukatif (ikon + judul + subjudul + divider +
# heading "Yang diperiksa AI:" + list 4 item). Dibangun dengan concatenation.
_EMPTY_RESULT_HTML = (
    "<div class='sa-empty'>"
    "<div class='sa-empty-icon'>\U0001F6E1️</div>"
    "<div class='sa-empty-title'>Hasil analisis akan muncul di sini</div>"
    "<div class='sa-empty-desc'>Tempel pesan mencurigakan di sebelah kiri "
    "untuk memulai.</div>"
    "<div class='sa-empty-divider'></div>"
    "<div class='sa-empty-heading'>Yang diperiksa AI:</div>"
    "<ul class='sa-empty-list'>"
    "<li><span class='sa-li-icon'>\U0001F517</span>"
    "<span>Tautan mencurigakan atau disingkat</span></li>"
    "<li><span class='sa-li-icon'>\U0001F511</span>"
    "<span>Permintaan OTP, kata sandi, atau data pribadi</span></li>"
    "<li><span class='sa-li-icon'>⏰</span>"
    "<span>Bahasa mendesak atau ancaman</span></li>"
    "<li><span class='sa-li-icon'>\U0001F3E6</span>"
    "<span>Peniruan bank atau instansi resmi</span></li>"
    "</ul>"
    "</div>"
)


def _render_error_card(status_text):
    """Bungkus pesan error/peringatan (dari analyze_message) jadi kartu merah lembut.

    analyze_message mengembalikan ("", status_berprefix_error) saat gagal.
    Status yang diawali emoji error/peringatan dianggap error; ditampilkan ramah
    tanpa traceback mentah ke user.
    """
    msg = (status_text or "").strip()
    clean = msg
    is_err = msg.startswith("X") or msg.startswith("!")  # fallback ascii
    # Deteksi prefix berbasis emoji.
    if msg.startswith("❌") or msg.startswith("X"):  # cross mark
        is_err = True
        title = "Analisis tidak bisa diselesaikan"
    elif msg.startswith("⚠") or msg.startswith("!"):  # warning
        is_err = True
        title = "Perlu perhatian"
    else:
        title = "Terjadi kendala"
    # Buang prefix emoji/ascii agar pesan bersih.
    for p in ("❌ ", "⚠️ ", "⚠ ", "❌", "⚠️", "⚠", "X ", "! "):
        if clean.startswith(p):
            clean = clean[len(p):]
            break
    parts = []
    parts.append("<div class='sa-error-card'>")
    parts.append("<div class='sa-err-icon'>!</div>")
    parts.append("<div class='sa-err-body'>")
    parts.append("<div class='sa-err-title'>" + _esc(title) + "</div>")
    parts.append("<div class='sa-err-msg'>" + _esc(clean) + "</div>")
    parts.append(
        "<button class='sa-err-retry' type='button' "
        "onclick=\"var t=document.querySelector('#sa-message textarea');"
        "if(t){t.focus();t.scrollIntoView({behavior:'smooth',block:'center'});}\">"
        "Coba Lagi</button>"
    )
    parts.append("</div></div>")
    return "".join(parts)


def build_ui():
    demo = gr.Blocks(title="Scam / Phishing Analyzer")
    with demo:
        # ---- HEADER ----
        gr.HTML(
            "<div class='sa-header'>"
            "<div class='sa-shield'>🛡️</div>"
            "<div class='sa-brand'>"
            "<div class='sa-name'>Scam Analyzer</div>"
            "<div class='sa-sub'>PHISHING DETECTION</div>"
            "</div>"
            "</div>"
        )

        # ---- HERO ----
        gr.HTML(
            "<div class='sa-hero'>"
            "<div class='sa-eyebrow'>Keamanan Pesan Digital</div>"
            "<h1 class='sa-title'>Periksa Pesan Mencurigakan</h1>"
            "<p class='sa-subtitle'>"
            "Tempelkan pesan SMS, email, atau chat yang mencurigakan. "
            "AI akan menganalisis indikasi penipuan/phishing dan menjelaskan "
            "alasannya secara ringkas dan mudah dipahami."
            "</p>"
            "<div class='sa-trust'>"
            "<span class='sa-trust-item'><span class='sa-dot'></span>Analisis cepat</span>"
            "<span class='sa-trust-item'><span class='sa-dot'></span>Mudah dipahami</span>"
            "<span class='sa-trust-item'><span class='sa-dot'></span>Privasi diutamakan</span>"
            "</div>"
            "</div>"
        )

        with gr.Row(equal_height=False):
            # ---- KIRI: INPUT (~52%) ----
            with gr.Column(scale=52, elem_classes="sa-input"):
                with gr.Group(elem_classes="sa-card"):
                    gr.HTML(
                        "<div class='sa-card-title'>Pesan yang ingin diperiksa</div>"
                        "<div class='sa-card-desc'>"
                        "Pilih model AI dan jenis pesan, lalu tempel pesan yang "
                        "ingin Anda analisis."
                        "</div>"
                    )
                    model_choice = gr.Dropdown(
                        choices=list(AI_MODELS.keys()),
                        value=DEFAULT_MODEL_LABEL,
                        label="Pilih Model AI",
                        info="Model yang dipakai untuk analisis.",
                    )
                    message_type = gr.Dropdown(
                        choices=["SMS", "Email", "Chat", "Lainnya"],
                        value="SMS",
                        label="Jenis Pesan",
                    )
                    message_input = gr.Textbox(
                        elem_id="sa-message",
                        label="Pesan Mencurigakan",
                        placeholder=(
                            "Tempel pesan SMS / email / chat yang ingin Anda periksa di sini.\n\n"
                            "Contoh:\n"
                            "\"Selamat! Anda memenangkan hadiah 100 juta. Transfer biaya admin "
                            "50rb ke rekening berikut untuk klaim...\""
                        ),
                        lines=10,
                        max_lines=20,
                    )
                    # Catatan privasi + ikon lock.
                    gr.HTML(
                        "<div class='sa-privacy'>"
                        "<span class='sa-lock'>\U0001F512</span>"
                        "<span>Konten hanya untuk analisis. Jangan masukkan kata sandi "
                        "atau info rahasia.</span>"
                        "</div>"
                    )
                    analyze_btn = gr.Button(
                        "Analisis Sekarang", variant="primary", size="lg",
                        elem_classes="sa-analyze-btn",
                    )

                # Contoh pesan (tetap di kolom kiri, di bawah input).
                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[message_input, message_type],
                    label="Contoh pesan penipuan (klik untuk mencoba)",
                )

            # ---- KANAN: HASIL (~48%) ----
            with gr.Column(scale=48):
                status_box = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=1,
                    elem_classes="sa-status",
                )
                # Elemen loading: awalnya kosong, diisi dengan spinner saat analisis berjalan.
                loading_html = gr.HTML(visible=False)
                result_html = gr.HTML(
                    value=_EMPTY_RESULT_HTML,
                    label="Hasil Analisis",
                )

        # Komponen spinner yang ditampilkan saat analisis berjalan.
        _SPINNER_HTML = (
            "<div class='sa-spinner-wrap'>"
            "<div class='sa-spinner'></div>"
            "<div class='sa-spinner-text'>AI sedang menganalisis pesan Anda...</div>"
            "</div>"
        )

        def _start_loading():
            """Tampilkan spinner, sembunyikan kartu hasil lama, update status."""
            return (
                gr.update(value=_SPINNER_HTML, visible=True),
                gr.update(visible=False),
                "Memproses...",
            )

        def _end_loading(card_html, status_text):
            """Sembunyikan spinner, tampilkan kartu hasil (atau kartu error) + status.

            Jika analyze_message mengembalikan kartu kosong + status error/peringatan,
            tampilkan kartu error merah lembut, bukan kosong.
            """
            is_error_status = bool(status_text) and (
                status_text.startswith("❌")  # cross mark
                or status_text.startswith("⚠")  # warning
            )
            if not card_html and is_error_status:
                shown = _render_error_card(status_text)
            else:
                shown = card_html if card_html else _EMPTY_RESULT_HTML
            return (
                gr.update(visible=False),
                gr.update(value=shown, visible=True),
                status_text,
            )

        # Saat tombol ditekan: pertama tampilkan spinner (instant), lalu jalankan analisis.
        analyze_btn.click(
            fn=_start_loading,
            inputs=None,
            outputs=[loading_html, result_html, status_box],
        ).then(
            fn=analyze_message,
            inputs=[message_input, message_type, model_choice],
            outputs=[result_html, status_box],
        ).then(
            fn=_end_loading,
            inputs=[result_html, status_box],
            outputs=[loading_html, result_html, status_box],
        )

        # ---- INFO PANEL (muncul saat tombol footer diklik) ----
        info_panel = gr.Markdown(visible=False, elem_classes="sa-info-panel")

        # ---- FOOTER ----
        gr.HTML(
            "<div class='sa-footer'>"
            "<div class='sa-foot-top'>"
            "<div class='sa-foot-shield'>\U0001F6E1️</div>"
            "<div>"
            "<div class='sa-foot-name'>Scam Analyzer</div>"
            "<div class='sa-foot-desc'>"
            "Alat bantu deteksi phishing & penipuan pesan berbasis AI. "
            "Hasil bersifat indikatif - tetap gunakan pertimbangan Anda sendiri."
            "</div>"
            "</div>"
            "</div>"
            "</div>"
        )
        # Tombol footer: tampil sebagai link teks (class sa-foot-link), bukan anchor.
        with gr.Row(elem_classes="sa-foot-links"):
            btn_cara = gr.Button("Cara Kerja", elem_classes="sa-foot-link")
            btn_privasi = gr.Button("Privasi", elem_classes="sa-foot-link")
            btn_keamanan = gr.Button("Keamanan", elem_classes="sa-foot-link")
            btn_syarat = gr.Button("Syarat Penggunaan", elem_classes="sa-foot-link")
            btn_lapor = gr.Button("Laporkan Masalah", elem_classes="sa-foot-link")
        gr.HTML(
            "<div class='sa-foot-legal'>"
            "Hasil analisis dihasilkan oleh AI dan bersifat indikatif. "
            "Jangan pernah mengirim uang atau data pribadi ke pihak yang tidak dikenal."
            "</div>"
        )

        # Tombol Tutup untuk menyembunyikan info_panel.
        btn_tutup = gr.Button("Tutup", elem_classes="sa-foot-link", size="sm")

        # --- Fungsi konten tiap panel (markdown). ---
        def _fn_cara():
            return gr.update(
                visible=True,
                value=(
                    "## Cara Kerja\n"
                    "1. Tempel pesan mencurigakan.\n"
                    "2. Pilih model AI & jenis pesan.\n"
                    "3. Klik Analisis Sekarang.\n"
                    "4. Lihat tingkat risiko, alasan, dan saran tindakan."
                ),
            )

        def _fn_privasi():
            return gr.update(
                visible=True,
                value=(
                    "## Privasi\n"
                    "- Pesan hanya dipakai untuk analisis saat itu.\n"
                    "- Tidak disimpan atau dibagikan.\n"
                    "- Jangan masukkan kata sandi/OTP."
                ),
            )

        def _fn_keamanan():
            return gr.update(
                visible=True,
                value=(
                    "## Keamanan\n"
                    "- Analisis memakai model AI ModelScope.\n"
                    "- Hasil bersifat indikatif, bukan jaminan.\n"
                    "- Verifikasi lewat kanal resmi instansi terkait."
                ),
            )

        def _fn_syarat():
            return gr.update(
                visible=True,
                value=(
                    "## Syarat Penggunaan\n"
                    "- Alat bantu edukasi mengenali penipuan.\n"
                    "- Tidak menggantikan pertimbangan pribadi.\n"
                    "- Keputusan ada di tangan pengguna."
                ),
            )

        def _fn_lapor():
            return gr.update(
                visible=True,
                value=(
                    "## Laporkan Masalah\n"
                    "Temukan bug atau hasil keliru? Laporkan ke "
                    "**blublublure@gmail.com** dengan deskripsi masalah."
                ),
            )

        def _fn_tutup():
            return gr.update(visible=False)

        # --- Daftarkan event handler (HARUS di dalam blok with demo). ---
        btn_cara.click(fn=_fn_cara, outputs=info_panel, api_name="info_cara_kerja")
        btn_privasi.click(fn=_fn_privasi, outputs=info_panel, api_name="info_privasi")
        btn_keamanan.click(fn=_fn_keamanan, outputs=info_panel, api_name="info_keamanan")
        btn_syarat.click(fn=_fn_syarat, outputs=info_panel, api_name="info_syarat")
        btn_lapor.click(fn=_fn_lapor, outputs=info_panel, api_name="info_lapor")
        btn_tutup.click(fn=_fn_tutup, outputs=info_panel, api_name="info_tutup")

    return demo


demo = build_ui()


if __name__ == "__main__":
    demo.launch(theme=_build_theme(), css=_APP_CSS)


