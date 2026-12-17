import hashlib
import json
import random
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import fitz  # pymupdf
import numpy as np
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types

DB_FILE = "quiz.db"
QUESTIONS_PER_UNIT = 10
GENERATE_PER_UNIT = 12   # ஒருமுறை உருவாக்கும் கேள்விகள்
MODEL = "gemini-3.5-flash"
MAX_CHARS_PER_UNIT = 40000

st.set_page_config(page_title="Book Quiz", page_icon="📝", layout="wide")
ss = st.session_state


# ---------------- Database ----------------
def db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS cache (
            book_key TEXT,
            unit TEXT,
            data TEXT,
            PRIMARY KEY (book_key, unit)
        );
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student TEXT,
            book_key TEXT,
            units TEXT,
            correct INTEGER,
            wrong INTEGER,
            total INTEGER,
            taken_at TEXT
        );
        """)


init_db()


# ---------------- PDF helpers ----------------
def book_key_from(pdf_bytes: bytes) -> str:
    return hashlib.md5(pdf_bytes[:200000]).hexdigest()[:12]


def open_pdf(pdf_bytes: bytes):
    return fitz.open(stream=pdf_bytes, filetype="pdf")


@st.cache_data(show_spinner=False)
def find_units(pdf_bytes: bytes):
    doc = open_pdf(pdf_bytes)
    n = doc.page_count
    toc = doc.get_toc()
    starts = []
    if toc:
        top = [t for t in toc if t[0] == 1] or toc
        for _, title, page in top:
            starts.append((title.strip(), max(page - 1, 0)))
    else:
        pattern = re.compile(
            r"^\s*(unit|chapter|lesson|பாடம்|இயல்)\s*[-:]?\s*\d+",
            re.IGNORECASE,
        )
        for i in range(n):
            lines = doc[i].get_text().strip().splitlines()[:4]
            for ln in lines:
                if pattern.match(ln):
                    starts.append((ln.strip()[:60], i))
                    break
    units = []
    for idx, (title, p) in enumerate(starts):
        end = starts[idx + 1][1] - 1 if idx + 1 < len(starts) else n - 1
        if end >= p:
            units.append((title, p, end))
    return units


def unit_text(pdf_bytes: bytes, start: int, end: int) -> str:
    doc = open_pdf(pdf_bytes)
    parts = [doc[i].get_text() for i in range(start, end + 1)]
    return "\n".join(parts)[:MAX_CHARS_PER_UNIT]


def download_pdf(url: str) -> bytes:
    r = requests.get(url, timeout=60, allow_redirects=True)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("இந்த லிங்க் PDF கோப்பைத் தரவில்லை")
    return r.content


def drive_direct(url: str) -> str:
    m = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
    if "drive.google.com" in url and m:
        return f"https://drive.google.com/uc?export=download&id={m.group(1)}"
    return url


def read_qr(image_bytes: bytes) -> str:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    data, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    return data or ""


# ---------------- AI question generation (Gemini) ----------------
def cached_questions(book_key: str, unit_name: str):
    with db() as c:
        row = c.execute(
            "SELECT data FROM cache WHERE book_key=? AND unit=?",
            (book_key, unit_name),
        ).fetchone()
    return json.loads(row["data"]) if row else None


def generate_questions(api_key: str, book_key: str, unit_name: str, text: str):
    """இந்த செயல்பாடு துணை thread-இல் ஓடும், அதனால் st.secrets-ஐ இங்கே வாசிக்காதே."""
    hit = cached_questions(book_key, unit_name)
    if hit:
        return hit

    client = genai.Client(api_key=api_key)
    prompt = (
        f"Below is the text of '{unit_name}' from a textbook.\n"
        f"Write {GENERATE_PER_UNIT} multiple choice questions that test "
        "understanding of this text only. Each has exactly 4 options and one "
        "correct answer. The correct answer must be clearly supported by the "
        "text. Return a JSON list of objects with keys: q, options (list of 4 "
        "strings), answer (the exact text of the correct option). Write in "
        "the same language as the text.\n\n"
        f"TEXT:\n{text}"
    )
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    raw = resp.text.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    questions = json.loads(raw)
    questions = [
        q for q in questions
        if isinstance(q.get("options"), list)
        and len(q["options"]) == 4
        and q.get("answer") in q["options"]
    ]
    with db() as c:
        c.execute(
            "INSERT OR REPLACE INTO cache VALUES (?,?,?)",
            (book_key, unit_name, json.dumps(questions, ensure_ascii=False)),
        )
    return questions


def generate_all(api_key, book_key, pdf_bytes, chosen, unit_map):
    """தேர்ந்தெடுத்த எல்லா யூனிட்களுக்கும் ஒரே நேரத்தில் (parallel) கேட்கும்."""
    jobs = []
    for name in chosen:
        _, s, e = unit_map[name]
        jobs.append((name, unit_text(pdf_bytes, s, e)))
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futures = {
            name: ex.submit(generate_questions, api_key, book_key, name, text)
            for name, text in jobs
        }
        return {name: f.result() for name, f in futures.items()}


# ---------------- Login ----------------
if "student" not in ss:
    st.title("📝 Book Quiz")
    name = st.text_input("உங்கள் பெயர் / Roll No")
    if st.button("Login", type="primary") and name.strip():
        ss.student = name.strip()
        st.rerun()
    st.stop()

st.title("📝 Book Quiz")
st.caption(f"Student: {ss.student}")
tab_quiz, tab_hist = st.tabs(["Quiz", "History"])

# ---------------- Quiz tab ----------------
with tab_quiz:
    # படி 1: புத்தகம்
    if "pdf_bytes" not in ss:
        st.subheader("புத்தகத்தைச் சேர்க்கவும்")
        mode = st.radio("வழி", ["Scan QR", "Upload PDF"], horizontal=True)

        if mode == "Scan QR":
            shot = st.camera_input("QR கோடை கேமராவில் காட்டி படம் எடுக்கவும்")
            manual = st.text_input("அல்லது புத்தக லிங்க்ஐ ஒட்டவும்")
            url = ""
            if shot:
                url = read_qr(shot.getvalue())
                if url:
                    st.success("QR படிக்கப்பட்டது: " + url)
                else:
                    st.error("QR படிக்க முடியவில்லை. மீண்டும் முயற்சிக்கவும்.")
            url = url or manual
            if url and st.button("Load book", type="primary"):
                try:
                    with st.spinner("புத்தகம் டவுன்லோட் ஆகிறது..."):
                        data = download_pdf(drive_direct(url))
                    ss.pdf_bytes = data
                    ss.book_key = book_key_from(data)
                    st.rerun()
                except Exception as e:
                    st.error(f"டவுன்லோட் செய்ய முடியவில்லை: {e}")
        else:
            up = st.file_uploader("PDF கோப்பை ஏற்றவும்", type=["pdf"])
            if up and st.button("Load book", type="primary"):
                data = up.getvalue()
                ss.pdf_bytes = data
                ss.book_key = book_key_from(data)
                st.rerun()
        st.stop()

    units = find_units(ss.pdf_bytes)

    if not units:
        st.error("யூனிட்களைக் கண்டுபிடிக்க முடியவில்லை.")
        if st.button("வேறு புத்தகம்"):
            for k in ["pdf_bytes", "book_key"]:
                ss.pop(k, None)
            st.rerun()
        st.stop()

    unit_map = {u[0]: u for u in units}

    # படி 2: யூனிட் தேர்வு
    if "quiz" not in ss:
        st.subheader("நீங்கள் படித்த யூனிட்களைத் தேர்ந்தெடுக்கவும்")
        chosen = st.multiselect("Units", list(unit_map.keys()))
        c1, c2 = st.columns(2)
        if c1.button("Start Quiz", type="primary", disabled=not chosen):
            try:
                api_key = st.secrets["GEMINI_API_KEY"]  # main thread-இல் வாசிக்கிறோம்
                with st.spinner("கேள்விகள் தயாராகிறது... (முதல் முறை கொஞ்சம் நேரம் ஆகும்)"):
                    results = generate_all(
                        api_key, ss.book_key, ss.pdf_bytes, chosen, unit_map
                    )
                quiz = []
                for name in chosen:
                    qs = results[name]
                    for q in random.sample(qs, min(QUESTIONS_PER_UNIT, len(qs))):
                        opts = q["options"][:]
                        random.shuffle(opts)
                        quiz.append(
                            {"unit": name, "q": q["q"],
                             "options": opts, "answer": q["answer"]}
                        )
                random.shuffle(quiz)
                ss.quiz = quiz
                ss.units = chosen
                ss.submitted = False
                st.rerun()
            except Exception as e:
                st.error(f"கேள்விகளை உருவாக்க முடியவில்லை: {e}")
        if c2.button("வேறு புத்தகம்"):
            for k in ["pdf_bytes", "book_key"]:
                ss.pop(k, None)
            st.rerun()

    # படி 3: கேள்விகள்
    elif not ss.submitted:
        st.subheader("Choose the best answer")
        with st.form("quiz_form"):
            for i, item in enumerate(ss.quiz):
                st.markdown(f"**{i + 1}. {item['q']}**")
                st.radio("Answer", item["options"], index=None,
                         key=f"ans_{i}", label_visibility="collapsed")
                st.divider()
            done = st.form_submit_button("Submit", type="primary")
        if done:
            correct = sum(1 for i, it in enumerate(ss.quiz)
                          if ss.get(f"ans_{i}") == it["answer"])
            total = len(ss.quiz)
            with db() as c:
                c.execute(
                    "INSERT INTO history (student, book_key, units, correct, "
                    "wrong, total, taken_at) VALUES (?,?,?,?,?,?,?)",
                    (ss.student, ss.book_key, ", ".join(ss.units),
                     correct, total - correct, total,
                     datetime.now().strftime("%Y-%m-%d %H:%M")),
                )
            ss.submitted = True
            st.rerun()

    # படி 4: முடிவு - தவறான பதில்கள் பக்கத்தில்
    else:
        quiz = ss.quiz
        total = len(quiz)
        wrong_items = []
        for i, it in enumerate(quiz):
            mine = ss.get(f"ans_{i}")
            if mine != it["answer"]:
                wrong_items.append((i + 1, it, mine))
        correct = total - len(wrong_items)

        m1, m2, m3 = st.columns(3)
        m1.metric("சரி ✅", correct)
        m2.metric("தவறு ❌", len(wrong_items))
        m3.metric("மொத்தம்", total)

        if not wrong_items:
            st.balloons()
            st.success("எல்லா பதிலும் சரி! 🎉")
        else:
            st.subheader("தவறான கேள்விகள்")
            for num, it, mine in wrong_items:
                left, right = st.columns([3, 2])
                with left:
                    st.markdown(f"**{num}. {it['q']}**")
                    st.markdown(f"❌ உங்கள் பதில்: {mine or 'பதில் இல்லை'}")
                with right:
                    st.success(f"✅ சரியான பதில்: {it['answer']}")
                st.divider()

        if st.button("புதிய குவிஸ்"):
            for k in ["quiz", "units", "submitted"]:
                ss.pop(k, None)
            for k in [k for k in ss.keys() if str(k).startswith("ans_")]:
                del ss[k]
            st.rerun()

# ---------------- History tab ----------------
with tab_hist:
    with db() as c:
        rows = c.execute(
            "SELECT taken_at, book_key, units, correct, wrong, total "
            "FROM history WHERE student=? ORDER BY id DESC",
            (ss.student,),
        ).fetchall()
    if rows:
        df = pd.DataFrame(
            [tuple(r) for r in rows],
            columns=["Date", "Book", "Units", "Correct", "Wrong", "Total"],
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.write("இன்னும் எந்த குவிஸும் எடுக்கவில்லை.")
