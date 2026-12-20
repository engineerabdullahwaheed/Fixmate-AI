import base64
import html
import mimetypes
import tempfile
from datetime import datetime
from pathlib import Path

import faiss
import fitz
import numpy as np
import streamlit as st
from groq import Groq
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from sentence_transformers import SentenceTransformer


st.set_page_config(page_title="FixMate AI", page_icon="🛠️", layout="wide")

MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"

SAMPLE_MANUAL = """
Centrifugal pump vibration troubleshooting:
Before any inspection, stop the pump, isolate all energy sources,
follow site lockout/tagout procedures, and have a qualified person
verify zero energy.

High vibration may be associated with misalignment, imbalance,
loose mounting, bearing wear, or hydraulic problems. These are possible
causes and must be confirmed by qualified personnel.

Record operating conditions, visible alarms, unusual sounds, and
vibration readings from a safe location. Compare readings only with
limits specified by the pump manufacturer or site procedures.

Do not open, touch, adjust, or repair the pump while running or energized.
Consult the machine manual and qualified maintenance staff.
"""


@st.cache_resource
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def get_client():
    key = st.secrets.get("GROQ_API_KEY", "")
    if not key:
        st.error("Add GROQ_API_KEY in the app's Streamlit secrets before using FixMate.")
        st.stop()
    return Groq(api_key=key)


client = get_client()


def split_chunks(text, size=1200, overlap=200):
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def manual_contents(uploaded_file):
    if uploaded_file is None:
        return split_chunks(SAMPLE_MANUAL), "Built-in sample pump manual"
    data = uploaded_file.getvalue()
    with fitz.open(stream=data, filetype="pdf") as pdf:
        text = "\n".join(page.get_text("text") for page in pdf)
    if not text.strip():
        raise ValueError("No selectable text found. This PDF may be scanned.")
    return split_chunks(text), uploaded_file.name


def manual_query(question, uploaded_file):
    chunks, source = manual_contents(uploaded_file)
    embedder = get_embedding_model()
    vectors = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    q = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    _, ids = index.search(q, k=min(3, len(chunks)))
    context = "\n\n".join(chunks[i] for i in ids[0] if i >= 0)
    result = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=350,
        messages=[
            {"role": "system", "content": "Answer only from the supplied manual passages. If not covered, say so. Do not invent procedures, limits, or intervals."},
            {"role": "user", "content": f"Manual passages:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return source, result.choices[0].message.content or "No answer returned."


def ask_troubleshooting(category, history, message):
    msgs = [{"role": "system", "content": (
        "You are FixMate AI, an engineering information assistant. Give general information only; do not claim a certain diagnosis. Never tell users to touch, open, adjust, repair, restart, or service equipment. Suggest observations only from a safe distance. For smoke, fire, unusual heat, or leaks, tell users to keep clear, follow site emergency procedures, and contact qualified staff. Use plain language under 100 words."
    )}]
    msgs.extend(history[-12:])
    msgs.append({"role": "user", "content": f"Machine category: {category}\nMessage: {message}"})
    result = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0, max_tokens=250)
    answer = result.choices[0].message.content or "No answer returned."
    history.extend([{"role": "user", "content": message}, {"role": "assistant", "content": answer}])
    return history


def image_assist(image_file, question):
    if image_file is None:
        raise ValueError("Upload an image first.")
    data = image_file.getvalue()
    mime = image_file.type or mimetypes.guess_type(image_file.name)[0] or "image/jpeg"
    encoded = base64.b64encode(data).decode("utf-8")
    result = client.chat.completions.create(
        model=VISION_MODEL,
        temperature=0,
        max_tokens=300,
        messages=[
            {"role": "system", "content": "Describe only visible details. Do not diagnose a fault or say equipment is safe. Do not instruct touching, opening, adjusting, repairing, or operating it."},
            {"role": "user", "content": [
                {"type": "text", "text": question or "Describe visible equipment details and indicators."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            ]},
        ],
    )
    return (result.choices[0].message.content or "No answer returned.") + "\n\nVisual observations only: a photo cannot confirm a fault or determine whether equipment is safe."


def build_report(machine, category, symptom, observations, actions, ai_text):
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    out.close()
    styles = getSampleStyleSheet()
    def p(text):
        value = text.strip() if text else "None recorded"
        return Paragraph(html.escape(value).replace("\n", "<br/>"), styles["BodyText"])
    story = [Paragraph("FixMate AI — Maintenance Report", styles["Title"]),
             Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["BodyText"]), Spacer(1, 10)]
    for title, value in [("Machine", machine), ("Category", category), ("Reported symptom", symptom),
                         ("Observations", observations), ("Actions taken", actions),
                         ("FixMate response — unverified guidance", ai_text)]:
        story.extend([Paragraph(title, styles["Heading2"]), p(value)])
    story.extend([Spacer(1, 10), Paragraph("This report is not a confirmed diagnosis or work authorization. Follow the exact manufacturer manual and site procedures.", styles["BodyText"])])
    SimpleDocTemplate(out.name, pagesize=letter, rightMargin=.7*inch, leftMargin=.7*inch).build(story)
    return Path(out.name).read_bytes()


st.title("🛠️ FixMate AI")
st.subheader("Universal Engineering & Industrial Maintenance Assistant")
st.info("AI outputs are informational. Follow the exact machine manual and site procedures; outputs do not confirm a diagnosis or authorize maintenance.")

tabs = st.tabs(["Troubleshooting", "Manual Q&A", "Image Assistance", "Maintenance Review", "PDF Report"])

with tabs[0]:
    category = st.selectbox("Machine category", ["Pumps", "Electric motors", "Compressors", "Generators", "Workshop machines", "Other"])
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.write(item["content"])
    prompt = st.chat_input("Describe the problem or add information")
    if prompt:
        try:
            st.session_state.chat_history = ask_troubleshooting(category, st.session_state.chat_history, prompt)
            st.rerun()
        except Exception as e:
            st.error(f"Troubleshooting request failed: {e}")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

with tabs[1]:
    pdf = st.file_uploader("Optional text-based machine manual PDF", type=["pdf"])
    question = st.text_input("Question about the manual")
    if st.button("Ask the manual"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                source, answer = manual_query(question, pdf)
                st.caption(f"Source: {source}")
                st.write(answer)
            except Exception as e:
                st.error(f"Manual search failed: {e}")

with tabs[2]:
    photo = st.file_uploader("Equipment photo (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    image_question = st.text_input("What would you like to know?", value="Describe visible equipment details and indicators.")
    if photo:
        st.image(photo, caption="Uploaded equipment image", use_container_width=True)
    if st.button("Describe visible details"):
        try:
            st.write(image_assist(photo, image_question))
        except Exception as e:
            st.error(f"Image request failed: {e}")

with tabs[3]:
    category = st.selectbox("Review machine category", ["Pumps", "Electric motors", "Compressors", "Generators", "Workshop machines", "Other"])
    usage = st.selectbox("Usage pattern", ["Occasional use", "Normal daily use", "Heavy or continuous use", "Not sure"])
    if st.button("Create review guide"):
        st.write(f"""**Preventive Maintenance Review Guide**\n\nMachine category: {category}  \nUsage: {usage}\n\n**Verify in the exact machine manual**\n- What preventive tasks and intervals apply to this model and usage?\n- What safety steps, qualifications, and tools does the manual specify?\n- What site or local requirements also apply?\n\n**Records to keep**\n- Machine identifier and manual revision\n- Usage information, if required\n- Authorized maintenance history and reported faults\n\nThis is a review aid, not a work instruction. Follow the exact manual and site procedures.""")

with tabs[4]:
    machine = st.text_input("Machine name or identifier")
    category = st.selectbox("Report category", ["Pumps", "Electric motors", "Compressors", "Generators", "Workshop machines", "Other"])
    symptom = st.text_area("Reported symptom")
    observations = st.text_area("Observations")
    actions = st.text_area("Actions already taken")
    ai_text = st.text_area("FixMate response to include (unverified guidance)")
    if st.button("Create PDF report"):
        if not machine.strip() or not symptom.strip():
            st.warning("Enter the machine name and reported symptom.")
        else:
            try:
                st.download_button("Download PDF report", build_report(machine, category, symptom, observations, actions, ai_text), file_name="fixmate_maintenance_report.pdf", mime="application/pdf")
            except Exception as e:
                st.error(f"Could not create the report: {e}")
