"""
uajy_chatbot_app.py  –  Aplikasi Streamlit untuk Chatbot Informasi UAJY
Menguji model Qwen2.5-0.5B-Instruct yang sudah di-fine-tune dengan adapter LoRA.

Cara menjalankan:
    streamlit run uajy_chatbot_app.py

Persyaratan:
    pip install streamlit transformers peft torch accelerate
"""

import json
import time
from pathlib import Path

import streamlit as st
import torch

# ──────────────────────────────────────────────────────────────────────────────
# Konfigurasi halaman
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chatbot Informasi UAJY",
    page_icon="🎓",
    layout="centered",
)

# ──────────────────────────────────────────────────────────────────────────────
# Konstanta
# ──────────────────────────────────────────────────────────────────────────────
BASE_MODEL_ID   = "Qwen/Qwen2.5-0.5B-Instruct"
APP_DIR         = Path(__file__).resolve().parent
ADAPTER_DIR     = APP_DIR / "final_adapter"          # folder adapter lokal hasil fine-tuning
ADAPTER_LABEL   = ADAPTER_DIR.name
DEFAULT_SYSTEM  = (
    "Kamu adalah asisten informasi Universitas Atma Jaya Yogyakarta (UAJY). "
    "Jawab dengan ramah, jelas, ringkas, dan jangan mengarang informasi yang tidak pasti."
)
SUGGESTED_QS = [
    "Apa itu UAJY?",
    "Fakultas apa saja yang ada di UAJY?",
    "Saya tertarik Informatika, informasi apa yang perlu saya tahu?",
    "Bagaimana cara mendaftar masuk UAJY?",
    "Apakah UAJY memiliki program beasiswa?",
]

# ──────────────────────────────────────────────────────────────────────────────
# Muat model (cached agar tidak di-load ulang tiap interaksi)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Memuat model, harap tunggu …")
def load_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"trust_remote_code": True}
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **model_kwargs)

    # Muat adapter LoRA jika tersedia
    if ADAPTER_DIR.is_dir():
        model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        adapter_loaded = True
    else:
        model = base_model
        adapter_loaded = False

    model.eval()
    return model, tokenizer, adapter_loaded


# ──────────────────────────────────────────────────────────────────────────────
# Fungsi chat
# ──────────────────────────────────────────────────────────────────────────────
def build_prompt(tokenizer, user_question: str, history: list[dict], system: str) -> str:
    """Bangun prompt chat lengkap dari riwayat percakapan."""
    messages = [{"role": "system", "content": system}]
    for turn in history:
        messages.append({"role": "user",      "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": user_question})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        # Fallback manual template
        chunks = []
        for m in messages:
            chunks.append(f"<|{m['role']}|>\n{m['content'].strip()}")
        chunks.append("<|assistant|>\n")
        return "\n\n".join(chunks)


def generate_reply(
    model, tokenizer, prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.3,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ──────────────────────────────────────────────────────────────────────────────
# UI Streamlit
# ──────────────────────────────────────────────────────────────────────────────
st.title("🎓 Chatbot Informasi UAJY")
st.caption("Powered by Qwen2.5-0.5B-Instruct + LoRA Fine-tuning")

# ── Sidebar: pengaturan & info model ──────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pengaturan")
    max_tokens   = st.slider("Maks. token jawaban", 64, 512, 200, step=32)
    temperature  = st.slider("Temperature (kreativitas)", 0.0, 1.0, 0.3, step=0.05)
    system_prompt = st.text_area("System prompt", value=DEFAULT_SYSTEM, height=120)

    st.divider()
    st.header("💡 Pertanyaan Contoh")
    for q in SUGGESTED_QS:
        if st.button(q, use_container_width=True):
            st.session_state["pending_question"] = q

    st.divider()
    st.header("ℹ️ Info Model")
    st.markdown(f"**Base:** `{BASE_MODEL_ID}`")
    st.markdown(f"**Adapter:** `{ADAPTER_LABEL}`")
    st.markdown("**LoRA rank:** 8 · **alpha:** 16")
    st.markdown("**Dataset:** UAJY domain Q&A")

    if st.button("🗑️ Hapus riwayat percakapan"):
        st.session_state["history"] = []
        st.rerun()

# ── Inisialisasi state ─────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []
if "pending_question" not in st.session_state:
    st.session_state["pending_question"] = ""

# ── Muat model ─────────────────────────────────────────────────────────────────
model, tokenizer, adapter_loaded = load_model_and_tokenizer()

if adapter_loaded:
    st.success(f"✅ Adapter LoRA berhasil dimuat dari `{ADAPTER_LABEL}`", icon="🤖")
else:
    st.warning(
        f"⚠️ Folder `{ADAPTER_DIR}` tidak ditemukan. "
        "Menggunakan model dasar tanpa fine-tuning.",
        icon="⚠️",
    )

# ── Tampilkan riwayat percakapan ───────────────────────────────────────────────
for turn in st.session_state["history"]:
    with st.chat_message("user"):
        st.write(turn["user"])
    with st.chat_message("assistant"):
        st.write(turn["assistant"])
        meta = turn.get("meta", {})
        if meta:
            st.caption(
                f"⏱ {meta.get('latency', '?')} dtk | "
                f"🌡 temp={meta.get('temperature', '?')} | "
                f"🔢 maks={meta.get('max_tokens', '?')} token"
            )

# ── Input pengguna ─────────────────────────────────────────────────────────────
pending = st.session_state.pop("pending_question", "") or ""
user_input = st.chat_input(
    "Tulis pertanyaan tentang UAJY …",
) or pending

if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Menghasilkan jawaban …"):
            prompt = build_prompt(
                tokenizer, user_input,
                st.session_state["history"],
                system_prompt,
            )
            t0 = time.time()
            reply = generate_reply(
                model, tokenizer, prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
            )
            latency = round(time.time() - t0, 2)

        st.write(reply)
        st.caption(
            f"⏱ {latency} dtk | 🌡 temp={temperature} | 🔢 maks={max_tokens} token"
        )

    st.session_state["history"].append({
        "user": user_input,
        "assistant": reply,
        "meta": {"latency": latency, "temperature": temperature, "max_tokens": max_tokens},
    })

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ **Catatan:** Model ini berukuran kecil dan dapat menghasilkan informasi "
    "yang tidak akurat (halusinasi). Verifikasi informasi penting ke sumber resmi UAJY."
)
