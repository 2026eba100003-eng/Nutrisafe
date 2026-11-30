# NutriSafe AI — Accessible Diet Tracker & Pill Label Reader

NutriSafe AI combines daily nutrition tracking with an AI-powered medicine and food label scanner to prevent dangerous **food–drug interactions** and assist elderly or low-vision users with spoken medication instructions.

## Key Features
- **Dual Medicine & Nutrition Label Scanner:** Uses **Gemini 2.5 Flash** multimodal structured outputs to extract medicine names, dosages, expiry dates, and dietary warnings from camera captures or uploaded images.
- **Real-Time Food–Drug Interaction Engine:** Cross-checks active medications against logged daily meals (e.g., flagging dairy + Ciprofloxacin or spinach + Warfarin).
- **WCAG 2.2 Accessibility & Voice Readout:** Features screen-reader ARIA live regions (`role="status"`, `aria-live="polite"`), descriptive `help=` tooltips on every interactive control, high-contrast focus outlines, and automatic Text-to-Speech (`gTTS`) audio summaries in English and Hindi.
- **Security by Design:** Zero hardcoded credentials (`st.secrets` / `GEMINI_API_KEY`), HTML/control-character input sanitization, and strict image payload validation.

## Quickstart
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
# Nutrisafe
AI-powered diet and medication safety assistant that scans pill strips and nutrition labels, detects food–drug interactions, and reads instructions aloud for elderly and low-vision users.
