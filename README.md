# 🏥 Hospital-Agnostic Clinical NLP
### Multi-Hospital Domain Adaptation using Twin Adapters, GRL & Patient Matchmaker

Welcome! This project explores how to make clinical AI models work reliably across **different hospitals**, even when those hospitals write medical notes in completely different styles, formats, and acronyms.

---

## 🤔 What Problem Are We Solving? (The "Domain Shift" Issue)
Imagine training an AI model on medical records from **Hospital A**. It becomes great at predicting patient outcomes there. Now, you deploy that exact same model at **Hospital B** or **Hospital C**—and suddenly, its accuracy drops. 

**Why?** Because every hospital has its own "writing style":
* **Hospital A** might write: `[HOSPITAL A] | RECORD SUMMARY: Patient lab tests: ...`
* **Hospital B** might write: `**HOSPITAL B** -> Patient Record: ...`
* **Hospital C** might write everything in `ALL CAPS` with different abbreviations.

A standard AI model accidentally memorizes *how* a hospital formats its notes instead of focusing purely on the *medical facts*. When the formatting changes, the model gets confused. This is called **Domain Shift**.

---

## 💡 How Does Our Solution Work?
To fix this, we build an architecture on top of Google's `flan-t5-small` that forces the AI to **separate medical knowledge from hospital writing style**:

1. **Twin Adapters (Splitting the Brain):**
   * **🩺 Medical Adapter:** Focuses *only* on clinical facts and patient health.
   * **✍️ Style Adapter:** Absorbs all the hospital-specific formatting and quirks.
2. **Cosine Orthogonality Loss (Keeping Them Separate):**
   * A mathematical rule that pushes the Medical Adapter and Style Adapter to learn completely independent, non-overlapping features.
3. **Style-Sponge & Style-Police (Adversarial Training):**
   * **Style-Sponge:** Trains the Style Adapter to actively capture which hospital a note came from.
   * **Style-Police + Gradient Reversal Layer (GRL):** Acts like a strict filter on the Medical Adapter. If the Style-Police can still guess the hospital from the medical features, the GRL reverses the learning signal to scrub those style clues out!
4. **Patient Matchmaker (Cross-Hospital Alignment):**
   * Looks at patients with similar clinical conditions across different hospitals and pulls their internal AI representations closer together so the model treats them consistently.

---

## 🗂️ Notebook Walkthrough (`hospital-agnostic.ipynb`)

| Phase | What Happens in the Code | Key Tools Used |
| :--- | :--- | :--- |
| **Phase 1: Data & Baseline** | Loads the `MIMIC_IV_lab_tests` dataset and simulates 3 distinct hospital styles: **Hospital A** (70% source data), **Hospital B** (15% unseen), and **Hospital C** (15% unseen). | `datasets`, `pandas`, `AutoTokenizer` |
| **Phase 2: Twin Adapters** | Builds the custom `TwinAdapterModel` with dual projection streams, Cosine Orthogonality Loss, and the Style-Sponge classifier. | `PyTorch`, `flan-t5-small` |
| **Phase 3: GRL & Matchmaker** | Implements the custom `GradientReversalLayer` (Style-Police) and the `Patient
