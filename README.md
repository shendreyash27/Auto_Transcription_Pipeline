# Autonomous Multi-Course AI Transcription & Metadata Pipeline

## 📌 The Problem & Operational Bottleneck
At Team Bhishma IKS, the academic content library scales rapidly with massive course catalogs. Managing this growth introduced a severe operational bottleneck:
1. **Time-Intensive Manual Review:** Each lecture is approximately 1 hour long. Previously, a team member had to manually sit and watch the entire 60-minute video just to extract core themes and key points.
2. **Inconsistent Metadata:** After the manual review, the extracted points were manually fed into Generative AI tools via a web interface to brainstorm titles. This multi-step process was fragmented, prone to human error, and completely unscalable.
3. **The Bottleneck:** Processing a single course took days of active human labor, creating a massive delay between video production and final course launch on the platform.

## 💡 The Solution
This end-to-end Python AI pipeline was engineered to completely eliminate the manual review phase. By orchestrating a local Automatic Speech-to-Text (STT) model with cloud-based LLM APIs, the system ingests multi-gigabyte raw audio folders, builds precision bilingual transcripts, and synthesizes structured course metadata entirely overnight—**reducing manual processing time by over 90%**.

---

## 🛠️ Technical Architecture
*   **Local STT Inference:** Deploys `faster-whisper` (large-v3) natively with CUDA acceleration.
*   **LLM Metadata Extraction:** Integrates the Google Gemini API (`gemini-2.5-flash`) via the modern `google-genai` SDK to perform semantic analysis on transcripts, generating formatted academic titles, module justifications, and concise course descriptions.

## 🚀 Key Features
*   **Smart API Rotation Pool:** Features an array-based API key rotation system. If a temporary token hits its daily token quota, the script instantly drops the exhausted key, initializes a new office spare account, and continues processing without interrupting the queue.
*   **Robust Fault Tolerance:** Built-in exponential cooldown gates gracefully absorb network hiccups, `429 Rate Limits`, and `503 Server Overloads`.
*   **VRAM Stabilization:** Integrates strict automated memory garbage collection (`gc.collect()`) hooks to keep the GPU cold during heavy back-to-back runs.
*   **Automated System Cooldown:** Implements an OS-level execution hook to automatically initiate a safe hardware shutdown sequence 60 seconds after the final course queue is completed.

---

## 💻 Hardware Requirements (Local Execution)
Because this pipeline runs speech-to-text inference **locally** to protect data privacy and save processing costs, it requires a heavy-duty machine. If you wish to clone and run this repository, ensure your system meets or exceeds the following specifications:

*   **GPU:** Dedicated Nvidia GPU with a minimum of **8GB VRAM** (Optimized on an **RTX 4060 Ti**).
*   **Compute Toolkit:** Nvidia CUDA Toolkit installed and configured to allow Python to leverage GPU acceleration (CUDA Toolkit 12.1)
*   **Execution Precision:** The script is hardcoded to run on `compute_type="float16"`. Attempting to run this on a standard CPU or an integrated graphics card will result in severe memory overflows or extremely slow execution speeds.