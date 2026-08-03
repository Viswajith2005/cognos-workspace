<div align="center">

# ⚡ COGNOS INTEL ENGINE
### Next-Gen Autonomous Multimodal Agentic RAG System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA-NIM_Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com)
[![Supabase](https://img.shields.io/badge/Supabase-Cloud_Storage-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6600?style=for-the-badge&logo=chroma&logoColor=white)](https://docs.trychroma.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

*An enterprise-grade, multi-agent RAG ecosystem powered by NVIDIA NIMs, DeepSeek R1 reasoning, Gemini 2.0 Flash context window, and self-critique verification loops for zero-hallucination document intelligence.*

[Architecture](#-system-architecture) • [Features](#-key-capabilities) • [Installation](#-getting-started) • [Configuration](#-environment-variables) • [Deployment](#-deployment)

---
</div>

## 🌌 Overview

**Cognos Intel Engine** is an advanced autonomous RAG (Retrieval-Augmented Generation) system built for deep document intelligence, real-time audio transcriptions, visual reasoning, and self-correcting synthesis.

By combining **NVIDIA NIM Microservices** (Embedding, Vision, STT, TTS) with a distributed LLM intelligence network (DeepSeek R1, Llama 3.3 70B, Gemini 2.0 Flash), Cognos routes every query through a dynamic, multi-agent critique loop to ensure verified, high-precision answers.

---

## 🔥 Key Capabilities

### 🧠 Autonomous Multi-Agent Swarm
* **Query Router**: Classifies incoming prompts into `direct_answer`, `rag_query`, `vision_query`, or `complex_reasoning` for optimal execution.
* **Self-Critique Engine**: Evaluates preliminary answers against source context, automatically identifying missing details or hallucinations and executing refine loops.
* **Context Ingestion Engine**: Powered by Gemini 2.0 Flash for ultra-large document synthesis and fast semantic extraction.

### ⚡ NVIDIA NIM Microservices Acceleration
* **NVIDIA NV-EmbedCode-7b & NV-EmbedQA-v5**: 4096-dim high-density vector embeddings for code and document RAG.
* **NVIDIA Nemotron 12B VL**: High-resolution image analysis, chart reading, and visual Q&A.
* **NVIDIA Parakeet ASR**: Lightning-fast speech-to-text transcription in multilingual and traditional Chinese models.
* **NVIDIA Magpie TTS**: Neural text-to-speech voice synthesis for streaming spoken responses.

### 💾 Hybrid Storage & Vector Engine
* **Local High-Performance Vector DB**: Persistent ChromaDB instance for sub-millisecond retrieval.
* **Cloud Vault Sync**: Automated bidirectional synchronization with **Supabase Storage** for cloud-backed persistence across deployments.
* **Multi-Vault Architecture**: Isolated document workspaces (default, custom vaults) with real-time file management.

### 🎨 Cyberpunk Glassmorphic UI & REST API
* Modern interactive web frontends for multi-workspace document management, voice input/output, and live chat.
* Full-featured **FastAPI** backend with asynchronous endpoints, streaming response support, and CORS management.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Client ["🖥️ User Interfaces"]
        UI["Glassmorphic Web Interface"]
        API_REQ["REST API Clients"]
    end

    subgraph Router ["🚦 Dynamic Intelligence Router"]
        ROUTE["Query Router"]
    end

    subgraph NIM ["⚡ NVIDIA NIM Microservices"]
        EMBED["NV-EmbedCode-7b / NV-EmbedQA (4096-dim)"]
        VISION["Nemotron-12b Vision-Language"]
        STT["Parakeet Speech-to-Text"]
        TTS["Magpie Neural Text-to-Speech"]
    end

    subgraph Agents ["🧠 Autonomous Agent Swarm"]
        INGEST["Ingestion Agent (Gemini 2.0)"]
        REASON["Reasoning Agent (Llama 3.3 70B)"]
        CRITIC["Self-Critique Loop (DeepSeek R1)"]
    end

    subgraph Storage ["💾 Hybrid Storage Tier"]
        CHROMA[("ChromaDB Vector Store")]
        SUPABASE[("Supabase Cloud Storage")]
    end

    UI --> STT
    UI --> ROUTE
    API_REQ --> ROUTE

    ROUTE -->|Vector Search| EMBED
    ROUTE -->|Multimodal Q&A| VISION
    ROUTE -->|Document Query| Agents

    EMBED --> CHROMA
    Agents <--> CHROMA
    CHROMA <--> SUPABASE

    CRITIC -->|Refine & Synthesize| UI
    UI <--|Neural Speech| TTS
```

---

## 🚦 Execution Pipeline

```
  ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
  │  User Query     │ ──> │ Intelligence    │ ──> │ Vector Retrieval│
  │  (Text / Audio) │     │ Router          │     │ (ChromaDB + NV) │
  └─────────────────┘     └─────────────────┘     └─────────────────┘
                                                           │
  ┌─────────────────┐     ┌─────────────────┐              ▼
  │ Final Output    │ <── │ Self-Critique   │ <── ┌─────────────────┐
  │ + Audio Speech  │     │ Refinement Loop │     │ LLM Synthesis   │
  └─────────────────┘     └─────────────────┘     └─────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites

* **Python**: `3.10` or higher
* **Git**: Installed on system
* **NVIDIA NIM API Key**: Obtainable from [build.nvidia.com](https://build.nvidia.com)
* **Supabase Project**: Active Supabase instance for cloud vault sync

### Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Viswajith2005/cognos-workspace.git
   cd cognos-workspace
   ```

2. **Create and Activate Virtual Environment**:
   ```bash
   # Windows
   python -m venv venv312
   venv312\Scripts\activate

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## ⚙️ Environment Variables

Create a `.env` file in the root directory:

```env
# --- Base LLM APIs ---
OPENROUTER_API_KEY=your_openrouter_key
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key

# --- Model Selection Matrix ---
MODEL_LOGIC=meta-llama/llama-3.3-70b-instruct:free
MODEL_ANALYST=meta-llama/llama-3.3-70b-instruct:free
MODEL_CONTEXT=google/gemini-2.0-flash-exp:free
MODEL_CRITIC=deepseek/deepseek-r1:free

# --- Directories ---
CHROMA_PERSIST_DIR=./data/chroma
UPLOAD_DIR=./data/uploads

# --- NVIDIA NIM Microservices ---
NVIDIA_STT_KEY_MULTILINGUAL=your_nvidia_stt_key
NVIDIA_STT_KEY_ZH_TW=your_nvidia_stt_zh_key
NVIDIA_VISION_KEY=your_nvidia_vision_key
NVIDIA_TTS_KEY=your_nvidia_tts_key
NVIDIA_EMBED_KEY=your_nvidia_embed_key
NVIDIA_EMBEDCODE_KEY=your_nvidia_embedcode_key

# --- Cloud Database (Supabase) ---
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your_supabase_anon_or_service_key
```

---

## 💻 Running the Application

### Launch Local Server
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```
Access the interactive web UI at: **`http://localhost:8000`**

### Windows One-Click Launcher
```cmd
run_app.bat
```

---

## ☁️ Deployment

### Deploying on Render

This repository includes a pre-configured `render.yaml` blueprint.

1. Connect your repository to **Render.com**.
2. Deploy as a **Web Service**.
3. Set the environment variables in the Render Dashboard under **Environment Settings**:
   * `SUPABASE_URL`
   * `SUPABASE_KEY`
   * `NVIDIA_STT_KEY_MULTILINGUAL`
   * `NVIDIA_VISION_KEY`
   * `NVIDIA_TTS_KEY`
   * `NVIDIA_EMBED_KEY`
   * `NVIDIA_EMBEDCODE_KEY`

---

## 📡 API Reference Overview

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/query` | `POST` | Process text RAG query through agentic loop |
| `/upload` | `POST` | Ingest documents into selected vault |
| `/workspaces` | `GET` | Retrieve list of active local & cloud vaults |
| `/stt` | `POST` | Transcribe speech audio via NVIDIA Parakeet |
| `/tts` | `POST` | Synthesize voice response via NVIDIA Magpie |
| `/vision` | `POST` | Multimodal analysis using NVIDIA Nemotron 12B |

---

## 🛡️ License

Distributed under the **MIT License**. See `LICENSE` for details.

---

<div align="center">
  <sub>Built with ❤️ by <b>Viswajith</b> using NVIDIA NIMs, DeepSeek, Gemini, and FastAPI.</sub>
</div>
