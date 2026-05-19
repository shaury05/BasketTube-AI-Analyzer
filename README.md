# 🏀 BasketTube - AI Game Analyzer

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-yellow.svg)](https://ultralytics.com/)
[![Ollama](https://img.shields.io/badge/Local_AI-Ollama-black.svg)](https://ollama.com/)

## 🎥 Project Demo
**[Watch the Full System Walkthrough Video Here](https://drive.google.com/file/d/1XscsxtL52vuDRH4G9kfzK52nm5TPetUG/view?usp=sharing)**

## Overview
BasketTube is a multi-modal AI pipeline designed to extract and verify player actions from basketball broadcast footage using a combination of Natural Language Processing (NLP) and Vision-Language Models (VLMs). 

To ensure data privacy and zero API costs, the entire architecture is engineered to run **100% locally** using open-source models, successfully bridging the gap between spoken commentary analysis and physical spatial verification.

---

## 🧠 System Architecture

### Task 1: Commentary-Based QA System (NLP RAG)
Because the source broadcast lacked closed captions, the system uses **OpenAI Whisper** to locally transcribe the audio into a timestamped JSON dataset. 
* **Vector Retrieval:** The transcript is chunked (with overlap to prevent context shearing) and embedded using **ChromaDB**.
* **Inference:** **Llama 3** (via Ollama) acts as the local inference engine, retrieving exact timestamps and generating highly accurate, hallucination-free summaries of player performance based strictly on spoken commentary.

### Task 2: Video-Based Action Verification (Multimodal RAG Fusion)
Processing full-length sports broadcasts is computationally expensive. **OpenCV** is utilized to chunk the game into targeted 10-second candidate plays.
* **Spatial Cropping:** **YOLOv8** isolates the active human actors, dynamically cropping the frame to eliminate background crowd noise.
* **Commentary-Guided Vision:** To overcome the poor Optical Character Recognition (OCR) of zero-shot VLMs on blurry, fast-moving jerseys, the system injects the time-synced audio transcript from Task 1 directly into the **LLaVA** prompt alongside the YOLO-cropped image. This Multimodal RAG approach grounds the VLM in the narrative context, allowing it to accurately identify players and verify actions.

---

## 🔬 Engineering Evolution & A/B Testing
To achieve the final robust pipeline, three distinct architectures were tested to identify and overcome the limitations of zero-shot models in high-speed sports environments:

1. **Experiment 1 (Pure Spatial ID):** Attempted to use YOLO cropping + LLaVA for zero-shot OCR reading of jersey numbers. **Result:** Failed. LLaVA exhibited "Modality Collapse," hallucinating jersey numbers based on semantic training rather than actual optical recognition.
2. **Experiment 2 (Physics Trajectory):** Attempted to track the basketball across frames to calculate vertical velocity ($\Delta y$) to mathematically differentiate a shot from a pass. **Result:** Failed. YOLOv8n struggled to maintain consistent confidence scores on the small, fast-moving, blurry object, breaking the tracking trajectories.
3. **Experiment 3 (Multimodal RAG Fusion):** Injected the 10-second contextual commentary from the audio transcript into the VLM prompt alongside the cropped frame. **Result:** Success. By informing the model *who* the commentators were focused on, the VLM's attention successfully narrowed to verifying the *action* rather than guessing the actor.

---

## ⚙️ Setup & Execution Instructions

### 1. Clone the repository
```bash
git clone [https://github.com/shaury05/Spring2026-Assignments.git](https://github.com/shaury05/Spring2026-Assignments.git)
cd BasketTube-Project
```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install ultralytics opencv-python supervision yt-dlp langchain-community langchain-    openai langchain-ollama
   ```

3. **Install Local AI Models (Ollama):**
   Ensure [Ollama](https://ollama.com) is installed on your machine, then pull the necessary models for local inference:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3
   ollama pull llava
   ```

4. **Execution:**
   * **Task 1:** Open `notebooks/task1.ipynb` and run all cells to download the audio, transcribe it via Whisper, build the ChromaDB vector store, and execute the RAG chat assistant.
   * **Task 2:** Open `notebooks/task2.ipynb` and run all cells to chunk the video via OpenCV, detect actors via YOLOv8, and perform Multimodal RAG action classification using LLaVA and the Task 1 transcript.


📄 **Documentation:**
See `Shaury_CV_Report.pdf` for a detailed analysis of the methodology, modality comparisons, and future system improvements (such as integrating DeepSORT/ByteTrack for consistent temporal ID assignment).
