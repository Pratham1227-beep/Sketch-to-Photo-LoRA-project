# Forensic Sketch-to-Photo Retrieval (Asymmetric Sketch-Only LoRA)

This repository contains the implementation of a cross-style police sketch-to-mugshot matching system. It is built upon a strictly frozen `EdgeFace-Base` RGB gallery encoder using Asymmetric Sketch-Only LoRA adapters, designed to eliminate catastrophic forgetting in the original RGB embedding space.

## Key Features

- **Zero-Forgetting Architecture:** Utilizes a frozen `EdgeFace-Base` model for RGB photos, training only a lightweight LoRA adapter (r=16) on the sketch modality. This ensures 0.00% drift on standard RGB verification tasks (e.g., LFW) and requires zero gallery re-indexing.
- **Cross-Style Generalization:** Achieves robust retrieval on unseen artist styles (e.g., FS2K Style 2) via elastic Thin-Plate Spline (TPS) exaggeration augmentation and hard-negative mining against 5,000+ LFW distractors.
- **xSSAB Forensic Explainability:** Provides zero-retraining similarity heatmaps. Visualizes matching facial geometry (Green) and contradicting regions (Pink), verified quantitatively via causal patch-deletion faithfulness curves.
- **Soft-Biometric Re-Ranking:** Incorporates lightweight eyewitness attribute filtering (Gender, Hair Color, Smile, Earring) to boost retrieval accuracy.
- **Open-Set Rejection & Live Web Discovery:** Identifies unknown suspects using a calibrated rejection threshold and falls back to a VLM (`Qwen2.5-VL-7B-Instruct`) for live web candidate discovery (Wikipedia/DDGS) mapped directly into the biometric space.
- **Interactive Gradio App:** An end-to-end interface for uploading sketches, setting attributes, viewing xSSAB evidence panels, and performing zero-retraining suspect enrollment.

## Repository Structure

- `Sketch_to_Photo_LoRA_HFR.ipynb`: End-to-end A100 training, 5-row ablation study, and open-set evaluation notebook.
- `app.py`: Standalone Gradio forensic demo application.
- `weights/best_sketch_lora/`: Trained Sketch-Only LoRA adapter weights (~2-5 MB).
- `weights/attr_heads.pt`: Lightweight linear probes for soft-biometric attributes.
- `figures/`: CMC/OSCR performance curves, xSSAB visual panels, and causal faithfulness plots.
- `reports/`: Automated PDF experiment report generated during training.

## Quick Start (Gradio Demo)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   python app.py
   ```
3. Open the provided local/share link in your browser to interact with the Forensic Sketch Retrieval system.

## Performance Summary

Evaluated on **Unseen FS2K Style 2 + 5,000 LFW Distractors**:
- **Rank-1 Identification:** 56.52% (up to 63.04% before open-set thresholds)
- **Open-Set Verification (EER):** 4.60% - 6.15%
- **RGB Catastrophic Forgetting:** 0.00% Drift (Frozen Encoder)

## Ethics & Licensing Notice
This project uses `EdgeFace-Base` (CC BY-NC-SA 4.0), the FS2K dataset, and LFW strictly for academic research and educational prototyping. Any real-world law enforcement or forensic deployment requires formal demographic bias auditing, ethical review, and regulatory validation.
