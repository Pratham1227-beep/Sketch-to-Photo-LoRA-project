# Forensic Sketch-to-Photo Retrieval (Asymmetric Sketch-Only LoRA)

Cross-style police sketch-to-mugshot matching built on a strictly frozen `EdgeFace-Base` RGB gallery encoder with Sketch-Only LoRA adapters, elastic Thin-Plate Spline (TPS) exaggeration augmentation, open-set rejection, and zero-retraining xSSAB forensic explainability heatmaps.

## Repository Structure
- `Sketch_to_Photo_LoRA_HFR.ipynb` — End-to-end A100 training, 5-row ablation, and demo notebook
- `weights/best_sketch_lora/` — Trained Sketch-Only LoRA adapter weights
- `figures/` — CMC/OSCR curves, xSSAB visual panels, and causal deletion faithfulness curve
- `reports/` — Automated experiment PDF report
- `app.py` — Standalone Gradio forensic demo app

> **Research & Ethics Notice:** Uses `EdgeFace-Base` (CC BY-NC-SA 4.0), FS2K, and LFW strictly for academic research.
