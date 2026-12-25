import os, json, time, zipfile
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from peft import PeftModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPO_ID = "anjith2006/edgeface"
VARIANT = "edgeface-base"
THUMBS_DIR = "/tmp/sketch_hfr_thumbs"

# Unpack gallery thumbnails once on Space boot
if not os.path.exists(THUMBS_DIR):
    os.makedirs(THUMBS_DIR, exist_ok=True)
    with zipfile.ZipFile("assets/gallery_thumbs.zip", "r") as zf:
        zf.extractall(THUMBS_DIR)

with open("assets/gallery_meta.json", "r") as f:
    GALLERY_META = json.load(f)

processor = AutoImageProcessor.from_pretrained(REPO_ID, subfolder=VARIANT, trust_remote_code=True)
IMG_MEAN = np.array(getattr(processor, "image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
IMG_STD  = np.array(getattr(processor, "image_std",  [0.5, 0.5, 0.5]), dtype=np.float32)

gallery_encoder = AutoModel.from_pretrained(REPO_ID, subfolder=VARIANT, trust_remote_code=True).to(DEVICE).eval()
sketch_base = AutoModel.from_pretrained(REPO_ID, subfolder=VARIANT, trust_remote_code=True).to(DEVICE)
best_sketch_model = PeftModel.from_pretrained(sketch_base, "best_sketch_lora").to(DEVICE).eval()

enlarged_gallery = torch.load("assets/gallery_embs.pt", map_location=DEVICE, weights_only=True).float()

attr_heads = nn.ModuleList([
    nn.Linear(512, 2), nn.Linear(512, 5), nn.Linear(512, 2), nn.Linear(512, 2)
]).to(DEVICE).eval()
attr_heads.load_state_dict(torch.load("assets/attr_heads.pt", map_location=DEVICE, weights_only=True))

with torch.no_grad():
    GALLERY_ATTR_LOGPROBS = [
        F.log_softmax(h(enlarged_gallery), dim=-1).cpu().numpy() for h in attr_heads
    ]

DEMO_EXAMPLES = [
    [f"assets/examples/{fn}"] for fn in sorted(os.listdir("assets/examples")) if fn.endswith(".png")
]

GENDER_MAP  = {"Any (Ignore)": None, "Male (0)": 0, "Female (1)": 1}
HAIR_MAP    = {"Any (Ignore)": None, "Brown (0)": 0, "Black (1)": 1, "Red (2)": 2, "Bald / None (3)": 3, "Blonde / Golden (4)": 4}
SMILE_MAP   = {"Any (Ignore)": None, "No Smile (0)": 0, "Smiling (1)": 1}
EARRING_MAP = {"Any (Ignore)": None, "No Earring (0)": 0, "With Earring (1)": 1}

def to_edgeface_tensor(img_np):
    x = (img_np.astype(np.float32) / 255.0 - IMG_MEAN) / IMG_STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1)))

def align_pil_sketch(pil_img, use_alignment=True):
    rgb = pil_img.convert("RGB")
    if use_alignment:
        try:
            t = processor(rgb, do_align=True, return_tensors="pt")["pixel_values"][0].numpy()
            arr = np.transpose(t, (1, 2, 0)) * IMG_STD + IMG_MEAN
            return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        except Exception:
            pass
    return cv2.resize(np.array(rgb), (112, 112), interpolation=cv2.INTER_AREA)

def build_xssab_panel(sketch_model, s_np, photo_path, label_text, score_val):
    p_np = np.array(Image.open(photo_path).convert("RGB"))
    with torch.enable_grad():
        x_s = to_edgeface_tensor(s_np).unsqueeze(0).to(DEVICE).requires_grad_(True)
        x_p = to_edgeface_tensor(p_np).unsqueeze(0).to(DEVICE).requires_grad_(True)
        e_s = F.normalize(sketch_model(pixel_values=x_s).embeddings.float(), dim=-1)
        e_p = F.normalize(gallery_encoder(pixel_values=x_p).embeddings.float(), dim=-1)
        prod = (e_s * e_p).squeeze(0)
        raw_cos = prod.sum().item()
        gs_pos, gp_pos = torch.autograd.grad(prod.clamp(min=0.0).sum(), [x_s, x_p], retain_graph=True)
        gs_neg, gp_neg = torch.autograd.grad((-prod).clamp(min=0.0).sum(), [x_s, x_p])

    def to_heat(g):
        h = g.squeeze(0).abs().mean(dim=0).detach().cpu().numpy()
        h = cv2.GaussianBlur(h, (9, 9), 0)
        return (h - h.min()) / (h.max() - h.min() + 1e-8)

    def blend(img, pos_h, neg_h):
        base = img.astype(np.float32) / 255.0
        ov = np.zeros_like(base)
        ov[..., 1], ov[..., 0], ov[..., 2] = pos_h, neg_h, neg_h * 0.85
        return (np.clip(0.55 * base + 0.45 * ov, 0, 1) * 255).astype(np.uint8)

    up = lambda x: Image.fromarray(cv2.resize(x, (224, 224), interpolation=cv2.INTER_CUBIC))
    info = (
        f"**Selected Candidate:** `{label_text}`  \n"
        f"**Visual Cosine Similarity:** `{raw_cos:.4f}` | **Final Ranked Score:** `{score_val:.4f}`  \n"
        f"🟩 **Green** = Matching facial evidence | 🟪 **Pink** = Contradicting regions"
    )
    return up(s_np), up(blend(s_np, to_heat(gs_pos), to_heat(gs_neg))), up(p_np), up(blend(p_np, to_heat(gp_pos), to_heat(gp_neg))), info

def run_forensic_search(upload_img, editor_val, active_tab, model_choice, use_align, gender_str, hair_str, smile_str, earring_str, alpha):
    t0 = time.perf_counter()
    pil_in = None
    if active_tab == "draw" and isinstance(editor_val, dict) and editor_val.get("composite") is not None:
        pil_in = editor_val["composite"]
    elif upload_img is not None:
        pil_in = upload_img
    elif isinstance(editor_val, dict) and editor_val.get("composite") is not None:
        pil_in = editor_val["composite"]
    if pil_in is None:
        raise gr.Error("Upload a sketch, pick an example, or draw on the Sketchpad first.")

    s_np = align_pil_sketch(pil_in, use_alignment=use_align)
    active_model = best_sketch_model if "LoRA" in model_choice else gallery_encoder
    with torch.no_grad():
        z_s = F.normalize(active_model(pixel_values=to_edgeface_tensor(s_np).unsqueeze(0).to(DEVICE)).embeddings.float(), dim=-1)
        sims = (z_s @ enlarged_gallery.T).squeeze(0).cpu().numpy()

    chosen = [GENDER_MAP[gender_str], HAIR_MAP[hair_str], SMILE_MAP[smile_str], EARRING_MAP[earring_str]]
    active_slots = [(k, v) for k, v in enumerate(chosen) if v is not None]
    ranked = sims.copy()
    if active_slots and alpha > 0:
        top50 = np.argsort(-sims)[:50]
        ranked[top50] += alpha * (sum(GALLERY_ATTR_LOGPROBS[k][top50, v] for k, v in active_slots) / len(active_slots))

    top5_idx = np.argsort(-ranked)[:5]
    ms = (time.perf_counter() - t0) * 1000.0
    gal_items, state_payload = [], {"s_np": s_np, "model_choice": model_choice, "cands": []}
    for rank, idx in enumerate(top5_idx, 1):
        idx = int(idx)
        m = GALLERY_META[idx]
        p_path = os.path.join(THUMBS_DIR, m["file"])
        gal_items.append((p_path, f"Rank #{rank} | Score: {ranked[idx]:.3f} (cos={sims[idx]:.3f}) | {m['label']}"))
        state_payload["cands"].append({"path": p_path, "label": m["label"], "score": float(ranked[idx])})

    top1 = state_payload["cands"][0]
    s_raw, s_map, p_raw, p_map, info = build_xssab_panel(active_model, s_np, top1["path"], top1["label"], top1["score"])
    status = f"✅ Searched **{len(GALLERY_META):,} mugshots** in **{ms:.1f} ms** on **{DEVICE.type.upper()}**."
    return gal_items, s_raw, s_map, p_raw, p_map, info, status, state_payload

def inspect_selected_candidate(state_payload, evt: gr.SelectData):
    if not state_payload or not state_payload.get("cands"):
        return gr.skip()
    cand = state_payload["cands"][evt.index]
    active_model = best_sketch_model if "LoRA" in state_payload["model_choice"] else gallery_encoder
    return build_xssab_panel(active_model, state_payload["s_np"], cand["path"], cand["label"], cand["score"])

_gr_major = int(gr.__version__.split(".")[0])
_blocks_kwargs = {"title": "Forensic Sketch-to-Photo HFR"}
if _gr_major < 6:
    _blocks_kwargs["theme"] = gr.themes.Soft()

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(
        "# 🔍 Forensic Sketch-to-Photo Retrieval & xSSAB Explainability\n"
        "**Asymmetric Sketch-Only LoRA on Frozen `EdgeFace-Base`** — 6,000+ frozen mugshots, 0% gallery re-indexing, "
        "soft-biometric eyewitness re-ranking, and causal xSSAB heatmaps. *(Academic research demo only.)*"
    )
    active_tab_state = gr.State("upload")
    results_state = gr.State({})
    with gr.Row():
        with gr.Column(scale=4):
            with gr.Tabs():
                with gr.Tab("Upload Sketch") as tab_upload:
                    upload_in = gr.Image(type="pil", label="Suspect Sketch", height=280)
                    gr.Examples(examples=DEMO_EXAMPLES, inputs=[upload_in], label="Unseen Style 2 Examples")
                with gr.Tab("Draw / Edit Sketch") as tab_draw:
                    editor_in = gr.ImageEditor(type="pil", image_mode="RGB", label="Draw or Edit Sketch", height=320)
            tab_upload.select(lambda: "upload", outputs=active_tab_state)
            tab_draw.select(lambda: "draw", outputs=active_tab_state)
            with gr.Accordion("Model & Eyewitness Filters", open=True):
                model_radio = gr.Radio(["Asymmetric Sketch-Only LoRA (Trained)", "Zero-Shot EdgeFace-Base (Baseline)"],
                                       value="Asymmetric Sketch-Only LoRA (Trained)", label="Probe Encoder")
                align_chk = gr.Checkbox(value=True, label="Auto-align landmarks")
                with gr.Row():
                    dd_gender  = gr.Dropdown(list(GENDER_MAP.keys()), value="Any (Ignore)", label="Gender")
                    dd_hair    = gr.Dropdown(list(HAIR_MAP.keys()), value="Any (Ignore)", label="Hair Color")
                with gr.Row():
                    dd_smile   = gr.Dropdown(list(SMILE_MAP.keys()), value="Any (Ignore)", label="Expression")
                    dd_earring = gr.Dropdown(list(EARRING_MAP.keys()), value="Any (Ignore)", label="Earring")
                alpha_slider = gr.Slider(0.0, 0.15, value=0.06, step=0.01, label="Attribute Weight (alpha)")
            search_btn = gr.Button("🔍 Search Mugshot Gallery", variant="primary", size="lg")
        with gr.Column(scale=6):
            status_out = gr.Markdown("*Select or draw a sketch and click **Search Mugshot Gallery**.*")
            gallery_out = gr.Gallery(label="Top-5 Suspects (Click any photo for xSSAB)", columns=5, height=230, object_fit="contain", allow_preview=False)
            gr.Markdown("### Forensic xSSAB Verification Breakdown")
            xssab_info_out = gr.Markdown("")
            with gr.Row():
                im_s_raw = gr.Image(label="Aligned Query Sketch", height=210)
                im_s_map = gr.Image(label="Sketch xSSAB Map", height=210)
                im_p_raw = gr.Image(label="Selected Mugshot", height=210)
                im_p_map = gr.Image(label="Mugshot xSSAB Map", height=210)

    search_btn.click(
        run_forensic_search,
        [upload_in, editor_in, active_tab_state, model_radio, align_chk, dd_gender, dd_hair, dd_smile, dd_earring, alpha_slider],
        [gallery_out, im_s_raw, im_s_map, im_p_raw, im_p_map, xssab_info_out, status_out, results_state],
    )
    gallery_out.select(inspect_selected_candidate, [results_state], [im_s_raw, im_s_map, im_p_raw, im_p_map, xssab_info_out])

_launch_kwargs = {"theme": gr.themes.Soft()} if _gr_major >= 6 else {}
demo.launch(**_launch_kwargs)
