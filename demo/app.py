"""Interactive demo: upload a product image, get the anomaly heatmap, score and accept/reject verdict.

    pip install -r requirements.txt -r demo/requirements.txt
    python -m demo.app --category bottle

The first start trains the decoders for one seed (about a minute on a laptop CPU at 128 px) and caches
them in checkpoints/; later starts load the checkpoint. Needs the MVTec AD category locally, for
training and for the example images. Run locally only: MVTec AD is CC BY-NC-SA 4.0 (non-commercial).

The heatmap is coloured on a FIXED scale, 0 to 2x the decision threshold, not min-max per image:
per-image normalization would paint a good image's faint noise as hot as a real defect.
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

from defect_detection.config import Config
from defect_detection.data import MVTecCategory, image_transform
from defect_detection.evaluate import calibrated_threshold, compute_level_maps, level_stats, maps_for, scores_for
from defect_detection.model import FeatureReconstructor, FrozenResNet18Features
from defect_detection.scoring import LevelStats, level_errors, method_map, method_scores
from defect_detection.train import extract_features, split_indices, train_decoders


def load_or_train(cfg: Config, seed: int, encoder: FrozenResNet18Features, device: torch.device,
                  ckpt_dir: Path = Path("checkpoints")) -> tuple[FeatureReconstructor, LevelStats, float]:
    """Decoders, level statistics and the validation threshold for one seed, cached as a checkpoint."""
    ckpt = ckpt_dir / f"{cfg.category}_{cfg.img_size}px_{cfg.epochs}ep_{cfg.threshold_rule}_seed{seed}.pt"
    model = FeatureReconstructor().to(device)
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=True)  # tensors and plain numbers only
        model.load_state_dict(state["decoders"])
        model.eval()
        return model, LevelStats(**state["level_stats"]), state["threshold"]

    print(f"no checkpoint at {ckpt}: training {cfg.category} at {cfg.img_size} px (seed {seed})...")
    feats = extract_features(encoder, MVTecCategory(cfg.data_root, cfg.category, "train", cfg.img_size), device)
    tr_idx, va_idx = split_indices(len(feats), cfg.val_split, seed)
    result = train_decoders(feats.subset(tr_idx), feats.subset(va_idx), cfg, seed, device)
    stats = level_stats(result.model, feats.subset(tr_idx), cfg, device)
    val_levels = compute_level_maps(result.model, feats.subset(va_idx), cfg, device)
    val_maps = maps_for(val_levels, cfg.score_method, stats, cfg)
    threshold = calibrated_threshold(scores_for(val_maps, cfg.score_method, cfg).numpy(), cfg)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"decoders": result.model.state_dict(), "level_stats": asdict(stats), "threshold": threshold}, ckpt)
    return result.model, stats, threshold


@torch.no_grad()
def analyze(image: Image.Image, encoder: FrozenResNet18Features, model: FeatureReconstructor, stats: LevelStats,
            threshold: float, cfg: Config, device: torch.device) -> tuple[Image.Image, float, bool]:
    """Heatmap overlay at the image's own size, anomaly score, and whether it exceeds the threshold."""
    image = image.convert("RGB")
    f2, f3 = encoder(image_transform(cfg.img_size)(image).unsqueeze(0).to(device))
    e2, e3 = (e.cpu() for e in level_errors(f2, f3, *model(f2, f3), cfg.img_size))
    amap = method_map(e2, e3, cfg.score_method, stats, cfg.alpha, cfg.beta, cfg.smooth_sigma)
    score = method_scores(amap, cfg.score_method, cfg.k_percent).item()
    heat = np.clip(amap[0].numpy() / (2 * threshold), 0, 1)  # fixed scale: the threshold sits mid-colormap
    heat = (matplotlib.colormaps["jet"](heat)[..., :3] * 255).astype(np.uint8)
    overlay = Image.blend(image, Image.fromarray(heat).resize(image.size, Image.BILINEAR), alpha=0.45)
    return overlay, score, score > threshold


def build_app(cfg: Config, seed: int = 0):
    import gradio as gr  # demo-only dependency (demo/requirements.txt)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FrozenResNet18Features(pretrained=True).to(device)
    model, stats, threshold = load_or_train(cfg, seed, encoder, device)

    def predict(image: Image.Image | None):
        if image is None:
            return None, "Upload an image."
        overlay, score, defect = analyze(image, encoder, model, stats, threshold, cfg, device)
        return overlay, (f"**{'DEFECT' if defect else 'OK'}**: score {score:.2f} vs. threshold {threshold:.2f} "
                         "(set on good validation images to flag at most 5% of good images).")

    test_dir = Path(cfg.data_root) / cfg.category / "test"
    examples = ([[str(sorted(d.glob("*.png"))[0])] for d in sorted(test_dir.iterdir()) if d.is_dir()]
                if test_dir.is_dir() else [])

    with gr.Blocks(title="Industrial defect detection") as app:
        gr.Markdown(f"## Unsupervised defect detection: MVTec AD `{cfg.category}`\n"
                    "Trained on defect-free images only. The heatmap shows where the frozen ResNet18 features "
                    "could not be reconstructed; colour is on a fixed scale (red = twice the decision threshold).")
        with gr.Row():
            inp = gr.Image(type="pil", label="Product image")
            out = gr.Image(type="pil", label="Anomaly heatmap")
        verdict = gr.Markdown()
        inp.change(predict, inputs=inp, outputs=[out, verdict])
        if examples:
            gr.Examples(examples, inputs=inp)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=Config.data_root)
    p.add_argument("--category", default="bottle")
    p.add_argument("--img-size", type=int, default=Config.img_size)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    build_app(Config(data_root=a.data_root, category=a.category, img_size=a.img_size), a.seed).launch()


if __name__ == "__main__":
    main()
