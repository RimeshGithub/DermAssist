"""Create RANDOM-WEIGHT stand-ins for the notebook artifacts, to test the app plumbing only.

    python scripts/make_dummy_artifacts.py --out models/_dummy
    MODEL_PATH=models/_dummy/model.pt ENCODERS_PATH=models/_dummy/encoders.pkl python app.py

The predictions from these files are meaningless. Never deploy them.
Writes the same keys as the training notebook's export section so the real loading code path is exercised.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config                      # noqa: E402
from src.model_def import MultimodalClassifier  # noqa: E402


# Current model: aggregated dataset (HAM10000 + BCN20000 + PAD-UFES-20 + SkinDisNet + DermaCon-IN + Unknown).
CLASSES = ["nv", "mel", "bcc", "bkl", "akiec", "scc", "df", "vasc",                       # 8 lesion classes
           "eczema", "scabies", "tinea",                                                    # SkinDisNet / DermaCon-IN
           "acne", "vitiligo",                                                              # DermaCon-IN (>100 images)
           "unknown"]
LEGACY_CLASSES = CLASSES[:8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/_dummy")
    ap.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k",
                    help="use convnext_atto for a fast, tiny test model")
    ap.add_argument("--legacy-8", action="store_true",
                    help="old 8-class model (no 'unknown'); default is the current 14-class model")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    # Must match the label set / order your training notebook saved in the checkpoint ("class_names").
    class_names = list(LEGACY_CLASSES if args.legacy_8 else CLASSES)

    # Same encoder type/settings as the notebook: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    gender_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        np.array(config.SEX_VALUES).reshape(-1, 1))
    area_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        np.array(config.SITE_VALUES).reshape(-1, 1))
    metadata_dim = 1 + len(gender_encoder.categories_[0]) + len(area_encoder.categories_[0])

    tmp = timm.create_model(args.backbone, pretrained=False, num_classes=0)
    cfg = timm.data.resolve_data_config({}, model=tmp)
    model = MultimodalClassifier(len(class_names), metadata_dim, 64, args.backbone, pretrained=False).eval()

    torch.save({
        "model_state_dict": model.state_dict(), "temperature": 1.37, "class_names": class_names,
        "metadata_dim": metadata_dim, "backbone": args.backbone, "img_size": cfg["input_size"][1],
        "mean": list(cfg["mean"]), "std": list(cfg["std"]),
    }, out / "model.pt")
    with open(out / "encoders.pkl", "wb") as fh:
        pickle.dump({"gender_encoder": gender_encoder, "area_encoder": area_encoder,
                     "age_median": 50.0, "age_min": 0.0, "age_max": 85.0}, fh)
    print(f"Wrote {out / 'model.pt'} and {out / 'encoders.pkl'} (classes={len(class_names)}, "
          f"metadata_dim={metadata_dim}, img_size={cfg['input_size'][1]})")


if __name__ == "__main__":
    main()
