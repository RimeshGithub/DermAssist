---
title: DermAssist
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Experimental skin-condition image classifier (not a diagnosis)
---

# DermAssist - skin condition classifier web app

An experimental, AI-assisted information tool built around the multimodal ConvNeXt-Small model trained in
`multimodal_aggregated_skin_regularized_convnext_small_stratified.ipynb`. It ranks the top three skin condition
categories for a photo plus required age / sex / body-site details. **It does not provide a medical diagnosis.**

Stack: Python, PyTorch + timm (inference), FastAPI (backend), plain HTML/CSS/JS with Cropper.js (frontend),
Docker (Hugging Face Space). The frontend is custom rather than Gradio because the brief needs a
crop tool, live server-rendered adjustment previews, a stepped workflow and custom result cards.

---

## 1. What the notebook actually contains (inspected, not assumed)

| Item | Finding in the notebook | How the app handles it |
|---|---|---|
| Architecture | `MultimodalClassifier`: timm `convnext_small` (768-d, head removed) + metadata MLP (`dim -> 64 -> 64`, BatchNorm/ReLU/Dropout) -> concat (832) -> `Linear(832,256)` -> ReLU -> Dropout -> `Linear(256, C)` | `src/model_def.py` is a verbatim copy; weights load with `strict=True`. |
| Uses metadata? | **Yes.** Age, sex and anatomical site are fused into the prediction. | Metadata is encoded exactly as in training. The UI tells users these fields can influence the ranking. |
| Metadata encoding | `[clip((age - age_min) / (age_max - age_min), 0, 1)]` + gender one-hot + area one-hot (the UI's sex / body area). Age (0-100), sex and body area are required in the UI/API ("Not selected" is rejected; "unknown" is still a valid explicit choice). `OneHotEncoder(handle_unknown="ignore")` fitted on the **train split**. | `encode_metadata()` in `src/inference.py` mirrors `encode_single_metadata`. Encoders, `age_median`, `age_max` come from `metadata_encoders.pkl`. |
| Image preprocessing | `Resize((IMG_SIZE, IMG_SIZE))` -> `ToTensor()` -> `Normalize(mean, std)`; no center-crop, no aspect-ratio preservation. `IMG_SIZE`/mean/std come from timm's config (224 px, ImageNet stats). | Read from the checkpoint (`img_size`, `mean`, `std`), applied once in `prepare_image()`. |
| Class order | 14 classes, see section 1b. | Read from the checkpoint's `class_names`; index order is never assumed. Every class needs an entry in `data/disease_info.json` (a startup warning is logged for any that is missing). |
| Calibration | Temperature scaling fitted on validation logits; `temperature` saved in the checkpoint; the notebook's `predict()` reports softmax(logits / T). | Scores shown are temperature-scaled and labelled as such, with a plain-language note that they are not the probability that a person has the condition. |
| Saved artifacts | `dermassist_multimodal_convnext_small_final.pt` (keys: `model_state_dict, temperature, class_names, metadata_dim, backbone, img_size, mean, std`) and `metadata_encoders.pkl` (`gender_encoder, area_encoder, age_median, age_min, age_max`). | Both are required; see section 2. If your notebook ran with `SPLIT_MODE = "image_level"` the weights file is named `dermassist_multimodal_convnext_small_imagelevel_final.pt`: rename it or set `MODEL_PATH`. |
| Colab dependencies | Drive mount + `/content` paths exist only in the *training* cells. | None of that is used here; the app only needs the two artifact files. |

The notebook as uploaded contains **no cell outputs**, so I could not read the encoder category lists, temperature or metrics from it. The app logs the encoder categories at startup and warns if any dropdown value (for example `oral_genital`) is missing from the trained encoder, because `handle_unknown="ignore"` would silently turn it into an all-zero block.

## 1b. Current model: 14-class aggregated dataset

The model is trained on the dataset built by `aggregate_skin_datasets_14classes.ipynb` (one `metadata.csv`). The per-source counts below are approximate; the notebook prints the exact numbers per class and source (Section 9):

| Source | Images | Used for |
|---|---:|---|
| HAM10000 | 10,015 | 7 lesion classes (the only source of `nv`) |
| BCN20000 (ISIC collection 249) | 11,196 | lesion classes, no `nv` |
| PAD-UFES-20 | 2,054 | lesion classes (smartphone photos), no `nv` |
| SkinDisNet | 1,710 | `eczema`, `scabies`, `tinea` |
| DermaCon-IN | 3,182 | the classes above plus `acne`, `vitiligo`; tinea of every body site is labelled `tinea` |
| `pacificrm/skindiseasedataset` (`Unknown_Normal`) | 1,840 | `unknown` |

| Group | Class codes | Images |
|---|---|---:|
| Lesions | `nv` 6705, `mel` 5170, `bcc` 5045, `bkl` 2892, `akiec` 2146, `scc` 757, `vasc` 324, `df` 284 | 23,323 |
| Inflammatory / infectious | `eczema` (count printed by the notebook), `scabies` 602, `tinea` 1568 | - |
| DermaCon-IN extras (>100 images) | `vitiligo` 601, `acne` 181 | 782 |
| Other | `unknown` 1840 | 1,840 |

Metadata inputs did not change: age, sex (`female/male/unknown`) and the same 7 `affected_area` values, so the UI dropdowns,
`SITE_VALUES` and the encoder format are unchanged.

What the app covers for the 14 classes:
- `data/disease_info.json` has an entry for every class. Order: lesions, inflammatory, infectious, other.
- The old "8 categories, no unknown output" notice is now generated from the real class count and only shown when the model has no `unknown` class.
- A notice explains that eczema and tinea can look alike (`config.OVERLAPPING_CLASSES`).
- `scripts/make_dummy_artifacts.py` builds a 14-class dummy by default (`--legacy-8` for the old one); the tests expect 14 classes.

Check these against your trained checkpoint:
- **Class names must match.** `class_names` saved in the checkpoint must use exactly the codes above (the dummy script and `disease_info.json` use the notebook's labels, e.g. `eczema`). Otherwise the app shows "No information available" for that class.
- **Metadata shortcut risk for `unknown`.** Every `unknown` training image has no age, gender `unknown` and area `unknown`. If you leave all details blank in the UI you send exactly that pattern, so the model may lean towards `unknown`. If you see this, check the model with and without metadata, or train with some `unknown` images given random metadata.
- **Class imbalance.** `nv` (6,705) vs `df` (284): the smallest classes are tiny. `eczema` is a broad class (atopic, contact, discoid and other types), and eczema, tinea and scabies can look alike, so expect some confusion between them.
- **Use a 14-class checkpoint.** A checkpoint trained on a different class set still loads, but any class without an entry in `data/disease_info.json` is logged as a warning and shows "No information available". Copy the `.pt` and `metadata_encoders.pkl` from the 14-class training run.

## 2. Files you must copy from the notebook

Put both in `models/` (they are produced by notebook Section 13):

```
models/dermassist_multimodal_convnext_small_final.pt   # ~200 MB, tracked with Git LFS
models/metadata_encoders.pkl
```

Different filenames? Set the `MODEL_PATH` / `ENCODERS_PATH` environment variables (Space -> Settings -> Variables).

**Pin scikit-learn and numpy to your Colab versions.** `metadata_encoders.pkl` is a pickle of fitted sklearn objects. Run this in the notebook and copy the versions into `requirements.txt`:

```python
import sklearn, numpy, torch, timm
print(f"scikit-learn=={sklearn.__version__}  numpy=={numpy.__version__}  torch=={torch.__version__}  timm=={timm.__version__}")
```

## 3. Project structure

```
app.py                      FastAPI entry point and API routes
src/config.py               paths, limits, allowed metadata values (env-overridable)
src/model_def.py            model architecture (verbatim from the notebook)
src/inference.py            model/encoder loading, preprocessing, prediction
src/image_utils.py          upload validation, crop + adjustments, in-memory image store
src/disease_info.py         loads data/disease_info.json
data/disease_info.json      all disease text and source links (edit without touching code)
static/index.html|style.css|app.js    frontend
static/vendor/              Cropper.js 1.6.2 (vendored, MIT)
models/                     put the notebook artifacts here
scripts/make_dummy_artifacts.py   random-weight artifacts for testing plumbing
scripts/check_links.py      verifies the source URLs in disease_info.json
tests/test_app.py           API tests (22)
Dockerfile, requirements.txt, .dockerignore, .gitattributes
```

## 4. How the interface becomes the model's input tensor

1. **Upload** (`POST /api/upload`): bytes are validated (size, real decodable image, JPG/PNG/WEBP only, pixel count, minimum side). EXIF rotation is applied so the image looks the way it does on the user's phone; transparent pixels are flattened onto white; images larger than 2048 px on the long side are downscaled once. The result is held in memory only.
2. **Crop (optional)**: the browser sends a crop box as fractions of the working image. Nothing is cropped unless the user presses *Apply crop*.
3. **Adjustments (optional)**: brightness, contrast, saturation, sharpness via PIL `ImageEnhance` (1.0 = unchanged), applied in that fixed order after the crop. Sliders at 1.0 leave the pixels untouched.
4. **One function for preview and analysis**: `apply_edits()` produces both the on-screen preview and the image sent to the model, so what you see is what is analysed.
5. **Model preprocessing** (`prepare_image`): `Resize((224, 224))` -> `ToTensor()` (RGB, CHW, 0-1) -> `Normalize(mean, std)` -> add batch dimension. Normalization happens exactly once, here. The results page shows the resized 224x224 image the model received.
6. **Metadata**: age (blank -> training median), sex, site -> the notebook's vector, `float32`, shape `(1, metadata_dim)`.
7. **Inference**: model in `eval()`, `torch.inference_mode()`, `softmax(logits / temperature)`, `topk(3)`.

Small deviation worth knowing: the notebook did not apply EXIF rotation or alpha flattening when loading images. Both only make user phone photos match what the user sees; they do not change the model's pipeline.

## 5. Run locally

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copy the two artifacts into models/ first (section 2)
python app.py                                             # http://localhost:7860
```

No artifacts yet? Check the plumbing with random weights (predictions are meaningless):

```bash
python scripts/make_dummy_artifacts.py --out models/_dummy --backbone convnext_atto
MODEL_PATH=models/_dummy/model.pt ENCODERS_PATH=models/_dummy/encoders.pkl python app.py
pip install pytest httpx && pytest -q tests               # 22 API tests
```

Docker locally:

```bash
docker build -t dermassist .
docker run --rm -p 7860:7860 dermassist
```

## 6. Deploy to Hugging Face Spaces (Docker)

1. Create a Space at huggingface.co/new-space: **SDK = Docker**, hardware = CPU basic (16 GB RAM is plenty; ConvNeXt-Small inference takes a couple of seconds on CPU).
2. Clone it and copy in all project files (this README's front matter already sets `sdk: docker` and `app_port: 7860`):
   ```bash
   git lfs install
   git clone https://huggingface.co/spaces/<you>/<space-name> && cd <space-name>
   # copy the project files here, then add models/*.pt and models/*.pkl
   git lfs track "*.pt"      # already in .gitattributes
   git add . && git commit -m "DermAssist" && git push
   ```
   Files over 10 MB are rejected unless tracked by LFS, so confirm `git lfs ls-files` lists the `.pt` file before pushing.
3. Watch **Logs** until you see `Loaded convnext_small.fb_in22k_ft_in1k | classes=[...]`. The header of the page also shows "Model ready".
4. Alternative for private weights: keep the checkpoint in a (private) Hub model repo, add an `HF_TOKEN` secret, and download it into `models/` at build time with `huggingface_hub`. This is not wired in by default, so the build never depends on network access beyond PyPI and the PyTorch wheel index.
5. Memory/CPU: the model is loaded once at startup, one worker, one forward pass at a time. The free CPU tier works; expect a short cold start after the Space sleeps.

## 7. Testing checklist

**Upload**
- [ ] JPG, PNG and WEBP upload by click and by drag-and-drop.
- [ ] A `.gif`, a `.txt` renamed to `.jpg`, an empty file, a truncated JPEG, and an image over the size limit each show a clear message and do not break the page.
- [ ] A phone photo that is rotated in EXIF appears upright.

**Crop and adjustments** (the crop tool itself should be checked in a real browser, including on a phone)
- [ ] *Crop* shows a draggable box; *Apply crop* updates the preview; *Remove crop* restores the full image.
- [ ] Sliders update the preview within about a second; *Reset adjustments* and *Restore original* work.
- [ ] With no crop and all sliders at 1.00, the image sent to the model is the unedited upload.

**Metadata**
- [ ] Age blank is accepted; `-5`, `200`, `abc` are rejected with a message under the field.
- [ ] Sex shows `female / male / unknown`; area shows the seven categories with readable labels.
- [ ] Changing age, sex or area and re-analyzing the same image can change the scores (the model is multimodal).

**Prediction and information**
- [ ] Exactly three cards, ranked high to low, each with name, class code, percentage, bar and short description.
- [ ] *More information* shows all seven sections plus sources; the "when to seek care" box is highlighted.
- [ ] The model has an `unknown` class, so the "no 'unknown' output" notice must NOT appear; the "looks alike" notice appears when a top-3 class is eczema or tinea; the low-score notice appears when the top score is under 50%.
- [ ] Every one of the 14 classes shows a proper name and information (none shows "No information available").
- [ ] Double-clicking *Analyze Image* sends one request; the button shows a spinner while running.
- [ ] Stop the model (rename the `.pt`) and reload: the app shows "Model unavailable" and no predictions are fabricated.

**Deployment**
- [ ] Space builds, logs show the model loaded, page loads over HTTPS, a full run-through works on desktop and mobile.
- [ ] `python scripts/check_links.py` reports no failing source links.

## 8. Assumptions, limits and things to review before going public

- **Disease text and links need a clinical review.** The content is written for a general audience from standard dermatology references. Only the AAD skin-cancer-types page was confirmed live while building; the other URLs follow each site's usual patterns, so run `scripts/check_links.py` and fix anything that fails.
- **Domain shift.** The training set mixes dermoscopic images (HAM10000, BCN20000) and clinical photos (PAD-UFES-20, SkinDisNet, DermaCon-IN, which comes from South India); lesion classes are mostly dermoscopic while the inflammatory/infectious classes are mostly clinical photos, so the model may partly learn image style rather than disease. The split was image-level, not condition-level, so reported metrics may be optimistic. Performance on arbitrary user photos, and across skin tones, may be lower than on the test split.
- **The 50% low-score notice is a simple UI heuristic**, not a validated rejection threshold (`LOW_SCORE_THRESHOLD`).
- **Privacy.** Images live in server memory only (30-minute TTL, deleted on replace/close) and are never written to disk by this app. Hugging Face infrastructure logs are outside the app's control; don't log request bodies if you extend it.
- The crop tool relies on Cropper.js and could only be verified here through code review and a simulated-DOM run, not in a real browser. Please test it on desktop and mobile before launch.

## 9. Disclaimer

DermAssist is an experimental AI-assisted information tool for education and research. It does not provide medical advice, diagnosis or treatment. A visual classification cannot establish a diagnosis. If you are worried about a skin spot or rash, see a doctor or dermatologist.
