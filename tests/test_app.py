"""End-to-end tests of the API using RANDOM dummy artifacts (tests plumbing, not accuracy).

    pip install pytest httpx
    pytest -q tests
"""
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    out = tmp_path_factory.mktemp("dummy")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"),
                    "--out", str(out), "--backbone", "convnext_atto"], check=True)
    os.environ["MODEL_PATH"] = str(out / "model.pt")
    os.environ["ENCODERS_PATH"] = str(out / "encoders.pkl")
    from fastapi.testclient import TestClient
    import app as app_module
    with TestClient(app_module.app) as c:    # runs lifespan -> loads the model once
        yield c


def make_image(fmt="PNG", size=(300, 240), mode="RGB"):
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr).convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def upload(client, data, name="x.png", ctype="image/png"):
    return client.post("/api/upload", files={"file": (name, data, ctype)})


def test_health_ready(client):
    h = client.get("/api/health").json()
    assert h["ready"] is True and len(h["classes"]) == 14 and "unknown" in h["classes"]
    assert h["options"]["site"] == ["head_neck", "lower_extremity", "oral_genital", "palms_soles",
                                    "trunk", "unknown", "upper_extremity"]


@pytest.mark.parametrize("fmt,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_upload_formats(client, fmt, mime):
    r = upload(client, make_image(fmt), f"x.{fmt.lower()}", mime)
    assert r.status_code == 200, r.text
    assert r.json()["width"] == 300


def test_rejects_non_image_and_unsupported(client):
    assert upload(client, b"hello world", "a.png").status_code == 400
    assert upload(client, b"", "a.png").status_code == 400
    gif = make_image("GIF")
    r = upload(client, gif, "a.gif", "image/gif")
    assert r.status_code == 400 and "Unsupported" in r.json()["error"]


def test_rejects_truncated_and_tiny(client):
    data = make_image("JPEG")
    assert upload(client, data[: len(data) // 3], "a.jpg", "image/jpeg").status_code == 400
    assert upload(client, make_image("PNG", (20, 20))).status_code == 400


def test_rgba_png_is_flattened(client):
    r = upload(client, make_image("PNG", mode="RGBA"))
    assert r.status_code == 200


def test_preview_identity_matches_original(client):
    iid = upload(client, make_image()).json()["image_id"]
    orig = Image.open(io.BytesIO(client.get(f"/api/image/{iid}").content))
    prev = Image.open(io.BytesIO(client.post("/api/preview", json={"image_id": iid}).content))
    assert orig.size == prev.size


def test_preview_crop_and_adjust(client):
    iid = upload(client, make_image()).json()["image_id"]
    r = client.post("/api/preview", json={"image_id": iid, "crop": {"x": .1, "y": .1, "w": .5, "h": .5},
                                          "adjustments": {"brightness": 1.3, "sharpness": 2}})
    assert r.status_code == 200
    assert Image.open(io.BytesIO(r.content)).size == (150, 120)


def test_bad_crop_and_adjustments(client):
    iid = upload(client, make_image()).json()["image_id"]
    assert client.post("/api/preview", json={"image_id": iid, "crop": {"x": .9, "y": .9, "w": .5, "h": .5}}).status_code == 400
    assert client.post("/api/preview", json={"image_id": iid, "crop": {"x": 0, "y": 0, "w": .01, "h": .01}}).status_code == 400
    assert client.post("/api/preview", json={"image_id": iid, "adjustments": {"brightness": 9}}).status_code == 400


def test_analyze_top3(client):
    iid = upload(client, make_image()).json()["image_id"]
    r = client.post("/api/analyze", json={"image_id": iid, "age": 54, "sex": "female", "site": "trunk"})
    assert r.status_code == 200, r.text
    body = r.json()
    preds = body["predictions"]
    assert len(preds) == 3
    scores = [p["score"] for p in preds]
    assert scores == sorted(scores, reverse=True)
    assert all(p["class_code"] in body["supported_classes"] for p in preds)
    assert all(p["info"]["display_name"] for p in preds)
    assert body["model_input"].startswith("data:image/png;base64,")
    # the model HAS an 'unknown' class => the "cannot say none of these" notice must NOT appear
    assert not any("no 'unknown' output" in n["text"] for n in body["notices"])


def test_metadata_changes_output(client):
    """The model is multimodal: different metadata should be able to change the scores."""
    iid = upload(client, make_image()).json()["image_id"]
    a = client.post("/api/analyze", json={"image_id": iid, "age": 20, "sex": "male", "site": "head_neck"}).json()
    b = client.post("/api/analyze", json={"image_id": iid, "age": 80, "sex": "female", "site": "palms_soles"}).json()
    assert [p["score"] for p in a["predictions"]] != [p["score"] for p in b["predictions"]]


@pytest.mark.parametrize("payload", [
    {"age": -3}, {"age": 101}, {"age": 200}, {"age": "abc"}, {"sex": "robot"}, {"site": "elbow"}])
def test_invalid_metadata_rejected(client, payload):
    iid = upload(client, make_image()).json()["image_id"]
    r = client.post("/api/analyze", json={"image_id": iid, **payload})
    assert r.status_code == 400 and "error" in r.json()


def test_age_100_accepted(client):
    iid = upload(client, make_image()).json()["image_id"]
    r = client.post("/api/analyze", json={"image_id": iid, "age": 100, "sex": "male", "site": "trunk"})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("payload", [
    {"age": "", "sex": "female", "site": "trunk"}, {"age": None, "sex": "female", "site": "trunk"},
    {"age": 40, "sex": "", "site": "trunk"}, {"age": 40, "sex": None, "site": "trunk"},
    {"age": 40, "sex": "female", "site": ""}, {"age": 40, "sex": "female", "site": None}, {}])
def test_metadata_is_compulsory(client, payload):
    iid = upload(client, make_image()).json()["image_id"]
    r = client.post("/api/analyze", json={"image_id": iid, **payload})
    assert r.status_code == 400, r.text


def test_explicit_unknown_ok(client):
    iid = upload(client, make_image()).json()["image_id"]
    r = client.post("/api/analyze", json={"image_id": iid, "age": 40, "sex": "unknown", "site": "unknown"})
    assert r.status_code == 200, r.text


def test_unknown_image_id(client):
    r = client.post("/api/analyze", json={"image_id": "deadbeef"})
    assert r.status_code == 400 and "expired" in r.json()["error"]


def test_encoder_matches_notebook_formula():
    """encode_metadata must equal [clip((age-min)/(max-min))] + gender one-hot + area one-hot, as in the notebook."""
    import pickle
    from src.inference import encode_metadata
    with open(os.environ["ENCODERS_PATH"], "rb") as fh:
        enc = pickle.load(fh)
    v = encode_metadata(42.0, "male", "trunk", enc)
    assert v.shape == (1, 1 + 3 + 7) and v.dtype == np.float32
    assert v[0, 0] == pytest.approx(42.0 / 85.0)
    assert v[0, 1:4].tolist() == [0, 1, 0]                       # female, male, unknown
    assert v[0, 4:].tolist() == [0, 0, 0, 0, 1, 0, 0]            # sorted site categories: trunk is index 4
    assert encode_metadata(None, None, None, enc)[0, 0] == pytest.approx(50.0 / 85.0)   # median imputation
    assert encode_metadata(200.0, "male", "trunk", enc)[0, 0] == 1.0                    # clipped to [0, 1]


def test_static_files(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/vendor/cropper.min.js").status_code == 200


def test_disease_info_complete():
    """Every class the model can output (taken from the dummy-artifact list) needs educational text."""
    from scripts.make_dummy_artifacts import CLASSES
    info = json.load(open(ROOT / "data" / "disease_info.json"))["classes"]
    assert len(CLASSES) == 14
    for code in CLASSES:
        assert code in info and info[code]["display_name"] and info[code]["description"], code
        assert info[code]["seek_care"], code
        if code != "unknown":
            assert info[code]["sources"], f"{code} has no sources"


def test_overlap_notice_for_similar_conditions(client):
    """The 'looks alike' notice appears only when a returned class is in config.OVERLAPPING_CLASSES."""
    from src import config
    iid = upload(client, make_image()).json()["image_id"]
    body = client.post("/api/analyze", json={"image_id": iid, "age": 40, "sex": "male", "site": "trunk"}).json()
    shown = any("can look very similar" in n["text"] for n in body["notices"])
    expected = any(p["class_code"] in config.OVERLAPPING_CLASSES for p in body["predictions"])
    assert shown == expected


def test_confusion_only_below_threshold():
    from src import config, confusion

    def pred(code, score):
        return {"class_code": code, "score": score, "info": {"display_name": code}}

    img = Image.new("RGB", (100, 100), (20, 20, 20))
    t = config.LOW_SCORE_THRESHOLD
    assert confusion.explain([pred("nv", t), pred("mel", 0.2)], img, "male", "trunk") is None
    out = confusion.explain([pred("nv", 0.40), pred("mel", 0.35), pred("unknown", 0.1)], img, "unknown", "trunk")
    text = " ".join(out["reasons"])
    for expected in ("Near tie", "Look-alikes", "Unknown", "small", "dark", "less information"):
        assert expected in text, expected


def test_analyze_returns_confusion_field(client):
    from src import config
    iid = upload(client, make_image()).json()["image_id"]
    body = client.post("/api/analyze", json={"image_id": iid, "age": 40, "sex": "male", "site": "trunk"}).json()
    low = body["predictions"][0]["score"] < config.LOW_SCORE_THRESHOLD
    if not low:
        assert body["confusion"] is None


def test_lookalikes_only_in_top_2():
    from src import confusion

    def shown(*codes):
        preds = [{"class_code": c, "score": s, "info": {"display_name": c}} for c, s in zip(codes, (0.4, 0.3, 0.2))]
        out = confusion.explain(preds, Image.new("RGB", (300, 300)), "male", "trunk")
        return any(r.startswith("Look-alikes") for r in out["reasons"])

    assert shown("eczema", "tinea", "acne") and shown("tinea", "eczema", "acne")
    assert not shown("eczema", "acne", "tinea")
    assert not shown("acne", "eczema", "tinea")


def test_no_spread_out_reason_and_no_empty_box():
    from src import confusion

    preds = [{"class_code": c, "score": s, "info": {"display_name": c}}
             for c, s in (("acne", 0.45), ("vitiligo", 0.20))]
    sharp = Image.open(io.BytesIO(make_image()))
    assert confusion.explain(preds, sharp, "male", "trunk") is None
