"""ReportVerifier: combines image AI, uncertainty, text and forensics into one decision.

Decision logic
  rejected      model is confident there is no flood
  needs_review  model is unsure, image and text disagree, or a forensic flag is raised
  verified      flood seen with high calibrated confidence and no flags
"""
from datetime import datetime

import torch
from PIL import Image

from . import config, forensics, text_analysis
from .gradcam import gradcam, overlay
from .model import FloodNet, eval_transform, load_checkpoint
from .uncertainty import mc_dropout_predict


class ReportVerifier:
    def __init__(self, model_path=config.MODEL_PATH, device=None, model=None, temperature=1.0):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is not None:                       # for tests / notebooks
            self.model, self.classes, self.T = model.to(self.device).eval(), config.CLASSES, temperature
        elif model_path.exists():
            self.model, self.classes, self.T = load_checkpoint(model_path, self.device)
        else:
            raise FileNotFoundError(
                f"No trained model at {model_path}. Run scripts/train_classifier.py first.")
        self.tf = eval_transform()
        self.ai_detector = forensics.AIGeneratedDetector()

    def verify(self, img: Image.Image, text="", known_hashes=(), report_time=None, explain=True):
        img = img.convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)

        # 1. Image model with MC dropout uncertainty
        u = mc_dropout_predict(self.model, x, self.T, config.MC_SAMPLES)[0]
        severity = self.classes[u["pred_idx"]]
        p_flood = 1.0 - float(u["probs"][self.classes.index("no_flood")])

        # 2. Text
        t = text_analysis.analyse(text)

        # 3. Forensics
        h = forensics.phash(img)
        dup = forensics.find_duplicate(h, known_hashes)
        old, age_h = forensics.photo_age_flag(img, report_time)
        ai_score = self.ai_detector.score(img)

        # 4. Decision
        reasons = []
        if dup:
            reasons.append(f"Same photo as report #{dup[0]} (pHash distance {dup[1]})")
        if old:
            reasons.append(f"Photo taken {age_h} h before report (EXIF)")
        if ai_score is not None and ai_score > 0.5:
            reasons.append(f"Possible AI-generated image (score {ai_score:.2f})")
        if u["norm_entropy"] > config.MAX_NORM_ENTROPY:
            reasons.append(f"Model unsure (normalised entropy {u['norm_entropy']:.2f})")
        if t["text_depth"] and severity != "no_flood":
            order = config.CLASSES  # severity order, independent of checkpoint class order
            gap = abs(order.index(t["text_depth"]) - order.index(severity))
            if gap >= 2:
                reasons.append(f"Text says '{t['text_depth']}' but image looks '{severity}'")

        if severity == "no_flood" and u["confidence"] >= config.CONF_REJECT and not t["mentions_flood"]:
            status = "rejected"
            reasons.append("No flood visible in photo")
        elif reasons or u["confidence"] < config.CONF_VERIFY:
            status = "needs_review"
            if u["confidence"] < config.CONF_VERIFY and not any("unsure" in r for r in reasons):
                reasons.append(f"Low confidence ({u['confidence']:.2f})")
        else:
            status = "verified"

        result = {
            "status": status,
            "severity": severity,
            "confidence": round(u["confidence"], 3),
            "p_flood": round(p_flood, 3),
            "norm_entropy": round(u["norm_entropy"], 3),
            "mutual_info": round(u["mutual_info"], 4),
            "class_probs": {c: round(float(p), 3) for c, p in zip(self.classes, u["probs"])},
            "urgency": t["urgency"],
            "text": t,
            "phash": h,
            "duplicate_of": dup[0] if dup else None,
            "photo_age_h": age_h,
            "ai_generated_score": ai_score,
            "reasons": reasons,
            "checked_at": (report_time or datetime.now()).isoformat(timespec="seconds"),
        }
        if explain:
            with torch.enable_grad():
                cam, _ = gradcam(self.model, x.clone().requires_grad_(False), u["pred_idx"])
            result["gradcam_image"] = overlay(img, cam)
        return result
