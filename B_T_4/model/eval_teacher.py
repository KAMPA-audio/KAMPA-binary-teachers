# model/eval_teacher.py
"""Mark5.3에 반입할 best_teacher_*를 클립 단위로 직접 평가한다."""

import argparse
import csv
import hashlib
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
for path in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "utils"),
             os.path.join(PROJECT_ROOT, "vild"), os.path.join(PROJECT_ROOT, "shared_vild")):
    if path not in sys.path:
        sys.path.append(path)

from teacher_train import LabeledAudioDataset, custom_collate, _clip_log_probs, _in_split, _resolve_csv_path
from vild_config import AudioViLDConfig
from vild_model import ViLDTextHead, build_teacher_encoder
from vild_parser_teacher import AudioParser
from checkpoint_utils import load_checkpoint, resolve_state_dict


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _provenance_differences(left, right):
    """Return every provenance field whose value differs between checkpoints."""
    return {
        key: (left.get(key), right.get(key))
        for key in sorted(set(left) | set(right))
        if left.get(key) != right.get(key)
    }


def _allow_stateless_classifier_epoch_mismatch(differences, classifier_ckpt):
    """Allow a stale epoch tag only when the classifier has no learned state."""
    classifier_state = classifier_ckpt.get("classifier_state_dict")
    return (
        set(differences) == {"best_epoch"}
        and classifier_state is not None
        and len(classifier_state) == 0
    )


def _validate_pair(encoder_ckpt, classifier_ckpt, config):
    required = {"run_id", "classes", "target_class", "clip_aggregation",
                "dataset_index_sha256", "audio_manifest_sha256", "text_anchor_sha256"}
    ep = encoder_ckpt.get("provenance") or {}
    cp = classifier_ckpt.get("provenance") or {}
    missing = sorted(required - set(ep)) + sorted(required - set(cp))
    if missing:
        raise RuntimeError(f"[ERROR] 새 teacher provenance 필드가 없습니다: {missing}")
    differences = _provenance_differences(ep, cp)
    if differences:
        if _allow_stateless_classifier_epoch_mismatch(differences, classifier_ckpt):
            print(
                "[WARN] stateless classifier의 best_epoch provenance만 다릅니다. "
                f"encoder epoch {ep.get('best_epoch')}을 사용합니다 "
                f"(classifier={cp.get('best_epoch')})."
            )
        else:
            raise RuntimeError(
                "[ERROR] encoder/classifier provenance가 다릅니다: "
                f"{differences}"
            )
    classes = list(config.get_classes_for_text_prompts())
    if ep["classes"] != classes or ep["target_class"] != classes[0]:
        raise RuntimeError(f"[ERROR] 클래스 순서 불일치: checkpoint={ep['classes']}, config={classes}")
    if ep["clip_aggregation"] != "mean_probability":
        raise RuntimeError(f"[ERROR] 지원하지 않는 clip aggregation: {ep['clip_aggregation']}")
    ee = encoder_ckpt.get("text_embeddings")
    ce = classifier_ckpt.get("text_embeddings")
    if ee is None or ce is None or not torch.equal(ee, ce):
        raise RuntimeError("[ERROR] encoder/classifier text anchor가 없거나 서로 다릅니다.")
    anchor_sha = hashlib.sha256(ce.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if anchor_sha != ep["text_anchor_sha256"]:
        raise RuntimeError("[ERROR] text anchor SHA256가 provenance와 다릅니다.")
    return ep, ce


def _metrics(y_true, y_pred, n_classes):
    accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    ps, rs, fs = [], [], []
    for cls in range(n_classes):
        tp = sum(a == cls and b == cls for a, b in zip(y_true, y_pred))
        fp = sum(a != cls and b == cls for a, b in zip(y_true, y_pred))
        fn = sum(a == cls and b != cls for a, b in zip(y_true, y_pred))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        ps.append(p); rs.append(r); fs.append(f)
    return {
        "Accuracy": accuracy,
        "Macro Precision": sum(ps) / n_classes,
        "Macro Recall": sum(rs) / n_classes,
        "Macro F1": sum(fs) / n_classes,
    }


def evaluate_teacher(mark_version):
    config = AudioViLDConfig(mark_version=mark_version)
    device = config.device
    encoder_path = os.path.join(BASE_DIR, f"best_teacher_encoder_{mark_version}.pth")
    classifier_path = os.path.join(BASE_DIR, f"best_teacher_classifier_{mark_version}.pth")
    encoder_ckpt = load_checkpoint(encoder_path, map_location=device)
    classifier_ckpt = load_checkpoint(classifier_path, map_location=device)
    provenance, text_emb = _validate_pair(encoder_ckpt, classifier_ckpt, config)

    encoder = build_teacher_encoder(config).to(device)
    encoder.load_state_dict(resolve_state_dict(encoder_ckpt, "model_state_dict"))
    classifier = ViLDTextHead(config).to(device)
    classifier.load_state_dict(resolve_state_dict(classifier_ckpt, "classifier_state_dict"))
    encoder.eval(); classifier.eval()
    text_emb = text_emb.to(device)

    csv_path = _resolve_csv_path(mark_version)
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = [(row["path"], row["label"]) for row in csv.DictReader(handle)]
    val_rows = [(path, label) for path, label in rows if _in_split(path, "val")]
    if not val_rows:
        raise RuntimeError("[ERROR] val split이 비었습니다.")
    dataset = LabeledAudioDataset(val_rows, AudioParser(config, segment_mode=True), config)
    loader = DataLoader(dataset, batch_size=int(getattr(config, "teacher_batch_clips", 2)),
                        shuffle=False, collate_fn=custom_collate)

    label_map = config.get_target_label_map()
    classes = config.get_classes_for_text_prompts()
    y_true, y_pred, output_rows = [], [], []
    with torch.no_grad():
        for mel_batch, labels, paths in loader:
            batch_size, n_segments = mel_batch.shape[:2]
            logits = classifier(encoder(mel_batch.to(device).flatten(0, 1)), text_emb)
            probabilities = _clip_log_probs(logits, batch_size, n_segments).exp()
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError("[ERROR] teacher 평가 확률에 NaN/Inf가 있습니다.")
            predictions = (probabilities[:, 0] < 0.5).long()
            for path, label, pred, probs in zip(paths, labels, predictions.cpu().tolist(), probabilities.cpu().tolist()):
                true = label_map[label]
                y_true.append(true); y_pred.append(pred)
                output_rows.append({
                    "path": path, "true_label": label, "predicted_label": classes[pred],
                    f"prob_{classes[0]}": probs[0], f"prob_{classes[1]}": probs[1],
                })

    if len(y_true) != len(val_rows):
        raise RuntimeError(f"[ERROR] val 처리 수 불일치: {len(y_true)}/{len(val_rows)}")
    metrics = _metrics(y_true, y_pred, len(classes))
    result = {
        "mark_version": mark_version,
        "split": "val",
        "decision_threshold": 0.5,
        "clip_aggregation": "mean_probability",
        "classes": list(classes),
        "n_samples": len(y_true),
        "metrics": metrics,
        "teacher_run_id": provenance["run_id"],
        "encoder_sha256": _sha256(encoder_path),
        "classifier_sha256": _sha256(classifier_path),
        "dataset_index_sha256": provenance["dataset_index_sha256"],
        "audio_manifest_sha256": provenance["audio_manifest_sha256"],
    }
    plot_dir = os.path.join(PROJECT_ROOT, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    json_path = os.path.join(plot_dir, f"teacher_val_metrics_{mark_version}.json")
    csv_out = os.path.join(plot_dir, f"teacher_val_predictions_{mark_version}.csv")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    with open(csv_out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_rows[0].keys())
        writer.writeheader(); writer.writerows(output_rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mark_version", required=True)
    args = ap.parse_args()
    raise SystemExit(evaluate_teacher(args.mark_version))

