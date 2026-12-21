# model/teacher_train.py

"""
[Deprecated: dataset_index 전체를 random_split(80/20)으로 나누던 방식]
# full_dataset = LabeledAudioDataset(file_label_list, parser, config)
# val_size = max(1, int(0.2 * len(full_dataset)))
# train_size = len(full_dataset) - val_size
# train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], ...)
"""
import os
import sys
import csv
import hashlib
import json
import math
import shutil
import tempfile
import uuid
import torch
import torch.optim as optim
import torch.nn.functional as F
import torchaudio.functional as AF
from torch.utils.data import Dataset, DataLoader
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))            # model/
PROJECT_ROOT = os.path.dirname(BASE_DIR)                         # mark4.x/
UTILS_DIR = os.path.join(PROJECT_ROOT, "utils")
VILD_DIR = os.path.join(PROJECT_ROOT, "vild")
for p in (PROJECT_ROOT, UTILS_DIR, VILD_DIR):
    if p not in sys.path:
        sys.path.append(p)

from vild_config import AudioViLDConfig
from vild_model import SimpleAudioEncoder, ViLDTextHead, build_teacher_encoder
from vild_parser_teacher import AudioParser
from vild_losses import ViLDLosses
from seed_utils import set_seed
SHARED_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "shared_vild"))
if SHARED_DIR not in sys.path:
    sys.path.append(SHARED_DIR)
from checkpoint_utils import load_checkpoint, save_checkpoint

def _resolve_csv_path(mark_version: str) -> str:
    candidates = [
        os.path.join(PROJECT_ROOT, f"dataset_index_{mark_version}.csv"),
        os.path.join(BASE_DIR, f"dataset_index_{mark_version}.csv"),
        os.path.join(PROJECT_ROOT, "preprocessing", f"dataset_index_{mark_version}.csv"),
        os.path.join(PROJECT_ROOT, "extraction", f"dataset_index_{mark_version}.csv"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"[ERROR] dataset_index CSV not found for {mark_version}")

def _in_split(path: str, split: str) -> bool:
    p = path.replace("\\", "/")  # 현재 in_split은 ‘/data/{split}/’ 외에 ‘/data/{split}’도 허용 -> ‘/data/train_heavy_impact/’ 같은 확장 폴더가 있어도 train으로 포함가능.
    return f"/data/{split}/" in p or p.endswith(f"/data/{split}") or f"/data/{split}_" in p

class LabeledAudioDataset(Dataset):
    """
    클립 하나를 학습 샘플 하나로 유지한다.

    Mark5.3은 전문가별 세그먼트 확률을 평균해 클립을 판정하므로 교사도 같은
    집계 목표로 학습해야 한다. 파싱 실패나 세그먼트 수 불일치는 조용히 건너뛰지
    않고 학습 전에 중단한다.
    """
    def __init__(self, file_label_list, parser, config):
        self.samples = []
        self.parser = parser
        self.config = config
        valid_labels = set(config.get_classes_for_text_prompts())

        errors = []
        expected_segments = int(getattr(config, "max_segments", 5))
        for path, label in file_label_list:
            if label not in valid_labels:
                errors.append(f"등록되지 않은 라벨 {label!r}: {path}")
                continue
            try:
                segments = [seg for seg in self.parser.load_and_segment(path)
                            if isinstance(seg, torch.Tensor)]
            except Exception as e:
                errors.append(f"파싱 예외 {path}: {type(e).__name__}: {e}")
                continue
            if len(segments) != expected_segments:
                errors.append(f"세그먼트 {len(segments)}/{expected_segments}: {path}")
                continue
            self.samples.append((torch.stack(segments, dim=0), label, path))

        if errors:
            preview = "\n".join(errors[:20])
            more = f"\n... 외 {len(errors) - 20}건" if len(errors) > 20 else ""
            raise RuntimeError(f"[ERROR] 데이터 검증 실패 {len(errors)}건:\n{preview}{more}")
        if not self.samples:
            raise RuntimeError("[ERROR] 유효한 오디오 클립이 0개입니다.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def custom_collate(batch):
    mels, labels, paths = zip(*batch)
    mels = torch.stack(mels, dim=0)
    return mels, labels, paths

def _spec_augment(mel, freq_mask_param=12, time_mask_param=20):
    """
    [추가 2026-07-13 / teacher 강화] SpecAugment(주파수/시간 마스킹) — teacher 학습 배치 전용.
    샘플마다 주파수 밴드 1개 + 시간 구간 1개를 무작위 폭으로 가린다. 마스킹 값은 해당 샘플의
    최솟값(dB 스펙트로그램의 최저 = 무음)이라 '0으로 채우면 중간 에너지가 되어버리는' 함정을 피함.
    val/eval 경로에는 적용하지 않는다(clean 평가 유지).
    """
    if mel.ndim != 4:
        raise ValueError(f"SpecAugment 입력은 [N,C,M,T]여야 합니다: {tuple(mel.shape)}")
    base = mel[:, :1].clone()
    B, _, n_mels, n_time = base.shape
    for i in range(B):
        fill = base[i].min()
        f = int(torch.randint(0, freq_mask_param + 1, (1,)).item())
        if f > 0 and n_mels > f:
            f0 = int(torch.randint(0, n_mels - f, (1,)).item())
            base[i, :, f0:f0 + f, :] = fill
        t = int(torch.randint(0, time_mask_param + 1, (1,)).item())
        if t > 0 and n_time > t:
            t0 = int(torch.randint(0, n_time - t, (1,)).item())
            base[i, :, :, t0:t0 + t] = fill
    if mel.shape[1] == 1:
        return base
    if mel.shape[1] != 3:
        raise ValueError(f"mel_delta는 3채널이어야 합니다: {tuple(mel.shape)}")
    delta1 = AF.compute_deltas(base)
    delta2 = AF.compute_deltas(delta1)
    out = torch.cat([base, delta1, delta2], dim=1)
    if not torch.isfinite(out).all():
        raise FloatingPointError("[ERROR] SpecAugment 결과에 NaN/Inf가 있습니다.")
    return out


def _spec_augment_run3(mel, freq_mask_param=12, time_mask_param=20):
    """[추가 2026-10-22 / B0] 3차 교사(_run3_20260923, 커밋 ce91e92 의 teacher_train.py)의 SpecAugment 를 그대로 둔 것.
    세 채널(log-mel·delta·delta-delta)을 모두 그 샘플의 최솟값으로 가린다. 3차 교사를 재현하는 대비판(--recipe run3)에서만 쓴다."""
    out = mel.clone()
    B, _, n_mels, n_time = out.shape
    for i in range(B):
        fill = out[i].min()
        f = int(torch.randint(0, freq_mask_param + 1, (1,)).item())
        if f > 0 and n_mels > f:
            f0 = int(torch.randint(0, n_mels - f, (1,)).item())
            out[i, :, f0:f0 + f, :] = fill
        t = int(torch.randint(0, time_mask_param + 1, (1,)).item())
        if t > 0 and n_time > t:
            t0 = int(torch.randint(0, n_time - t, (1,)).item())
            out[i, :, :, t0:t0 + t] = fill
    return out


class SegmentSamples(Dataset):
    """[추가 2026-10-22 / B0] 클립을 조각 5개로 풀어 조각 하나를 학습 샘플 하나로 둔다(3차 방식).
    조각마다 클립 라벨을 그대로 붙이고, DataLoader 가 여러 클립의 조각을 섞어 배치를 만든다."""
    def __init__(self, clip_dataset):
        self.samples = [(seg, label, path) for segs, label, path in clip_dataset.samples for seg in segs]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _clip_log_probs(logits, batch_size, n_segments):
    """세그먼트 softmax 확률의 산술평균을 안정적인 log 공간에서 계산한다."""
    logits = logits.reshape(batch_size, n_segments, -1)
    return torch.logsumexp(F.log_softmax(logits, dim=-1), dim=1) - math.log(n_segments)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dataset_identity(csv_path, split_rows):
    """CSV 내용과 split별 (경로, 라벨, 음원 SHA256)으로 데이터 release를 식별한다."""
    entries = []
    missing = []
    for split, rows in split_rows.items():
        for path, label in sorted(rows):
            if not os.path.isfile(path):
                missing.append(path)
                continue
            entries.append({"split": split, "path": path.replace("\\", "/"),
                            "label": label, "sha256": _sha256_file(path)})
    if missing:
        preview = "\n".join(missing[:20])
        raise FileNotFoundError(f"[ERROR] 인덱스의 음원 파일 누락 {len(missing)}건:\n{preview}")
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "dataset_index_sha256": _sha256_file(csv_path),
        "audio_manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "split_counts": {name: len(rows) for name, rows in split_rows.items()},
    }

def train_teacher(seed_value=42, mark_version="mark4.1", recipe="clip_mean"):
    """recipe: "clip_mean"(10-22 클립 평균 손실) | "run3"(3차 방식 대비판 B0: 조각 단위 손실 · 조각 8개 배치 · 3차 SpecAugment)."""
    if recipe not in ("clip_mean", "run3"):
        raise ValueError(f"[ERROR] 알 수 없는 recipe: {recipe}")
    set_seed(seed_value)
    config = AudioViLDConfig(mark_version=mark_version)
    parser = AudioParser(config, segment_mode=True)
    device = config.device

    csv_path = _resolve_csv_path(mark_version)
    all_list = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_list.append((row["path"], row["label"]))

    # 학습/검증을 파일 경로 split으로 엄격 분리
    train_list = [(p, l) for (p, l) in all_list if _in_split(p, "train")]
    val_list   = [(p, l) for (p, l) in all_list if _in_split(p, "val")]
    if not train_list or not val_list:
        raise RuntimeError(f"[ERROR] 빈 split: train={len(train_list)}, val={len(val_list)}")
    known = len(train_list) + len(val_list) + sum(_in_split(p, "test") for p, _ in all_list)
    if known != len(all_list):
        raise RuntimeError(f"[ERROR] split을 판별할 수 없는 인덱스 행: {len(all_list) - known}개")

    data_identity = _dataset_identity(csv_path, {"train": train_list, "val": val_list})
    run_id = str(uuid.uuid4())
    code_sha256 = _sha256_file(__file__)

    train_dataset = LabeledAudioDataset(train_list, parser, config)
    val_dataset   = LabeledAudioDataset(val_list, parser, config)

    batch_clips = int(getattr(config, "teacher_batch_clips", 2))
    if batch_clips < 1:
        raise ValueError("[ERROR] teacher_batch_clips는 1 이상이어야 합니다.")
    batch_size = batch_clips
    if recipe == "run3":
        # [B0] 3차와 같이 조각을 샘플로 풀고 조각 8개씩 배치를 만든다(한 번 갱신에 정답 8개).
        train_dataset, val_dataset = SegmentSamples(train_dataset), SegmentSamples(val_dataset)
        batch_size = int(getattr(config, "teacher_batch_segments", 8))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  collate_fn=custom_collate)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, collate_fn=custom_collate)

    # [수정 2026-07-13 / teacher 강화] student와 같은 초경량 인코더 대신 teacher 전용 대형
    # 인코더 사용(config.use_large_teacher_encoder). extract_soft_labels.py도 같은 팩토리를
    # 쓰므로 체크포인트 구조가 항상 일치한다.
    teacher_encoder = build_teacher_encoder(config).to(device)
    teacher_classifier = ViLDTextHead(config).to(device)
    n_params = sum(p.numel() for p in teacher_encoder.parameters())
    print(f"[INFO] Teacher encoder: {type(teacher_encoder).__name__} ({n_params:,} params)")
    # [수정 2026-07-12 / 가설6] weight_decay 추가(기존 0). teacher가 val best를 epoch 5에
    # 찍고 곧장 과적합(train down/val up)하던 실측에 대한 L2 정규화 처방.
    optimizer = optim.Adam(list(teacher_encoder.parameters()) + list(teacher_classifier.parameters()),
                           lr=config.learning_rate,
                           weight_decay=getattr(config, "weight_decay", 0.0))
    # [추가 2026-07-13 / teacher 강화] LR 스케줄(student에는 이미 있고 teacher에는 없었음).
    # 고정 LR이 val 요동(0.52~0.62)의 한 원인 -> val loss 정체 시 절반으로.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=getattr(config, "teacher_lr_factor", 0.5),
        patience=getattr(config, "teacher_lr_patience", 3),
    )
    use_specaug = getattr(config, "teacher_spec_augment", False)
    loss_fn = ViLDLosses(config)

    print(f"[INFO] Teacher training started for {mark_version} on {device} | recipe={recipe}"
          + (f" | segments/batch={batch_size} (조각 단위 손실)" if recipe == "run3" else
             f" | clips/batch={batch_clips}, segments/clip={config.max_segments}, "
             f"encoder_batch<={batch_clips * config.max_segments}")
          + (f" | SpecAugment on (F<={getattr(config,'teacher_freq_mask_param',12)},"
             f" T<={getattr(config,'teacher_time_mask_param',20)})" if use_specaug else ""))
    best_val = float('inf')
    best_epoch = 0
    best_provenance = None
    staging_dir = tempfile.mkdtemp(prefix=f"{mark_version}_teacher_best_")
    staged_encoder_path = os.path.join(staging_dir, "best_teacher_encoder.pth")
    staged_classifier_path = os.path.join(staging_dir, "best_teacher_classifier.pth")
    # [수정 2026-07-11] patience=2 하드코딩 -> config.teacher_patience(기본 10)로 변경.
    # num_epochs=80까지 돌 수 있는데 val loss가 한 번만 반등해도 5epoch 안에 조기종료되어,
    # teacher가 제대로 수렴하기 전에 학습이 끝나버리는 버그였음(실측: mark4.8이 5epoch에서 멈춤).
    patience, wait = getattr(config, "teacher_patience", 10), 0
    train_hist, val_hist = [], []

    text_emb = config.get_class_text_embeddings().to(device)
    label_map = config.get_target_label_map()
    for epoch in range(config.num_epochs):
        teacher_encoder.train(); teacher_classifier.train()
        total = 0.0
        n_seen = 0
        for mel_batch, label_batch, _ in train_loader:
            mel_batch = mel_batch.to(device)
            targets = torch.tensor([label_map[l] for l in label_batch], dtype=torch.long).to(device)
            if recipe == "run3":
                # [B0] 조각 하나 = 샘플 하나, 조각마다 클립 라벨로 CE(3차와 같다)
                batch_size = mel_batch.shape[0]
                mel = mel_batch
                if use_specaug:
                    mel = _spec_augment_run3(
                        mel,
                        freq_mask_param=getattr(config, "teacher_freq_mask_param", 12),
                        time_mask_param=getattr(config, "teacher_time_mask_param", 20),
                    )
                logits = teacher_classifier(teacher_encoder(mel), text_emb)
                loss = loss_fn.compute_text_loss(logits, targets)
            else:
                batch_size, n_segments = mel_batch.shape[:2]
                mel = mel_batch.flatten(0, 1)

                if use_specaug:
                    mel = _spec_augment(
                        mel,
                        freq_mask_param=getattr(config, "teacher_freq_mask_param", 12),
                        time_mask_param=getattr(config, "teacher_time_mask_param", 20),
                    )

                region = teacher_encoder(mel)
                logits = teacher_classifier(region, text_emb)
                clip_log_probs = _clip_log_probs(logits, batch_size, n_segments)
                loss = loss_fn.compute_text_loss(clip_log_probs, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("[ERROR] teacher train loss가 NaN/Inf입니다.")

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * batch_size
            n_seen += batch_size
        if n_seen != len(train_dataset):
            raise RuntimeError(f"[ERROR] train 처리 수 불일치: {n_seen}/{len(train_dataset)}")
        tr = total / n_seen; train_hist.append(tr)

        teacher_encoder.eval(); teacher_classifier.eval()
        total = 0.0
        n_seen = 0
        with torch.no_grad():
            for mel_batch, label_batch, _ in val_loader:
                mel_batch = mel_batch.to(device)
                targets = torch.tensor([label_map[l] for l in label_batch], dtype=torch.long).to(device)
                if recipe == "run3":
                    batch_size = mel_batch.shape[0]
                    logits = teacher_classifier(teacher_encoder(mel_batch), text_emb)
                    loss = loss_fn.compute_text_loss(logits, targets)
                    clip_log_probs = torch.log_softmax(logits, dim=1)       # 유한성 검사용
                else:
                    batch_size, n_segments = mel_batch.shape[:2]
                    mel = mel_batch.flatten(0, 1)
                    region = teacher_encoder(mel)
                    logits = teacher_classifier(region, text_emb)
                    clip_log_probs = _clip_log_probs(logits, batch_size, n_segments)
                    loss = loss_fn.compute_text_loss(clip_log_probs, targets)
                if not torch.isfinite(loss) or not torch.isfinite(clip_log_probs).all():
                    raise FloatingPointError("[ERROR] teacher val loss/log probability가 NaN/Inf입니다.")
                total += loss.item() * batch_size
                n_seen += batch_size
        if n_seen != len(val_dataset) or n_seen == 0:
            raise RuntimeError(f"[ERROR] val 처리 수 불일치 또는 빈 검증셋: {n_seen}/{len(val_dataset)}")
        vl = total / n_seen; val_hist.append(vl)
        print(f"[Epoch {epoch+1}] Train {tr:.4f} | Val {vl:.4f}")

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(vl)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != prev_lr:
            print(f"[LR] {prev_lr:g} -> {new_lr:g} (val={vl:.6f})")

        if vl < best_val:
            best_val = vl; wait = 0
            best_epoch = epoch + 1
            provenance = {
                **data_identity,
                "run_id": run_id,
                "seed": seed_value,
                "best_epoch": epoch + 1,
                "target_class": config.get_classes_for_text_prompts()[0],
                "classes": list(config.get_classes_for_text_prompts()),
                "clip_aggregation": "mean_probability",
                "text_anchor_sha256": hashlib.sha256(
                    text_emb.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                "teacher_train_sha256": code_sha256,
                "teacher_recipe": recipe,
                "train_objective": "segment" if recipe == "run3" else "clip_mean",
            }
            best_provenance = dict(provenance)
            save_checkpoint(
                staged_encoder_path,
                model_type="teacher_encoder",
                mark_version=mark_version,
                model_state=teacher_encoder.state_dict(),
                text_embeddings=text_emb.detach().cpu(),
                config=config,
                provenance=provenance,
            )
            save_checkpoint(
                staged_classifier_path,
                model_type="teacher_classifier",
                mark_version=mark_version,
                classifier_state=teacher_classifier.state_dict(),
                text_embeddings=text_emb.detach().cpu(),
                config=config,
                provenance=provenance,
            )
            print("[INFO] Improved. Staged best teacher on local disk.")
        else:
            wait += 1
            if wait >= patience:
                print("[INFO] Early stopping."); break

    if best_provenance is None:
        raise RuntimeError("[ERROR] 저장할 best teacher가 없습니다.")

    # Google Drive의 같은 파일을 epoch마다 반복 덮어쓰면 비동기 writeback 순서가
    # 뒤집힐 수 있다. 학습 중에는 로컬 staging 파일만 갱신하고, 종료 후 best pair를
    # canonical Drive 경로에 각각 한 번만 반영한다.
    encoder_path = os.path.join(BASE_DIR, f"best_teacher_encoder_{mark_version}.pth")
    classifier_path = os.path.join(BASE_DIR, f"best_teacher_classifier_{mark_version}.pth")
    shutil.copyfile(staged_encoder_path, encoder_path)
    shutil.copyfile(staged_classifier_path, classifier_path)
    os.sync()

    # 다음 subprocess(eval_teacher.py)를 시작하기 전에 실제 Drive 경로를 다시 읽어
    # pair provenance와 text anchor가 같은지 fail-fast 검증한다.
    saved_encoder = load_checkpoint(encoder_path, map_location="cpu")
    saved_classifier = load_checkpoint(classifier_path, map_location="cpu")
    if saved_encoder.get("provenance") != best_provenance:
        raise RuntimeError("[ERROR] 저장된 encoder provenance가 best와 다릅니다.")
    if saved_classifier.get("provenance") != best_provenance:
        raise RuntimeError("[ERROR] 저장된 classifier provenance가 best와 다릅니다.")
    if not torch.equal(saved_encoder.get("text_embeddings"),
                       saved_classifier.get("text_embeddings")):
        raise RuntimeError("[ERROR] 저장된 encoder/classifier text anchor가 다릅니다.")
    shutil.rmtree(staging_dir, ignore_errors=True)
    print("[INFO] Promoted and verified best teacher checkpoint pair.")

    # 최종 체크포인트
    save_checkpoint(
        os.path.join(BASE_DIR, f"teacher_checkpoint_{mark_version}.pt"),
        model_type="teacher_full",
        mark_version=mark_version,
        model_state=teacher_encoder.state_dict(),
        classifier_state=teacher_classifier.state_dict(),
        text_embeddings=text_emb.detach().cpu(),
        config=config,
        provenance={
            **data_identity,
            "run_id": run_id,
            "seed": seed_value,
            "best_epoch": best_epoch,
            "target_class": config.get_classes_for_text_prompts()[0],
            "classes": list(config.get_classes_for_text_prompts()),
            "clip_aggregation": "mean_probability",
            "text_anchor_sha256": hashlib.sha256(
                text_emb.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            "teacher_train_sha256": code_sha256,
            "teacher_recipe": recipe,
            "train_objective": "segment" if recipe == "run3" else "clip_mean",
        },
    )

    # 손실 그래프
    plots = os.path.join(PROJECT_ROOT, "plots"); os.makedirs(plots, exist_ok=True)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,5)); plt.plot(train_hist, label='Train'); plt.plot(val_hist, label='Val')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Teacher Loss'); plt.legend(); plt.grid(True); plt.tight_layout()
    out_png = os.path.join(plots, f"loss_curve_teacher_train_val_{mark_version}.png")
    plt.savefig(out_png); print("[INFO] Loss curve saved:", out_png)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mark_version", type=str, required=True)
    parser.add_argument("--recipe", type=str, default="clip_mean", choices=["clip_mean", "run3"],
                        help="run3 = 3차 방식 대비판(B0): 조각 단위 손실 · 조각 8개 배치 · 3차 SpecAugment")
    args = parser.parse_args()
    train_teacher(seed_value=42, mark_version=args.mark_version, recipe=args.recipe)
    
