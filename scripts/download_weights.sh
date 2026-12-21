#!/usr/bin/env bash
# Download the trained teachers from the KAMPA release and check their SHA-256.
#   B_T_<n>/model/mn10_teacher_<id>.pt                               mn10 teacher
#   B_T_<n>/model/best_teacher_{encoder,classifier}_<id>.pth          segment teacher (B0)
#   B_T_<n>/weights/mn10_as_mAP_471.pt                               EfficientAT mn10 AudioSet weights (third party,
#                                                                    EfficientAT release v0.0.1), needed to train an mn10 teacher
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${KAMPA_RELEASE:-v1.0.0}"
BASE="https://github.com/KAMPA-audio/KAMPA/releases/download/$TAG"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for asset in kampa_mn10_teachers.zip kampa_segment_teachers.zip SHA256SUMS; do
  curl -fL --retry 3 -o "$tmp/$asset" "$BASE/$asset"
done
unzip -o -q "$tmp/kampa_mn10_teachers.zip" -d "$tmp/unpacked"
unzip -o -q "$tmp/kampa_segment_teachers.zip" -d "$tmp/unpacked"
grep -E '  resources/(mn10_teacher|best_teacher_(encoder|classifier))_mark4\.[1-8]\.pt' "$tmp/SHA256SUMS" > "$tmp/teachers.sha256"
[ "$(wc -l < "$tmp/teachers.sha256")" -eq 24 ] || { echo "[STOP] expected 24 teacher files in SHA256SUMS" >&2; exit 1; }
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$tmp/unpacked" && sha256sum -c --quiet "$tmp/teachers.sha256")
else
  (cd "$tmp/unpacked" && shasum -a 256 -c --quiet "$tmp/teachers.sha256")
fi
curl -fL --retry 3 -o "$tmp/mn10_as_mAP_471.pt" \
  https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt
echo "0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e  mn10_as_mAP_471.pt" > "$tmp/pretrained.sha256"
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$tmp" && sha256sum -c --quiet pretrained.sha256)
else
  (cd "$tmp" && shasum -a 256 -c --quiet pretrained.sha256)
fi
for i in 1 2 3 4 5 6 7 8; do
  mkdir -p "B_T_$i/model" "B_T_$i/weights"
  for f in mn10_teacher_mark4.$i.pt best_teacher_encoder_mark4.$i.pth best_teacher_classifier_mark4.$i.pth; do
    cp "$tmp/unpacked/resources/$f" "B_T_$i/model/$f"
  done
  cp "$tmp/mn10_as_mAP_471.pt" "B_T_$i/weights/mn10_as_mAP_471.pt"
done
echo "[OK] 8 mn10 teachers, 16 segment-teacher files and the EfficientAT mn10 weights are in place."
