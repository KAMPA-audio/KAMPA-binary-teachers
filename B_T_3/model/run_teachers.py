# model/run_teachers.py
"""Mark5.3용 교사만 학습하고 실제 반입 가중치를 검증한다."""

import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mark_version", required=True)
    ap.add_argument("--recipe", default="clip_mean", choices=["clip_mean", "run3"])
    args = ap.parse_args()
    steps = [
        [sys.executable, "-u", os.path.join(BASE_DIR, "teacher_train.py"), "--mark_version", args.mark_version,
         "--recipe", args.recipe],
        [sys.executable, "-u", os.path.join(BASE_DIR, "eval_teacher.py"), "--mark_version", args.mark_version],
    ]
    for command in steps:
        completed = subprocess.run(command)
        if completed.returncode != 0:
            print(f"[ERROR] teacher 단계 실패({completed.returncode}): {' '.join(command)}", file=sys.stderr)
            return completed.returncode
    print("[완료] teacher 학습과 val 검증이 모두 성공했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

