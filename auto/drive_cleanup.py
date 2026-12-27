# 구글 드라이브 고아로이드_KO_학습결과/ 안의 필요 없는 학습 파일을 휴지통으로 옮겨요. GitHub Actions(drive-cleanup.yml)에서 실행돼요.
#   python auto/drive_cleanup.py "이어서_학습용/Goa_ko_acoustic/model_ckpt_steps_30000.ckpt" "Goaloid_KO.zip"
# - 지우지 않고 드라이브 휴지통으로만 옮겨요 (30일 안에는 되살릴 수 있음). 공간은 휴지통을 비워야 돌아와요.
# - 배포에 쓰는 음원, 초대 코드, 자동 학습 기록 폴더는 지우지 않아요.
# 필요한 GitHub Secrets: GDRIVE_TOKEN (자동 학습과 같은 것)
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from orchestrate import parse_token                                  # noqa: E402

FOLDER = "고아로이드_KO_학습결과"
KEEP = {"Goaloid_KO_EN.zip", "결 초대 코드.txt"}                     # 배포에 쓰는 파일
KEEP_DIRS = ("자동학습/",)                                           # 자동 학습 기록


def bad(p):
    if not p or p.startswith("/") or ".." in p.split("/") or p.endswith("/"):
        return "경로가 올바르지 않음"
    if p in KEEP or p.startswith(KEEP_DIRS):
        return "배포·자동 학습에 쓰는 파일이라 지우지 않음"
    return None


def main(paths):
    conf = os.environ.get("GOA_RCLONE_CONF")                         # 시험할 때 가짜 드라이브로 바꿀 수 있음
    tmp = tempfile.mkdtemp()
    if not conf:
        tok = parse_token(os.environ.get("GDRIVE_TOKEN", ""))
        if not tok:
            print("GDRIVE_TOKEN 이 없어요")
            return 1
        conf = os.path.join(tmp, "rclone.conf")
        with open(os.open(conf, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
            f.write("[gdrive]\ntype = drive\nscope = drive.file\ntoken = " + json.dumps(tok) + "\n")
    rc = os.environ.get("GOA_RCLONE", "rclone")
    failed, freed = 0, 0
    for p in paths:
        p = p.strip()
        if not p:
            continue
        why = bad(p)
        if why:
            print(f"건너뜀: {p} — {why}")
            failed += 1
            continue
        dst = f"gdrive:{FOLDER}/{p}"
        r = subprocess.run([rc, "--config", conf, "lsjson", dst], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            items = json.loads(r.stdout) if r.returncode == 0 else []
        except ValueError:
            items = []
        if len(items) != 1 or items[0].get("IsDir"):
            print(f"못 찾음: {p} (이 토큰으로 보이지 않거나 없는 파일)")
            failed += 1
            continue
        size = items[0].get("Size", 0)
        r = subprocess.run([rc, "--config", conf, "deletefile", dst, "--drive-use-trash=true", "--retries", "5"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            print(f"실패: {p} — {r.stdout.strip()[-300:]}")
            failed += 1
        else:
            freed += size
            print(f"휴지통으로 옮김: {p} ({size / 1e6:.0f}MB)")
    print(f"합계 {freed / 1e6:.0f}MB 를 휴지통으로 옮김. 드라이브 휴지통을 비우면 공간이 돌아와요.")
    return 1 if failed else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1 and "\n" in args[0]:
        args = args[0].splitlines()
    sys.exit(main(args))
