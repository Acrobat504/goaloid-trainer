# 완성된 고아로이드를 "결" 앱용으로 바꿔 이 저장소의 Releases 에 올려요. GitHub Actions(publish-voice.yml)에서 실행돼요.
#   python auto/publish_voice.py --source Goaloid_KO_EN.zip     드라이브에 있는 음원을 골라서 배포 (사람이 버튼을 눌렀을 때)
#   python auto/publish_voice.py --auto                         자동 학습이 끝났으면 그 결과를 배포 (첫 배포를 손으로 한 뒤부터만 동작)
# 하는 일
#   1) 구글 드라이브 고아로이드_KO_학습결과/ 에서 음원 zip 을 받음
#   2) 같은 폴더의 "결 초대 코드.txt" 를 읽음. 없으면 새 코드를 만들어 저장함
#   3) tools/gyeol_pack.py 로 앱용으로 바꾸고 코드로 잠금
#   4) voice-<날짜> 이름으로 Release 를 만듦 → 앱이 voice.json 을 보고 바뀐 파일만 받아 감
# 이 저장소와 실행 기록은 공개라서 초대 코드는 어디에도 출력하지 않아요. 코드는 드라이브에만 있어요.
# 필요한 GitHub Secrets: GDRIVE_TOKEN (자동 학습과 같은 것)
import argparse, contextlib, datetime, hashlib, json, os, re, secrets, shutil, subprocess, sys, tempfile, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from orchestrate import parse_token                                  # noqa: E402

REPO = os.environ.get("GITHUB_REPOSITORY", "Acrobat504/goaloid-trainer")
FOLDER = "고아로이드_KO_학습결과"
CODE_NAME = "결 초대 코드.txt"
VOCODER = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
VOCODER_URL = f"https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/{VOCODER}.oudep"
VOCODER_SHA = "ba7d43142d41f6900c8264b5662ca7125a50feb8760bb8b9615c61a8f5e6902e"
LETTERS = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"                          # 헷갈리는 0 O 1 I 는 뺌
CODE_TEXT = """결 고아로이드 초대 코드

{code}

이 코드를 아는 사람만 결에서 고아로이드를 받을 수 있습니다.
같이 쓸 사람에게 위 코드 한 줄만 보내 주세요. 공개된 곳에는 올리지 마세요.

코드를 바꾸려면 위 코드를 지우고 영어 글자와 숫자로 20자 이상을 새로 적은 뒤 저장하세요.
다음 배포부터 새 코드로 잠깁니다. 이미 받은 사람의 음원은 그대로 남습니다.
이 파일을 지우면 다음 배포 때 새 코드가 만들어집니다.
"""


def stop(msg):
    print("배포하지 않음:", msg, flush=True)
    sys.exit(1)


def run(cmd, what, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if r.returncode:
        stop(f"{what} 실패\n{r.stdout.strip()[-800:]}")
    return r.stdout


class Drive:
    def __init__(self, tmp):
        self.conf = os.environ.get("GOA_RCLONE_CONF")                 # 시험할 때 가짜 드라이브로 바꿀 수 있음
        if self.conf:
            return
        tok = parse_token(os.environ.get("GDRIVE_TOKEN", ""))
        if not tok:
            stop("저장소 Settings → Secrets and variables → Actions 에 GDRIVE_TOKEN 이 없어요. README 의 '처음 한 번 설정' 을 봐 주세요")
        self.conf = os.path.join(tmp, "rclone.conf")
        with open(os.open(self.conf, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
            f.write("[gdrive]\ntype = drive\nscope = drive.file\ntoken = " + json.dumps(tok) + "\n")

    def rc(self, what, *args):
        return run(["rclone", "--config", self.conf, *args, "--retries", "5"], what)

    def names(self, sub=""):
        return self.rc("드라이브 폴더 읽기", "lsf", "--files-only", f"gdrive:{FOLDER}/{sub}").splitlines()

    def get(self, path, dst):
        self.rc(f"{path} 받기", "copyto", f"gdrive:{FOLDER}/{path}", dst)

    def put(self, src, path):
        self.rc(f"{path} 올리기", "copyto", src, f"gdrive:{FOLDER}/{path}")


def find_code(text):
    """영어 글자, 숫자, 줄표, 띄어쓰기만 있고 20자 이상인 첫 줄"""
    for line in text.lstrip("\ufeff").splitlines():
        if re.fullmatch(r"[A-Za-z0-9 \-]+", line.strip()) and len(re.sub(r"[^A-Za-z0-9]", "", line)) >= 20:
            return line.strip()
    return None


def code_file(drive, tmp):
    """드라이브의 초대 코드를 파일로 받음. 값은 돌려주지도, 출력하지도 않음"""
    p, only = os.path.join(tmp, "code.txt"), os.path.join(tmp, "code-only.txt")
    if CODE_NAME in drive.names():                                    # 폴더를 못 읽으면 여기서 멈춤 → 실수로 새 코드를 만들지 않음
        drive.get(CODE_NAME, p)
        code = find_code(open(p, encoding="utf-8", errors="replace").read())
        if not code:
            stop(f"드라이브의 '{CODE_NAME}' 에서 코드를 찾지 못했어요. 영어 글자와 숫자로 20자 이상인 줄이 하나 있어야 해요")
        print("드라이브에 있는 초대 코드로 잠가요")
    else:
        code = "-".join("".join(secrets.choice(LETTERS) for _ in range(5)) for _ in range(5))
        open(p, "w", encoding="utf-8").write(CODE_TEXT.format(code=code))
        drive.put(p, CODE_NAME)
        print(f"새 초대 코드를 만들어 드라이브 {FOLDER}/{CODE_NAME} 에 저장했어요")
    open(only, "w").write(code)
    return only


def latest():
    """마지막으로 배포한 voice.json. 아직 배포한 적이 없으면 None"""
    url = os.environ.get("GOA_LATEST", f"https://github.com/{REPO}/releases/latest/download/voice.json")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def next_version(old):
    day = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y.%m.%d")
    if not old or not old["version"].startswith(day):
        return day
    return f"{day}.{int((old['version'].split('.') + ['0'])[3]) + 1}"


def auto_source(old):
    """자동 학습이 다 끝났고 아직 배포하지 않은 결과가 있으면 그 음원의 드라이브 위치"""
    st = json.load(open(os.path.join(HERE, "state.json"), encoding="utf-8"))
    if not old:
        return print("첫 배포는 Actions 탭에서 손으로 시작해요. 그다음부터 자동으로 배포해요")
    if st.get("status") not in ("finished", "stopped"):
        return print("아직 학습이 끝나지 않았어요:", st.get("status"))
    if old.get("run") == st["run_id"]:
        return print("이미 배포한 학습 결과예요:", st["run_id"])
    name = "Goaloid_" + "_".join(x.strip().upper() for x in st["langs"].split(",")) + ".zip"
    return f"자동학습/{st['run_id']}/{name}", st["run_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--check", action="store_true", help="자동으로 배포할 것이 있으면 go=yes 만 출력")
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    old = latest()
    if a.check:
        with contextlib.redirect_stdout(sys.stderr):
            hit = auto_source(old)
        return print("go=" + ("yes" if hit else "no"))
    if a.auto:
        hit = auto_source(old)
        if not hit:
            return
        source, run_id = hit
    else:
        source = a.source.strip()
        if not source.endswith(".zip") or ".." in source or source.startswith("/"):
            stop("음원 이름은 Goaloid_KO_EN.zip 처럼 적어 주세요")
        m = re.fullmatch(r"자동학습/([^/]+)/[^/]+", source)
        run_id = m[1] if m else os.path.basename(source)
    version = next_version(old)
    tmp = tempfile.mkdtemp()
    try:
        drive = Drive(tmp)
        vb, voc, out = os.path.join(tmp, "vb.zip"), os.path.join(tmp, "voc.oudep"), os.path.join(tmp, "out")
        folder, name = os.path.split(source)
        seen = drive.names(folder)
        if name not in seen:
            stop(f"드라이브에서 {source} 를 찾지 못했어요. 이 폴더에서 보이는 음원: " + (", ".join(x for x in seen if x.startswith("Goaloid")) or "없음"))
        drive.get(source, vb)
        print(f"{source} 받음 ({os.path.getsize(vb) / 1e6:.0f}MB)", flush=True)
        urllib.request.urlretrieve(os.environ.get("GOA_VOCODER", VOCODER_URL), voc)
        if hashlib.sha256(open(voc, "rb").read()).hexdigest() != VOCODER_SHA:
            stop("보코더 파일이 예상과 달라요")
        code = code_file(drive, tmp)
        tag = f"voice-{version}"
        print(run([sys.executable, os.path.join(ROOT, "tools", "gyeol_pack.py"), vb, voc, out, "--version", version, "--run", run_id,
                   "--base", f"https://github.com/{REPO}/releases/download/{tag}/", "--code-file", code], "음원 바꾸기"), flush=True)
        meta = json.load(open(os.path.join(out, "voice.json"), encoding="utf-8"))
        want = {"voice.json"} | {x.get("asset", f) for f, x in meta["files"].items()}
        if set(os.listdir(out)) != want or not all(x.get("locked") for f, x in meta["files"].items() if f.endswith(".onnx") and f != "vocoder.onnx"):
            stop("잠기지 않은 파일이 있어요")
        note = os.path.join(tmp, "note.md")
        open(note, "w", encoding="utf-8").write(
            f"결 앱이 자동으로 받아 가는 {meta['name']} 음원입니다. 직접 내려받아 쓸 수 없고, 초대 코드가 있어야 열립니다.\n\n"
            f"이용 조건: {meta['license']}\n\n" + "\n".join(f"- {c}" for c in meta["credits"]) + "\n")
        run([*os.environ.get("GOA_GH_CMD", "gh").split(), "release", "create", tag, *sorted(os.path.join(out, f) for f in want), "--repo", REPO, "--latest",
             "--title", f"{meta['name']} {version}", "--notes-file", note], "Release 만들기")
        print(f"배포 완료: {meta['name']} {version}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
