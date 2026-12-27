# 고아로이드 학습기 — Kaggle 무료 GPU에서 여러 언어를 한 번에 학습하고 구글 드라이브에 자동 저장
# "Save & Run All" 로 실행하면 브라우저를 꺼도 Kaggle 서버에서 끝까지 돌아감
#  - 저장소 langs/ 의 언어 팩마다 원본 노래를 받아 Goa 목소리(Applio RVC)로 바꾸고 구간으로 잘라 학습 데이터로 씀
#  - GPU 두 장(T4 x2)에 음향 모델과 변이 모델을 하나씩 맡겨 동시에 학습
#  - 시작 후 정해진 시간이 되면 학습을 멈추고 그때까지의 결과로 보이스뱅크를 만듦 (12시간 제한에 잘리지 않게)
#  - 진행 상황과 결과는 구글 드라이브 "고아로이드_KO_학습결과" 폴더에 자동으로 올라감
import os, sys, time, glob, json, re, csv, shutil, subprocess, zipfile, urllib.request, threading, datetime

# Kaggle 노트북은 그림 그리기 방식(MPLBACKEND)을 노트북 전용으로 정해 두는데,
# 학습용 파이썬 환경에는 그게 없어서 matplotlib 를 불러오다 멈춤 → 일반 방식(Agg)으로 바꿈
os.environ["MPLBACKEND"] = "Agg"

# ───────────── 설정 ─────────────
ACOUSTIC_STEPS = int(os.environ.get("GOA_ACOUSTIC_STEPS", 30000))   # 음향 모델(목소리) 목표 스텝
VARIANCE_STEPS = int(os.environ.get("GOA_VARIANCE_STEPS", 20000))   # 변이 모델(음소 길이·음높이·표현) 목표 스텝
SAVE_EVERY = int(os.environ.get("GOA_SAVE_EVERY", 1000))            # 체크포인트 저장 간격
SOFT_STOP_H = float(os.environ.get("GOA_SOFT_STOP_H", 10.0))   # 이 시간부터는 다음 체크포인트가 저장되면 바로 학습 종료
HARD_STOP_H = float(os.environ.get("GOA_HARD_STOP_H", 10.5))   # 이 시간이 되면 무조건 학습 종료 (Kaggle 12시간 제한 대비)
VB_NAME = "Goaloid"                       # 보이스뱅크 폴더·파일 이름 (언어에 따라 Goaloid_KO_EN 처럼 정해짐)
VB_DISPLAY = "고아로이드"                  # OpenUtau 에 보이는 이름
DRIVE_FOLDER = "고아로이드_KO_학습결과"     # 구글 드라이브에 만들 폴더
SECRET_NAME = "GDRIVE_TOKEN"              # Kaggle Secrets 에 넣은 구글 드라이브 토큰 이름

DS_COMMIT = "17d8140b04baf8ad0cff8338bb59d3c6325e3ead"   # 학습 데이터를 맞춘 DiffSinger 버전
VOCODER_TAG = "pc-nsf-hifigan-44.1k-hop512-128bin-2025.02"
VOCODER = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"

REPO = os.environ.get("GOA_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 저장소 폴더
INPUT = os.environ.get("GOA_INPUT", "/kaggle/input")      # Kaggle 에 올린 학습 데이터가 붙는 곳
WORK = os.environ.get("GOA_WORK", "/tmp/goa")             # 작업 폴더 (결과에 포함 안 됨)
OUT = os.environ.get("GOA_OUT", "/kaggle/working")        # Kaggle Output 으로 남는 폴더
PY = os.environ.get("GOA_PY", "")                         # 비워 두면 새 파이썬 환경을 만듦
CARRY_IN = os.environ.get("GOA_CARRY_IN", "")             # 자동 학습: 지난 세션이 남긴 이어서 학습용 폴더
CARRY_OUT = os.environ.get("GOA_CARRY_OUT", "")           # 자동 학습: 다음 세션에 넘길 폴더 (비우면 안 남김)
RUN_ID = os.environ.get("GOA_RUN_ID", "")                 # 자동 학습: 같은 학습 묶음(여러 세션)의 이름
DS = os.path.join(WORK, "DiffSinger")
CK = os.path.join(DS, "checkpoints")
T0 = time.time()
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "학습_기록.txt")
AUTO_STATE = os.path.join(OUT, "자동학습_상태.json")       # 자동 학습 관리자(GitHub Actions)가 읽는 결과 요약
PROGRESS = os.path.join(WORK, "진행상황.txt")
_log_lock = threading.Lock()


def now():
    return (datetime.datetime.utcnow() + datetime.timedelta(hours=9)).strftime("%m-%d %H:%M")   # 한국 시간


def hours():
    return (time.time() - T0) / 3600


def log(msg):
    line = f"[{now()} | {hours():4.1f}시간] {msg}"
    with _log_lock:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run(args, cwd=None, logfile=None, env=None):
    """명령 실행. 실패하면 멈춤 (logfile 을 주면 출력은 그 파일에)"""
    e = dict(os.environ, PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1", **(env or {}))
    if logfile:
        with open(logfile, "a", encoding="utf-8") as f:
            r = subprocess.run(args, cwd=cwd, env=e, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(args, cwd=cwd, env=e)
    if r.returncode:
        raise RuntimeError(f"명령 실패 (코드 {r.returncode}): {' '.join(map(str, args))}")


def download(url, dst, tries=6):
    """받기. 서버 쪽 일시 오류(5xx, 429)나 연결 끊김은 1·2·3·4·5분 쉬었다가 다시 (Zenodo 504 등)
    404 같은 4xx 는 바로 실패 (fetch_zip 이 다른 이름을 시도할 수 있게)"""
    import urllib.error
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "goa-train"})
            with urllib.request.urlopen(req, timeout=600) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, 8 * 1024 * 1024)
            return
        except urllib.error.HTTPError as e:
            if (e.code < 500 and e.code != 429) or i == tries - 1:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == tries - 1:
                raise
            err = e
        log(f"받기 재시도 {i + 1}/{tries - 1} ({err}) — {60 * (i + 1)}초 뒤: {url}")
        time.sleep(60 * (i + 1))


def release_assets(repo, tag):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
                                 headers={"User-Agent": "goa-train"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return [(x["name"], x["browser_download_url"]) for x in json.load(r)["assets"]]


def fetch_zip(repo, tag, prefer, out_dir, guess=()):
    """GitHub 릴리스에서 zip 하나를 받아서 out_dir 에 풀기.
    Kaggle 은 여러 사람이 같은 주소를 써서 GitHub API 횟수 제한에 걸릴 수 있으니, 아는 파일 이름으로 먼저 바로 받아 봄"""
    tmp = os.path.join(WORK, "_tmp.zip")
    for name in guess:
        try:
            download(f"https://github.com/{repo}/releases/download/{tag}/{name}", tmp)
            break
        except Exception:
            pass
    else:
        zips = [(n, u) for n, u in release_assets(repo, tag) if n.lower().endswith(".zip")]
        pick = [x for x in zips if prefer(x[0].lower())] or zips
        download(pick[0][1], tmp)
    shutil.rmtree(out_dir, ignore_errors=True)
    zipfile.ZipFile(tmp).extractall(out_dir)
    os.remove(tmp)


def set_key(path, key, value):
    """설정 파일의 key 값을 바꾸고, 없으면 끝에 추가"""
    t = open(path, encoding="utf-8").read()
    t, n = re.subn(rf"^{key}:.*$", f"{key}: {value}", t, flags=re.M)
    if n == 0:
        t += f"\n{key}: {value}\n"
    open(path, "w", encoding="utf-8").write(t)


def last_step(name):
    ck = glob.glob(os.path.join(CK, name, "model_ckpt_steps_*.ckpt"))
    return max([int(re.findall(r"steps_(\d+)", c)[0]) for c in ck], default=0)


# ───────────── 구글 드라이브 (rclone) ─────────────
def parse_token(raw):
    """rclone authorize 출력에서 토큰을 꺼냄. 앞뒤 안내 문구가 같이 붙어 있어도 됨
    - 새 rclone: '--->' 다음 줄에 eyJ... 로 시작하는 base64 글자 (안에 token 이 들어 있음)
    - 예전 rclone: {"access_token": ...} 형태의 한 줄"""
    import base64
    raw = (raw or "").strip()
    a, b = raw.find("{"), raw.rfind("}")
    if a != -1 and b > a:                                # 예전 형식
        try:
            t = json.loads(raw[a:b + 1])
            if isinstance(t, dict) and t.get("refresh_token"):
                return t
        except Exception:
            pass
    seg = raw.split("--->", 1)[-1].split("<---", 1)[0]  # 새 형식: 안내 문구 사이만
    for word in sorted(re.findall(r"[A-Za-z0-9+/_=-]{20,}", seg), key=len, reverse=True):
        w = word.rstrip("=")
        for dec in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                m = json.loads(dec(w + "=" * (-len(w) % 4)))
            except Exception:
                continue
            if not isinstance(m, dict):
                continue
            tok = m.get("token", m)
            if isinstance(tok, str):
                try:
                    tok = json.loads(tok)
                except Exception:
                    continue
            if isinstance(tok, dict) and tok.get("refresh_token"):
                return tok
    return None


class Drive:
    def __init__(self):
        self.ok = False
        self.conf = os.path.join(WORK, "rclone.conf")
        self.bin = os.path.join(WORK, "rclone")
        self._lock = threading.Lock()

    def setup(self):
        tok = os.environ.get(SECRET_NAME, "")
        if not tok:
            try:
                from kaggle_secrets import UserSecretsClient
                tok = UserSecretsClient().get_secret(SECRET_NAME)
            except Exception as e:
                log(f"구글 드라이브: Kaggle Secrets 에서 {SECRET_NAME} 를 못 읽음 ({type(e).__name__}). "
                    "결과는 Kaggle Output 에만 저장돼요.")
                return
        t = parse_token(tok)
        if not t:
            log(f"구글 드라이브: {SECRET_NAME} 값을 토큰으로 읽을 수 없어요 (드라이브키.txt 내용을 통째로 넣어야 해요). "
                "결과는 Kaggle Output 에만 저장돼요.")
            return
        open(self.conf, "w", encoding="utf-8").write(
            "[gdrive]\ntype = drive\nscope = drive.file\ntoken = " + json.dumps(t) + "\n")
        os.chmod(self.conf, 0o600)
        try:
            if not os.path.exists(self.bin):
                tmp = os.path.join(WORK, "_rclone.zip")
                try:
                    download("https://downloads.rclone.org/rclone-current-linux-amd64.zip", tmp)
                except Exception:
                    a = release_assets("rclone/rclone", json.load(urllib.request.urlopen(
                        urllib.request.Request("https://api.github.com/repos/rclone/rclone/releases/latest",
                                               headers={"User-Agent": "goa-train"}), timeout=60))["tag_name"])
                    download([u for n, u in a if n.endswith("linux-amd64.zip")][0], tmp)
                with zipfile.ZipFile(tmp) as z:
                    m = [n for n in z.namelist() if n.endswith("/rclone")][0]
                    open(self.bin, "wb").write(z.read(m))
                os.chmod(self.bin, 0o755)
                os.remove(tmp)
        except Exception as e:
            log(f"구글 드라이브: rclone 설치 실패 ({e}). 결과는 Kaggle Output 에만 저장돼요.")
            return
        self.ok = True
        if self.put(PROGRESS if os.path.exists(PROGRESS) else LOG, "진행상황.txt"):
            log(f"구글 드라이브 연결 성공 → 내 드라이브/{DRIVE_FOLDER} 폴더에 저장돼요")
        else:
            self.ok = False
            log("구글 드라이브: 시험 업로드 실패 (토큰이 만료됐거나 잘못됐을 수 있어요). 결과는 Kaggle Output 에만 저장돼요.")

    def put(self, path, name=None, sub=""):
        """파일 하나를 드라이브 폴더에 올림. 성공하면 True"""
        if not self.ok:
            return False
        dst = f"gdrive:{DRIVE_FOLDER}/" + (sub + "/" if sub else "") + (name or os.path.basename(path))
        with self._lock:
            r = subprocess.run([self.bin, "--config", self.conf, "copyto", path, dst,
                                "--retries", "5", "--low-level-retries", "20", "--drive-chunk-size", "64M"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            log(f"드라이브 업로드 실패: {os.path.basename(path)} — {r.stdout.strip()[-300:]}")
        return r.returncode == 0


drive = Drive()


# ───────────── 진행 상황 보고 ─────────────
STATE = {"단계": "준비 중", "acoustic": "대기", "variance": "대기"}


def write_progress(final=False):
    a, v = last_step("Goa_ko_acoustic"), last_step("Goa_ko_variance")
    lines = [f"{VB_DISPLAY} Kaggle 학습 — 마지막 갱신 {now()} (한국 시간, 시작 후 {hours():.1f}시간)",
             f"지금 단계: {STATE['단계']}",
             f"음향 모델(목소리): {a} / {ACOUSTIC_STEPS} 스텝 저장됨 — {STATE['acoustic']}",
             f"변이 모델(길이·음높이·표현): {v} / {VARIANCE_STEPS} 스텝 저장됨 — {STATE['variance']}",
             f"학습 종료 예정: 시작 후 최대 {HARD_STOP_H}시간", ""]
    if os.path.exists(LOG):
        lines += ["── 최근 기록 ──"] + open(LOG, encoding="utf-8").read().splitlines()[-25:]
    open(PROGRESS, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def reporter():
    """15분마다 진행상황.txt 를 드라이브에 올림"""
    while True:
        time.sleep(900)
        try:
            write_progress()
            drive.put(PROGRESS, "진행상황.txt")
        except Exception as e:
            print("진행 상황 보고 오류:", e, flush=True)


# ───────────── 1) 학습 데이터 찾기 ─────────────
# ───────────── 언어 팩 ─────────────
# langs/<언어>/ 마다: lang.json(원본 주소·변환 피치·음소화기·출처), segments.csv(구간·음소 라벨),
# dictionary.txt(DiffSinger 학습용 음소 목록), dsdict.yaml(OpenUtau 사전, 접두사 없이)
APPLIO_COMMIT = "a8e5ad43c4c47f6251b696740bb4c1e64410a65d"     # 변환 결과를 맞춘 Applio 버전
APPLIO_HF = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"


def load_langs():
    """학습할 언어 팩 읽기 (GOA_LANGS="ko,en" 처럼 고르고, 비우면 langs/ 안 전부)"""
    want = [x.strip() for x in os.environ.get("GOA_LANGS", "").split(",") if x.strip()]
    codes = want or sorted((d for d in os.listdir(os.path.join(REPO, "langs"))
                            if os.path.exists(os.path.join(REPO, "langs", d, "lang.json"))),
                           key=lambda c: (c != "ko", c))      # 고르지 않으면 한국어를 맨 앞(기본 음소화기)으로
    langs = []
    for c in codes:
        d = os.path.join(REPO, "langs", c)
        if not os.path.exists(os.path.join(d, "lang.json")):
            raise RuntimeError(f"언어 팩 '{c}' 가 저장소 langs/ 에 없어요.")
        L = json.load(open(os.path.join(d, "lang.json"), encoding="utf-8"))
        L["dir"] = d
        L["segments"] = list(csv.DictReader(open(os.path.join(d, "segments.csv"), encoding="utf-8")))
        L["songs"] = sorted({r["song"] for r in L["segments"]})
        langs.append(L)
    return langs


def download_gdrive(fid, dst):
    """공개 구글 드라이브 파일 받기 (큰 파일의 '바이러스 검사 불가' 확인도 건너뜀). 안 되면 gdown 으로"""
    try:
        download(f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t", dst)
        if zipfile.is_zipfile(dst):
            return
    except Exception as e:
        log(f"구글 드라이브 직접 받기 실패({e}) → gdown 으로 다시 시도")
    run([sys.executable, "-m", "pip", "install", "-q", "gdown"])
    r = subprocess.run([sys.executable, "-m", "gdown", f"https://drive.google.com/uc?id={fid}", "-O", dst],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-3000:], flush=True)
    if r.returncode and ("too many users" in r.stdout.lower() or "quota" in r.stdout.lower()):
        # 공개 파일의 하루 받기 한도 초과: 몇 시간 뒤에 풀리므로 관리자가 '기다림'으로 처리 (GDRIVE_QUOTA 표시)
        raise RuntimeError(f"GDRIVE_QUOTA: 구글 드라이브 파일({fid})의 받기 한도 초과 (Too many users) — 몇 시간 뒤 다시 시도")
    if r.returncode:
        raise RuntimeError(f"명령 실패 (코드 {r.returncode}): gdown {fid}: {r.stdout.strip()[-300:]}")
    if not zipfile.is_zipfile(dst):
        raise RuntimeError(f"구글 드라이브 파일({fid})을 zip 으로 받지 못했어요.")


def extract_wavs(z, S, src):
    """zip 안의 wav 꺼내기. members: 이 경로로 시작하는 것만 / rename: 정규식, rename_to: 새 이름 틀"""
    pat = re.compile(S["rename"]) if S.get("rename") else None
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if not n.lower().endswith(".wav") or (S.get("members") and not n.startswith(S["members"])):
                continue
            if pat:
                m = pat.search(n)
                if not m:
                    continue
                out = S["rename_to"].format(*m.groups())
            else:
                out = os.path.basename(n)
            with zf.open(n) as fi, open(os.path.join(src, out), "wb") as fo:
                shutil.copyfileobj(fi, fo)


def fill_notes(L):
    """음표 높이가 '?' 인 구간(PJS 처럼 라벨에 음높이가 없는 데이터)은 원본 노래의 음높이를 재서 채움.
    음표마다 첫 음소(모음·N)의 유성 구간 음높이 중앙값 → 반음 단위로 반올림, 변환 피치(rvc_pitch)만큼 옮김"""
    need = [r for r in L["segments"] if "?" in r["note_seq"].split()]
    if not need:
        return
    cache = notes_cache(L)
    if os.path.exists(cache):                       # 지난 세션에서 잰 값이 있으면 그대로 씀 (원본을 다시 받지 않아도 됨)
        saved = json.load(open(cache, encoding="utf-8"))
        for r in need:
            if r["name"] in saved:
                r["note_seq"] = saved[r["name"]]
        need = [r for r in L["segments"] if "?" in r["note_seq"].split()]
        if not need:
            log(f"{L['name']} 음표 높이: 지난 세션 값 사용")
            return
    try:
        import parselmouth
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", "praat-parselmouth"])
        import parselmouth
    import numpy as np
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    shift = L.get("rvc_pitch", 0)
    src = os.path.join(WORK, "src", L["code"])
    f0s = {}
    for r in need:
        if r["song"] not in f0s:
            snd = parselmouth.Sound(os.path.join(src, r["song"] + ".wav"))
            p = snd.to_pitch_ac(time_step=0.005, pitch_floor=50, pitch_ceiling=1000)
            f0s[r["song"]] = (np.array(p.xs()), p.selected_array["frequency"])
        xs, f0 = f0s[r["song"]]
        phs = r["ph_seq"].split()
        durs = list(map(float, r["ph_dur"].split()))
        nums = list(map(int, r["ph_num"].split()))
        notes = r["note_seq"].split()
        t, i, midis = float(r["t0"]), 0, []
        for k, n in enumerate(nums):
            g_start, first_end, g_end = t, t + durs[i], t + sum(durs[i:i + n])
            midi = None
            if notes[k] == "?":
                for a, b in ((g_start, first_end), (g_start, g_end)):     # 첫 음소 → 안 되면 음표 전체
                    v = f0[(xs >= a) & (xs < b) & (f0 > 0)]
                    if len(v) >= 2:
                        midi = 69 + 12 * np.log2(np.median(v) / 440.0) + shift
                        break
            midis.append(midi)
            t, i = g_end, i + n
        # 소리가 안 잡힌 음표(cl 등)는 앞 음표, 없으면 뒤 음표 높이
        sung = [m for m in midis if m is not None]
        if not sung:
            raise RuntimeError(f"{r['name']}: 음높이를 하나도 못 쟀어요")
        last = sung[0]
        for k in range(len(notes)):
            if notes[k] == "?":
                m = midis[k] if midis[k] is not None else last
                last = m
                q = int(round(m))
                notes[k] = f"{names[q % 12]}{q // 12 - 1}"
        r["note_seq"] = " ".join(notes)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump({r["name"]: r["note_seq"] for r in L["segments"]}, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    log(f"{L['name']} 음표 높이 {len(need)}구간을 원본 음높이로 채움")


def notes_cache(L):
    return os.path.join(WORK, "notes", L["code"] + ".json")


def needs_source(L):
    """원본 노래가 꼭 있어야 하는지: 아직 변환 안 된 곡이 있거나, 음표 높이를 재야 할 때"""
    dst = os.path.join(WORK, "conv", L["code"])
    if any(not os.path.exists(os.path.join(dst, s + ".wav")) for s in L["songs"]):
        return True
    return any("?" in r["note_seq"].split() for r in L["segments"]) and not os.path.exists(notes_cache(L))


def get_source(L):
    """원본 노래를 WORK/src/<언어>/ 에 준비. 같은 zip 은 한 번만 받음"""
    src = os.path.join(WORK, "src", L["code"])
    os.makedirs(src, exist_ok=True)
    if all(os.path.exists(os.path.join(src, s + ".wav")) for s in L["songs"]):
        return src
    S = L["source"]
    if S["type"] == "kaggle_input":                 # Kaggle Input 에 직접 올린 원본
        for p in glob.glob(os.path.join(INPUT, "**", S.get("glob", "*.wav")), recursive=True):
            shutil.copy(p, src)
    elif S["type"] in ("zip_url", "gdrive"):        # 인터넷(또는 공개 구글 드라이브)의 zip 에서 꺼내기
        z = os.path.join(WORK, "_dl_" + S.get("name", "source.zip"))
        if not os.path.exists(z):
            log(f"{L['name']} 원본 받는 중: {S.get('url') or S['id']}")
            if S["type"] == "gdrive":
                download_gdrive(S["id"], z + ".part")
            else:
                download(S["url"], z + ".part")
            os.replace(z + ".part", z)
        extract_wavs(z, S, src)
    else:
        raise RuntimeError(f"모르는 원본 종류: {S['type']}")
    missing = [s for s in L["songs"] if not os.path.exists(os.path.join(src, s + ".wav"))]
    if missing:
        raise RuntimeError(f"{L['name']} 원본 중 {len(missing)}곡이 없어요 (예: {missing[:3]})")
    log(f"{L['name']} 원본 {len(L['songs'])}곡 준비")
    return src


def find_rvc_model():
    """Kaggle Input 에서 Goa RVC 모델(.pth)과 인덱스(.index) 찾기"""
    pth = glob.glob(os.path.join(INPUT, "**", "*.pth"), recursive=True)
    idx = glob.glob(os.path.join(INPUT, "**", "*.index"), recursive=True)
    if not pth or not idx:
        raise RuntimeError("Goa RVC 모델(.pth, .index)을 못 찾았어요. 모델이 든 데이터셋을 Input 에 추가해 주세요.")
    return pth[0], idx[0]


def setup_applio():
    applio = os.path.join(WORK, "applio")
    if not os.path.isdir(applio):
        log("Applio(RVC) 준비 중")
        tmp = os.path.join(WORK, "_applio.zip")
        download(f"https://github.com/IAHispano/Applio/archive/{APPLIO_COMMIT}.zip", tmp)
        zipfile.ZipFile(tmp).extractall(WORK)
        os.remove(tmp)
        os.rename(os.path.join(WORK, f"Applio-{APPLIO_COMMIT}"), applio)
    for rel in ("predictors/rmvpe.pt", "embedders/contentvec/pytorch_model.bin", "embedders/contentvec/config.json"):
        dst = os.path.join(applio, "rvc", "models", rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            download(f"{APPLIO_HF}/{rel}", dst)
    if not os.environ.get("GOA_SKIP_PIP"):
        # Kaggle 기본 파이썬(GPU용 PyTorch·transformers·librosa 있음)에 모자란 것만 설치
        inst = os.path.join(WORK, "설치_기록.txt")
        run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "soxr", "stftpitchshift", "einops",
             "onnxruntime"], logfile=inst)
        run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "torchcrepe", "torchfcpe"], logfile=inst)
    return applio


def convert_all(langs, n_gpu):
    """모든 언어의 원본을 Goa 목소리로 변환. (언어, 곡) 작업을 GPU 장수만큼 나눠 동시에"""
    jobs = []
    for L in langs:                  # 받기 한도가 있는 구글 드라이브 원본을 먼저 받아 봄 (안 되면 오래 기다리기 전에 바로 멈춤)
        if L.get("source", {}).get("type") == "gdrive" and needs_source(L):
            get_source(L)
    for L in langs:
        if not needs_source(L):
            continue
        src = get_source(L)
        dst = os.path.join(WORK, "conv", L["code"])
        os.makedirs(dst, exist_ok=True)
        todo = [s for s in L["songs"] if not os.path.exists(os.path.join(dst, s + ".wav"))]
        if todo:
            jobs.append((L, src, dst, todo))
    if not jobs:
        log("변환: 이미 다 돼 있음")
        return
    applio = setup_applio()
    pth, idx = find_rvc_model()
    script = os.path.join(REPO, "trainer", "convert_rvc.py")
    k = max(1, min(n_gpu, 2))
    total = sum(len(j[3]) for j in jobs)
    log(f"{total}곡을 Goa 목소리로 변환 시작 (GPU {k}장)")
    procs = []
    for g in range(k):
        cmds = []
        for L, src, dst, todo in jobs:
            part = todo[g::k]
            if part:
                lst = os.path.join(WORK, f"_songs_{L['code']}_{g}.txt")
                open(lst, "w").write("\n".join(part))
                cmds.append((L, src, dst, lst))
        if not cmds:
            continue
        def worker(g=g, cmds=cmds):
            lf = open(os.path.join(WORK, f"변환_출력{g}.txt"), "a", encoding="utf-8")
            for L, src, dst, lst in cmds:
                env = dict(os.environ, GOA_PITCH=str(L.get("rvc_pitch", 0)), PYTHONUNBUFFERED="1")
                if n_gpu:
                    env["CUDA_VISIBLE_DEVICES"] = str(g)
                subprocess.run([sys.executable, script, applio, src, dst, pth, idx, lst],
                               stdout=lf, stderr=subprocess.STDOUT, env=env)
            lf.close()
        th = threading.Thread(target=worker)
        th.start()
        procs.append(th)
    for th in procs:
        th.join()
    for L, src, dst, todo in jobs:
        missing = [s for s in todo if not os.path.exists(os.path.join(dst, s + ".wav"))]
        if missing:
            tail = open(os.path.join(WORK, "변환_출력0.txt"), encoding="utf-8", errors="replace").read().splitlines()[-25:]
            raise RuntimeError(f"{L['name']} 변환 실패 {len(missing)}곡 (예: {missing[:3]})\n" + "\n".join(tail))
    log("변환 끝")


def build_lang_data(L):
    """변환된 곡을 구간 목록대로 잘라 DiffSinger 원본 데이터(data/<언어>/raw) 만들기"""
    import soundfile as sf
    raw = os.path.join(DS, "data", L["code"], "raw")
    if os.path.exists(os.path.join(raw, "transcriptions.csv")) and \
            len(glob.glob(os.path.join(raw, "wavs", "*.wav"))) == len(L["segments"]):
        return
    os.makedirs(os.path.join(raw, "wavs"), exist_ok=True)
    fill_notes(L)
    conv = os.path.join(WORK, "conv", L["code"])
    cur, rows = (None, None), []
    for r in L["segments"]:
        if cur[0] != r["song"]:
            cur = (r["song"], sf.read(os.path.join(conv, r["song"] + ".wav")))
        y, sr = cur[1]
        a, b = int(round(float(r["t0"]) * sr)), int(round(float(r["t1"]) * sr))
        sf.write(os.path.join(raw, "wavs", r["name"] + ".wav"), y[a:b], sr, subtype="PCM_16")
        rows.append({k: r[k] for k in ("name", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur")})
    with open(os.path.join(raw, "transcriptions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"{L['name']} 데이터 {len(rows)}구간")


# ───────────── 이어서 학습 (자동 학습의 세션 사이) ─────────────
def settings_sig(langs):
    """체크포인트·변환 음성을 이어 써도 되는지 가리는 지문: 언어 팩·설정 틀·변환 설정이 같아야 함"""
    import hashlib
    h = hashlib.sha1()
    for L in langs:
        d = os.path.join(REPO, "langs", L["code"])
        for f in sorted(os.listdir(d)):
            h.update(f.encode())
            h.update(open(os.path.join(d, f), "rb").read())
    for f in ("acoustic.yaml", "variance.yaml"):
        h.update(open(os.path.join(REPO, "configs", f), "rb").read())
    h.update(json.dumps([os.environ.get("GOA_INDEX_RATE", "0.5"), os.environ.get("GOA_PROTECT", "0.33"),
                         DS_COMMIT]).encode())
    return h.hexdigest()[:16]


def load_carry(langs):
    """지난 세션이 남긴 변환 음성·음표 높이·체크포인트를 받아서 그 자리부터 계속"""
    if not CARRY_IN or not os.path.exists(os.path.join(CARRY_IN, "meta.json")):
        return
    meta = json.load(open(os.path.join(CARRY_IN, "meta.json"), encoding="utf-8"))
    if meta.get("sig") != settings_sig(langs):
        log("지난 세션과 언어 팩·설정이 달라서 이어 받지 않고 처음부터 학습해요")
        return
    n = 0
    for L in langs:
        src = os.path.join(CARRY_IN, "conv", L["code"])
        dst = os.path.join(WORK, "conv", L["code"])
        os.makedirs(dst, exist_ok=True)
        for f in glob.glob(os.path.join(src, "*.wav")):
            if not os.path.exists(os.path.join(dst, os.path.basename(f))):
                shutil.copy(f, dst)
                n += 1
        nc = os.path.join(CARRY_IN, "notes", L["code"] + ".json")
        if os.path.exists(nc):
            os.makedirs(os.path.dirname(notes_cache(L)), exist_ok=True)
            shutil.copy(nc, notes_cache(L))
    for name in ("Goa_ko_acoustic", "Goa_ko_variance"):
        cks = glob.glob(os.path.join(CARRY_IN, "ckpt", name, "model_ckpt_steps_*.ckpt"))
        if cks:
            os.makedirs(os.path.join(CK, name), exist_ok=True)
            for c in cks:
                shutil.copy(c, os.path.join(CK, name))
    log(f"지난 세션(세션 {meta.get('session', '?')})에서 이어 받음: 변환된 곡 {n}개, "
        f"음향 {last_step('Goa_ko_acoustic')}스텝, 변이 {last_step('Goa_ko_variance')}스텝")


def save_carry(langs):
    """다음 세션이 이어서 학습할 수 있게 마지막 체크포인트·변환 음성·음표 높이를 Output 에 남김"""
    if not CARRY_OUT:
        return
    try:
        shutil.rmtree(CARRY_OUT, ignore_errors=True)
        os.makedirs(CARRY_OUT)
        for L in langs:
            src = os.path.join(WORK, "conv", L["code"])
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(CARRY_OUT, "conv", L["code"]),
                                ignore=shutil.ignore_patterns("_*", "*.tmp.wav"))
            if os.path.exists(notes_cache(L)):
                os.makedirs(os.path.join(CARRY_OUT, "notes"), exist_ok=True)
                shutil.copy(notes_cache(L), os.path.join(CARRY_OUT, "notes"))
        for name in ("Goa_ko_acoustic", "Goa_ko_variance"):
            cks = sorted(glob.glob(os.path.join(CK, name, "model_ckpt_steps_*.ckpt")),
                         key=lambda c: int(re.findall(r"steps_(\d+)", c)[0]))
            if cks:
                os.makedirs(os.path.join(CARRY_OUT, "ckpt", name), exist_ok=True)
                shutil.copy(cks[-1], os.path.join(CARRY_OUT, "ckpt", name))
        json.dump({"sig": settings_sig(langs), "run_id": RUN_ID, "session": int(os.environ.get("GOA_SESSION", "0") or 0),
                   "acoustic_step": last_step("Goa_ko_acoustic"), "variance_step": last_step("Goa_ko_variance"),
                   "time": now()}, open(os.path.join(CARRY_OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False)
        size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(CARRY_OUT) for f in fs)
        log(f"다음 세션용 이어서 학습 자료 저장 ({size / 1e9:.1f}GB)")
    except Exception as e:
        log(f"이어서 학습 자료 저장 실패: {e}")


def write_auto_state(ok, err=None):
    """자동 학습 관리자가 읽는 결과 요약 (비밀값 없음)"""
    try:
        a, v = last_step("Goa_ko_acoustic"), last_step("Goa_ko_variance")
        vb = os.path.join(OUT, VB_NAME + ".zip")
        json.dump({"ok": ok, "error": (str(err)[-1500:] if err else None), "run_id": RUN_ID,
                   "session": int(os.environ.get("GOA_SESSION", "0") or 0),
                   "acoustic_step": a, "variance_step": v,
                   "acoustic_target": ACOUSTIC_STEPS, "variance_target": VARIANCE_STEPS,
                   "done": bool(ok and a >= ACOUSTIC_STEPS and v >= VARIANCE_STEPS),
                   "voicebank": os.path.basename(vb) if os.path.exists(vb) else None,
                   "hours": round(hours(), 2), "finished": now()},
                  open(AUTO_STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception as e:
        print("상태 파일 저장 실패:", e, flush=True)


def write_configs(langs):
    """저장소의 설정 틀(configs/)에 고른 언어들의 사전·데이터를 넣어 DiffSinger 설정 만들기"""
    import yaml
    os.makedirs(os.path.join(DS, "configs"), exist_ok=True)
    os.makedirs(os.path.join(DS, "dictionaries"), exist_ok=True)
    for L in langs:
        shutil.copy(os.path.join(L["dir"], "dictionary.txt"), os.path.join(DS, "dictionaries", f"{L['code']}.txt"))
    for kind in ("acoustic", "variance"):
        d = yaml.safe_load(open(os.path.join(REPO, "configs", f"{kind}.yaml"), encoding="utf-8"))
        d["dictionaries"] = {L["code"]: f"dictionaries/{L['code']}.txt" for L in langs}
        d["datasets"] = [{"raw_data_dir": f"data/{L['code']}/raw", "speaker": "Goa", "spk_id": 0,
                          "language": L["code"], "test_prefixes": L.get("test_prefixes", [])} for L in langs]
        d["num_lang"] = max(1, len(langs))
        d["binary_data_dir"] = f"data/binary_{kind}"
        yaml.safe_dump(d, open(os.path.join(DS, "configs", f"{NAMES[kind]}.yaml"), "w", encoding="utf-8"),
                       allow_unicode=True, sort_keys=False)


NAMES = {"acoustic": "Goa_ko_acoustic", "variance": "Goa_ko_variance"}   # 체크포인트 폴더 이름 (예전과 같게)


def ensure_ckpt_config(name, logfile=None):
    """내보내기는 checkpoints/<이름>/config.yaml 을 읽어요. 이어 받은 체크포인트가 이미 목표 스텝이라
    이번 세션에 학습을 건너뛴 모델은 DiffSinger 가 이 파일을 만들지 않아서 KeyError('use_spk_id') 로 실패함
    → 학습 때(train.py --reset)와 같은 내용으로 만들어 둠"""
    cfg = os.path.join(CK, name, "config.yaml")
    if os.path.exists(cfg):
        return
    os.makedirs(os.path.dirname(cfg), exist_ok=True)
    run([PY, "-c", "import sys; sys.path.insert(0, '.'); from utils.hparams import set_hparams; "
                   f"set_hparams(config='configs/{name}.yaml', exp_name='{name}', print_hparams=False)"],
        cwd=DS, logfile=logfile, env={"CUDA_VISIBLE_DEVICES": ""})
    if not os.path.exists(cfg):
        raise RuntimeError(f"{name}: 내보내기용 config.yaml 을 만들지 못했어요")
    log(f"{name}: 이번 세션에 학습하지 않아 없던 config.yaml 을 만들었어요 (내보내기용)")


def openutau_dicts(langs, prefixed):
    """OpenUtau 사전들: 언어가 여럿이면 기호와 사전 음소에 '<언어>/' 접두사, 표현 예측기용 dsdict.yaml 은 기호 합집합"""
    import yaml
    out, union = {}, []
    for L in langs:
        d = yaml.safe_load(open(os.path.join(L["dir"], "dsdict.yaml"), encoding="utf-8"))
        p = (L["code"] + "/") if prefixed else ""
        syms = [{"symbol": p + s["symbol"], "type": s["type"]} for s in d.get("symbols") or []]
        ents = [{"grapheme": e["grapheme"], "phonemes": [p + x for x in e["phonemes"]]} for e in d.get("entries") or []]
        union += syms
        out[f"dsdict-{L['code']}.yaml"] = yaml.safe_dump({"symbols": syms, "entries": ents}, allow_unicode=True,
                                                         sort_keys=False, default_flow_style=None, width=1000)
    out["dsdict.yaml"] = yaml.safe_dump({"symbols": union, "entries": []}, allow_unicode=True, sort_keys=False,
                                        default_flow_style=None, width=1000)
    return out


def readme_text(langs, a_step, v_step):
    data = "\n".join(f"  - {L['credit']}" for L in langs)
    return f"""{VB_DISPLAY} — OpenUtau 용 DiffSinger 보이스뱅크
만든 날: {now()} (한국 시간) / 음향 모델 {a_step}스텝, 변이 모델 {v_step}스텝
학습 코드: https://github.com/Acrobat504/goaloid-trainer

[이용 조건]
비상업적 이용만 가능해요. 보코더와 일부 학습 데이터(CSD)가 CC BY-NC-SA 4.0 이라서,
이 보이스뱅크도 그 조건(비상업·출처 표시·같은 조건으로 공유)을 따라요.
(다른 학습 데이터의 라이선스는 아래 출처에 함께 적었어요.)
작품에 쓸 때는 "{VB_DISPLAY}" 와 아래 출처를 함께 적어 주세요.

[목소리]
  - Goa: Applio(RVC) 모델 (만든 사람: 정다니엘 / Jung Daniel). 아래 노래 데이터를 이 목소리로 변환해서 학습

[학습 데이터]
{data}
  (원본 음성을 Goa 목소리로 바꿔 학습. 여성 노래는 남성 음역에 맞게 한 옥타브 내림)

[사용한 프로그램·모델]
  - DiffSinger (openvpi) — Apache-2.0 — https://github.com/openvpi/DiffSinger
  - 보코더 pc_nsf_hifigan_44.1k_hop512_128bin_2025.02 (openvpi) — CC BY-NC-SA 4.0 — https://github.com/openvpi/vocoders
  - Applio (IAHispano) — MIT — https://github.com/IAHispano/Applio
  - ContentVec (auspicious3000) — MIT — https://github.com/auspicious3000/contentvec
  - RMVPE (Dream-High/RMVPE — Apache-2.0, yxlllc/RMVPE 학습 가중치) — 음 높이 추출
  - vocal-remover hnsep (tsurumeso/vocal-remover — MIT, yxlllc 학습 가중치) — 숨소리·성대울림 분리

[사용법]
  - 보코더(.oudep)를 OpenUtau 창에 끌어다 놓은 뒤, 이 보이스뱅크 zip 을 끌어다 놓아 설치
""" + "".join(f"  - {L['name']} 트랙: 음소화기 '{L['phonemizer'].split('.')[-1]}'\n" for L in langs)


def main():
    global PY
    write_progress()
    langs = load_langs()
    global VB_NAME, VB_DISPLAY
    VB_NAME = "Goaloid_" + "_".join(L["code"].upper() for L in langs)
    VB_DISPLAY = "고아로이드 " + "·".join(L["code"].upper() for L in langs)
    log(f"{VB_DISPLAY} 학습 시작 — 언어: " + ", ".join(f"{L['name']}({len(L['songs'])}곡, {len(L['segments'])}구간)" for L in langs))
    drive.setup()
    threading.Thread(target=reporter, daemon=True).start()
    STATE["단계"] = "1/6 준비"

    # GPU 확인
    try:
        gpus = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, text=True).stdout.strip().splitlines()
    except FileNotFoundError:
        gpus = []
    log(f"GPU {len(gpus)}개: " + " / ".join(gpus))
    if not gpus and not os.environ.get("GOA_ALLOW_CPU"):
        raise RuntimeError("GPU가 꺼져 있어요. 노트북 설정(Settings → Accelerator)에서 'GPU T4 x2'를 고르고 다시 실행해 주세요.")
    if len(gpus) == 1:
        log("GPU가 한 장이라 두 모델이 한 장을 나눠 써요 (더 느림). 'GPU T4 x2'를 고르면 더 빨라요.")
    dev_a = "0"
    dev_v = "1" if len(gpus) >= 2 else "0"

    # 2) 파이썬 환경 + DiffSinger
    STATE["단계"] = "2/6 프로그램 설치"
    if not os.path.isdir(DS):
        tmp = os.path.join(WORK, "_ds.zip")
        download(f"https://github.com/openvpi/DiffSinger/archive/{DS_COMMIT}.zip", tmp)
        zipfile.ZipFile(tmp).extractall(WORK)
        os.remove(tmp)
        os.rename(os.path.join(WORK, f"DiffSinger-{DS_COMMIT}"), DS)
    if not PY:
        inst = os.path.join(WORK, "설치_기록.txt")
        log("파이썬 3.11 + PyTorch 2.4.1 설치 중 (약 5~10분)")
        run([sys.executable, "-m", "pip", "install", "-q", "uv"], logfile=inst)
        env_dir = os.path.join(WORK, "env")
        run([sys.executable, "-m", "uv", "venv", "-p", "3.11", env_dir], logfile=inst)
        PY = os.path.join(env_dir, "bin", "python")
        uv = [sys.executable, "-m", "uv", "pip", "install", "--python", PY]
        run(uv + ["torch==2.4.1", "torchaudio==2.4.1", "--index-url", "https://download.pytorch.org/whl/cu121"],
            logfile=inst)
        req = [l for l in open(os.path.join(DS, "requirements.txt"), encoding="utf-8")
               if not l.strip().startswith("pyworld")]
        reqf = os.path.join(WORK, "_requirements.txt")
        open(reqf, "w", encoding="utf-8").writelines(req)
        run(uv + ["-r", reqf, "pyworld==0.3.5", "setuptools<81"], logfile=inst)
        out = subprocess.run([PY, "-c", "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"],
                             stdout=subprocess.PIPE, text=True).stdout.strip()
        log(f"설치 완료: PyTorch {out}")

    # 3) 데이터·사전·설정 복사 + 설정값
    STATE["단계"] = "3/6 설정"
    STATE["단계"] = "3/6 원본 받기·Goa 목소리로 변환"
    load_carry(langs)
    convert_all(langs, len(gpus))
    for L in langs:
        build_lang_data(L)
    write_configs(langs)
    STATE["단계"] = "3/6 설정"
    for name, steps, frames in (("Goa_ko_acoustic", ACOUSTIC_STEPS, 25000), ("Goa_ko_variance", VARIANCE_STEPS, 40000)):
        cfg = os.path.join(DS, "configs", f"{name}.yaml")
        set_key(cfg, "max_updates", steps)
        set_key(cfg, "val_check_interval", SAVE_EVERY)
        set_key(cfg, "num_ckpt_keep", 2)
        set_key(cfg, "permanent_ckpt_start", steps + 1)
        set_key(cfg, "max_batch_frames", frames)      # 데스크탑 v2 계획과 같은 배치 크기
        set_key(cfg, "ds_workers", 2)                 # Kaggle CPU 4개를 두 학습이 나눠 씀
        for kv in filter(None, os.environ.get("GOA_TEST_OVERRIDES", "").split(";")):   # 시험용 설정 덮어쓰기
            k, v = kv.split("=", 1)
            set_key(cfg, k, v)
    # 데이터 작업자를 0개로 줄여도 학습이 멈추지 않게 (persistent_workers 는 작업자가 있을 때만)
    bt = os.path.join(DS, "basics", "base_task.py")
    t = open(bt, encoding="utf-8").read()
    t2 = t.replace("persistent_workers=True", "persistent_workers=hparams['ds_workers'] > 0") \
          .replace("prefetch_factor=hparams['dataloader_prefetch_factor'],",
                   "prefetch_factor=hparams['dataloader_prefetch_factor'] if hparams['ds_workers'] > 0 else None,")
    if t2 != t:
        open(bt, "w", encoding="utf-8").write(t2)
    log(f"목표: 음향 모델 {ACOUSTIC_STEPS}스텝, 변이 모델 {VARIANCE_STEPS}스텝 (최대 {HARD_STOP_H}시간)")

    # 4) 미리 학습된 모델 받기
    STATE["단계"] = "4/6 보코더·RMVPE·hnsep 받기"
    voc_dir = os.path.join(CK, VOCODER)
    if not glob.glob(os.path.join(voc_dir, "**", "model.ckpt"), recursive=True):
        fetch_zip("openvpi/vocoders", VOCODER_TAG, lambda n: "ft" not in n and "finetune" not in n, voc_dir,
                  guess=[VOCODER + ".zip"])
    voc_ckpt = glob.glob(os.path.join(voc_dir, "**", "model.ckpt"), recursive=True)[0]
    set_key(os.path.join(DS, "configs", "Goa_ko_acoustic.yaml"), "vocoder_ckpt", os.path.relpath(voc_ckpt, DS))
    # OpenUtau 용 보코더 (.oudep) — 실패해도 학습은 계속 (예전에 받은 걸 그대로 써도 됨)
    oudep = os.path.join(OUT, VOCODER + ".oudep")
    if not os.path.exists(oudep):
        try:
            download(f"https://github.com/openvpi/vocoders/releases/download/{VOCODER_TAG}/{VOCODER}.oudep", oudep)
        except Exception:
            try:
                for n, u in release_assets("openvpi/vocoders", VOCODER_TAG):
                    if n.lower().endswith(".oudep"):
                        download(u, oudep)
                        break
            except Exception as e:
                log(f".oudep 보코더를 못 받았어요 ({e}) — 데스크탑에 있는 예전 .oudep 을 그대로 쓰면 돼요")
    if not os.path.exists(oudep):
        oudep = None
    rmvpe = os.path.join(CK, "rmvpe", "model.pt")
    if not os.path.exists(rmvpe):
        tmp_dir = os.path.join(WORK, "_rmvpe")
        fetch_zip("yxlllc/RMVPE", "230917", lambda n: n == "rmvpe.zip", tmp_dir, guess=["rmvpe.zip"])
        os.makedirs(os.path.dirname(rmvpe), exist_ok=True)
        shutil.copy(glob.glob(os.path.join(tmp_dir, "**", "*.pt"), recursive=True)[0], rmvpe)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    vr = os.path.join(CK, "vr", "model.pt")
    if not os.path.exists(vr):
        tmp_dir = os.path.join(WORK, "_vr")
        fetch_zip("yxlllc/vocal-remover", "hnsep_240512", lambda n: "hnsep" in n, tmp_dir, guess=["hnsep_240512.zip"])
        pts = [p for p in glob.glob(os.path.join(tmp_dir, "**", "*.pt"), recursive=True)
               if os.path.exists(os.path.join(os.path.dirname(p), "config.yaml"))]
        os.makedirs(os.path.dirname(vr), exist_ok=True)
        shutil.copy(pts[0], vr)
        shutil.copy(os.path.join(os.path.dirname(pts[0]), "config.yaml"), os.path.join(os.path.dirname(vr), "config.yaml"))
        shutil.rmtree(tmp_dir, ignore_errors=True)
    log("보코더·RMVPE·hnsep 준비 완료")

    # onnxsim 0.8 이상이 붙이는 메타데이터 때문에 ONNX 내보내기가 실패하는 문제 고침
    exp = os.path.join(DS, "scripts", "export.py")
    t = open(exp, encoding="utf-8").read()
    if "_simplify_no_meta" not in t:
        t = t.replace("sys.path.insert(0, str(root_dir))\n", """sys.path.insert(0, str(root_dir))

import onnxsim as _onnxsim
_orig_simplify = _onnxsim.simplify
def _simplify_no_meta(*args, **kwargs):
    model, check = _orig_simplify(*args, **kwargs)
    del model.metadata_props[:]
    return model, check
_onnxsim.simplify = _simplify_no_meta
""", 1)
        open(exp, "w", encoding="utf-8").write(t)

    # 5) 전처리 + 학습 (두 모델을 GPU 한 장씩 맡아 동시에)
    STATE["단계"] = "5/6 학습 중"
    procs = {}
    stop = threading.Event()
    errors = {}

    def pipeline(name, short, steps, dev):
        logf = os.path.join(WORK, f"{short}_학습출력.txt")
        env = {"CUDA_VISIBLE_DEVICES": dev}
        try:
            bdir = os.path.join(DS, "data", "Goa_ko", f"binary_{short}")
            if not os.path.exists(os.path.join(bdir, "train.meta")):
                STATE[short] = "전처리 중"
                log(f"{short}: 전처리 시작 (GPU {dev})")
                run([PY, "scripts/binarize.py", "--config", f"configs/{name}.yaml"], cwd=DS, logfile=logf, env=env)
                log(f"{short}: 전처리 끝")
            for attempt in range(1, 4):            # 오류로 멈추면 마지막 체크포인트부터 최대 3번 다시
                if stop.is_set() or last_step(name) >= steps:
                    break
                STATE[short] = "학습 중"
                log(f"{short}: 학습 시작 ({last_step(name)}스텝부터, GPU {dev})")
                with open(logf, "a", encoding="utf-8") as f:
                    p = subprocess.Popen([PY, "scripts/train.py", "--config", f"configs/{name}.yaml",
                                          "--exp_name", name, "--reset"], cwd=DS, stdout=f, stderr=subprocess.STDOUT,
                                         env=dict(os.environ, PYTHONUNBUFFERED="1", **env))
                    procs[short] = p
                    rc = p.wait()
                    procs.pop(short, None)
                if stop.is_set() or last_step(name) >= steps:
                    break
                log(f"{short}: 학습이 오류로 멈춤 (코드 {rc}, {attempt}번째) — 마지막 출력:\n"
                    + "\n".join(open(logf, encoding="utf-8", errors="replace").read().splitlines()[-15:]))
            STATE[short] = f"끝 ({last_step(name)}스텝)"
            log(f"{short}: 학습 끝 — {last_step(name)}스텝")
        except Exception as e:
            errors[short] = e
            STATE[short] = "오류"
            tail = open(logf, encoding="utf-8", errors="replace").read().splitlines()[-20:] if os.path.exists(logf) else []
            log(f"{short}: 오류 — {e}\n" + "\n".join(tail))

    threads = [threading.Thread(target=pipeline, args=("Goa_ko_acoustic", "acoustic", ACOUSTIC_STEPS, dev_a)),
               threading.Thread(target=pipeline, args=("Goa_ko_variance", "variance", VARIANCE_STEPS, dev_v))]
    for th in threads:
        th.start()

    soft_base = None       # 마무리 시간에 들어설 때의 저장 스텝
    ended = set()          # 종료 신호를 보낸 학습
    last_note = time.time()
    while any(th.is_alive() for th in threads):
        time.sleep(20)
        h = hours()
        if time.time() - last_note > 1800:          # 30분마다 기록
            last_note = time.time()
            log(f"진행: 음향 {last_step('Goa_ko_acoustic')}/{ACOUSTIC_STEPS}, "
                f"변이 {last_step('Goa_ko_variance')}/{VARIANCE_STEPS} 스텝 저장됨")
        if h >= SOFT_STOP_H:
            stop.set()                                 # 이제부터는 멈춘 학습을 다시 시작하지 않음
            if soft_base is None:
                soft_base = {s: last_step("Goa_ko_" + s) for s in ("acoustic", "variance")}
                log("마무리 시간 — 다음 체크포인트가 저장되면 학습을 끝내요")
            for short, p in list(procs.items()):
                if short in ended:
                    continue
                s = last_step("Goa_ko_" + short)
                hard = h >= HARD_STOP_H
                if s > soft_base[short] or hard:
                    if not hard:
                        time.sleep(60)                 # 체크포인트 파일 저장이 완전히 끝나도록 기다림
                    log(f"{short}: {'시간 제한이 돼서' if hard else '새 체크포인트 저장 직후'} 학습 종료 ({s}스텝 저장됨)")
                    p.terminate()
                    ended.add(short)
    for th in threads:
        th.join()
    if errors:
        raise RuntimeError("학습 오류: " + ", ".join(f"{k}: {v}" for k, v in errors.items()))
    save_carry(langs)                      # 내보내기가 실패해도 다음 세션은 이어서 학습할 수 있게 먼저 저장
    a_step, v_step = last_step("Goa_ko_acoustic"), last_step("Goa_ko_variance")
    if not a_step or not v_step:
        raise RuntimeError("저장된 체크포인트가 없어서 보이스뱅크를 만들 수 없어요.")

    # 6) ONNX 내보내기 + OpenUtau 보이스뱅크
    STATE["단계"] = "6/6 보이스뱅크 만들기"
    exp_log = os.path.join(WORK, "내보내기_출력.txt")
    for kind, name in (("acoustic", "Goa_ko_acoustic"), ("variance", "Goa_ko_variance")):
        ensure_ckpt_config(name, exp_log)
        for attempt in range(2):
            try:
                run([PY, "scripts/export.py", kind, "--exp", name], cwd=DS, logfile=exp_log,
                    env={"CUDA_VISIBLE_DEVICES": ""})
                break
            except RuntimeError:
                cks = sorted(glob.glob(os.path.join(CK, name, "model_ckpt_steps_*.ckpt")),
                             key=lambda c: int(re.findall(r"steps_(\d+)", c)[0]))
                if attempt or len(cks) < 2:
                    raise RuntimeError(f"{kind} 내보내기 실패:\n" + "\n".join(
                        open(exp_log, encoding="utf-8", errors="replace").read().splitlines()[-20:]))
                log(f"{kind}: 마지막 체크포인트가 깨졌을 수 있어 바로 앞 체크포인트로 다시 내보냄")
                os.rename(cks[-1], cks[-1] + ".broken")
    a_step, v_step = last_step("Goa_ko_acoustic"), last_step("Goa_ko_variance")
    log("ONNX 내보내기 완료")

    A = os.path.join(DS, "artifacts", "Goa_ko_acoustic")
    V = os.path.join(DS, "artifacts", "Goa_ko_variance")
    VBROOT = os.path.join(WORK, "vb")
    VB = os.path.join(VBROOT, VB_NAME)
    # OpenUtau 사전 (모델 음소 이름에 "/" 가 있으면 여러 언어 → 접두사 붙인 사전)
    ph = json.load(open(glob.glob(os.path.join(A, "*.phonemes.json"))[0], encoding="utf-8"))
    dicts = openutau_dicts(langs, prefixed=any("/" in p for p in ph))
    shutil.rmtree(VBROOT, ignore_errors=True)
    shutil.copytree(A, VB)                                       # 맨 위: 음향 모델 + dsconfig.yaml
    for sub in ("", "dsdur", "dspitch", "dsvariance"):           # 음소 길이·음높이·표현 예측: 변이 모델
        if sub:
            shutil.copytree(V, os.path.join(VB, sub))
        for n, text in dicts.items():                            # 표현 예측기는 dsdict.yaml 이름을 찾음
            open(os.path.join(VB, sub, n), "w", encoding="utf-8").write(text)
    for img in ("icon.png", "portrait.png"):                     # 이미지는 Kaggle Input 에 있으면 사용 (저장소엔 안 올림)
        found = glob.glob(os.path.join(INPUT, "**", img), recursive=True)
        if found:
            shutil.copy(found[0], os.path.join(VB, img))
    with open(os.path.join(VB, "character.txt"), "w", encoding="utf-8") as f:
        f.write(f"name={VB_DISPLAY}\nimage=icon.png\n")
    with open(os.path.join(VB, "character.yaml"), "w", encoding="utf-8") as f:
        f.write(f"name: {VB_DISPLAY}\nimage: icon.png\nportrait: portrait.png\nportrait_opacity: 0.8\n"
                "singer_type: diffsinger\ntext_file_encoding: utf-8\n"
                f"default_phonemizer: {langs[0]['phonemizer']}\n")
    open(os.path.join(VB, "readme.txt"), "w", encoding="utf-8").write(readme_text(langs, a_step, v_step))
    vbzip = shutil.make_archive(os.path.join(OUT, VB_NAME), "zip", VBROOT, VB_NAME)
    summary = os.path.join(OUT, "결과_요약.txt")
    open(summary, "w", encoding="utf-8").write(
        f"{VB_DISPLAY} (Kaggle) — {now()} 완료, 걸린 시간 {hours():.1f}시간\n"
        f"음향 모델: {a_step} / {ACOUSTIC_STEPS} 스텝\n"
        f"변이 모델: {v_step} / {VARIANCE_STEPS} 스텝\n\n"
        f"설치 방법\n"
        f"  1) {os.path.basename(oudep) if oudep else '.oudep'} 파일을 OpenUtau 창에 끌어다 놓기 (보코더, 처음 한 번만)\n"
        f"  2) {VB_NAME}.zip 을 OpenUtau 창에 끌어다 놓기\n"
        f"  3) 트랙 가수를 '{VB_DISPLAY}' 로 고르기\n"
        + "".join(f"  - {L['name']} 트랙: 음소화기 '{L['phonemizer'].split('.')[-1]}'\n" for L in langs))
    log(f"보이스뱅크 완성: {VB_NAME}.zip ({os.path.getsize(vbzip) / 1e6:.0f}MB) — 음향 {a_step}스텝, 변이 {v_step}스텝")

    # 드라이브에 올리기 (실패해도 Kaggle Output 에 남아 있음)
    STATE["단계"] = "구글 드라이브에 올리는 중"
    if drive.ok:
        okz = drive.put(vbzip)
        if oudep:
            drive.put(oudep)
        drive.put(summary)
        # 나중에 이어서 학습할 수 있게 마지막 체크포인트도 보관 (실패해도 괜찮음)
        for name in ("Goa_ko_acoustic", "Goa_ko_variance"):
            cks = sorted(glob.glob(os.path.join(CK, name, "model_ckpt_steps_*.ckpt")),
                         key=lambda c: int(re.findall(r"steps_(\d+)", c)[0]))
            if cks:
                drive.put(cks[-1], sub=f"이어서_학습용/{name}")
                drive.put(os.path.join(CK, name, "config.yaml"), sub=f"이어서_학습용/{name}") \
                    if os.path.exists(os.path.join(CK, name, "config.yaml")) else None
        log("구글 드라이브 저장 완료" if okz else "구글 드라이브에 보이스뱅크를 못 올렸어요 — Kaggle Output 에서 받아 주세요")
    else:
        log("구글 드라이브가 연결 안 돼서 Kaggle Output 에만 저장했어요")
    STATE["단계"] = "완료"


if __name__ == "__main__":      # 시험할 때는 함수만 불러다 쓸 수 있게 (Kaggle 노트북은 __main__ 으로 실행)
  try:
    main()
    write_auto_state(True)
  except Exception as e:
      STATE["단계"] = "오류로 멈춤"
      log(f"[오류] {e}")
      write_auto_state(False, e)
      raise
  finally:
      try:
          write_progress(final=True)
          drive.put(PROGRESS, "진행상황.txt")
          drive.put(LOG)
          for f in glob.glob(os.path.join(WORK, "*_학습출력.txt")) + glob.glob(os.path.join(WORK, "내보내기_출력.txt")):
              shutil.copy(f, OUT)
      except Exception as e2:
          print("마무리 오류:", e2, flush=True)
