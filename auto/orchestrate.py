# 고아로이드 자동 학습 관리자 — GitHub Actions 에서 30분마다 실행돼요.
# 컴퓨터를 켜 두지 않아도 Kaggle 무료 GPU 로 학습을 이어 가요.
#   - auto/plan.json : 무엇을 학습할지 (사람이나 Claude 가 고침)
#   - auto/state.json: 지금 어디까지 했는지 (이 파일이 고침, 공개 저장소라 비밀값·사용자 이름은 넣지 않음)
# 한 번 실행될 때 하는 일
#   1) 학습 중인 Kaggle 세션이 있으면 상태만 확인
#   2) 세션이 끝났으면 결과를 받아 구글 드라이브에 올리고, 목표 스텝이 남았으면 다음 세션을 시작
#      (세션 A ↔ B 를 번갈아 쓰고, 다음 세션은 앞 세션의 Output 을 Input 으로 붙여 이어서 학습)
#   3) plan.json 의 run_id 가 바뀌면 새 학습 묶음을 처음부터 시작
# 필요한 GitHub Secrets: KAGGLE_API_TOKEN (필수), GDRIVE_TOKEN (선택 — 있으면 결과를 드라이브에 올림)
import os, sys, json, csv, io, re, time, shutil, subprocess, tempfile, datetime, zipfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HERE)
PLAN = os.path.join(HERE, "plan.json")
STATE = os.path.join(HERE, "state.json")
KAGGLE = os.environ.get("GOA_KAGGLE_CMD", "kaggle").split()     # 시험할 때 가짜 kaggle 명령으로 바꿀 수 있음
REPO = os.environ.get("GITHUB_REPOSITORY", "Acrobat504/goaloid-trainer")
SHA = os.environ.get("GITHUB_SHA", "main")
KERNELS = {"a": "goaloid-auto-a", "b": "goaloid-auto-b"}         # 번갈아 쓰는 Kaggle 노트북 이름
DRIVE_FOLDER = "고아로이드_KO_학습결과/자동학습"
MAX_FAILS = 2                                                     # 같은 세션 오류를 이 횟수까지 다시 시도
QUOTA_WAIT_HOURS = 3                                              # 원본 파일 받기 한도 초과면 이만큼 쉬었다가 다시
MAX_QUOTA_WAITS = 8                                               # 한도 초과 기다림은 이 횟수까지 (약 하루)


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")


def mask(v):
    """GitHub Actions 기록(공개)에 이 값이 나오면 *** 로 가림"""
    if v and os.environ.get("GITHUB_ACTIONS"):
        print(f"::add-mask::{v}", flush=True)


def kg(*args, check=True, timeout=600):
    r = subprocess.run(KAGGLE + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"kaggle {args[0]} {args[1] if len(args) > 1 else ''} 실패: {r.stdout.strip()[-600:]}")
    return r


def load(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return default


USER = None                     # Kaggle 사용자 이름 (공개 상태 파일에는 절대 안 남김)


def scrub(v):
    """상태 파일에 들어갈 글자에서 Kaggle 사용자 이름을 지움"""
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, str) and USER:
        return re.sub(re.escape(USER), "<사용자>", v, flags=re.I)
    return v


def save_state(st):
    """바뀐 내용이 있을 때만 저장 (그래야 30분마다 쓸데없는 커밋이 안 생김)"""
    st["history"] = st.get("history", [])[-30:]
    st = scrub(st)
    old = load(STATE, {})
    if {k: v for k, v in old.items() if k != "updated"} == {k: v for k, v in st.items() if k != "updated"}:
        return print("상태 변화 없음")
    st["updated"] = now()
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("상태:", st.get("status"), "—", st.get("message", ""), flush=True)


# ───────────── Kaggle ─────────────
def find_user_and_dataset(plan):
    """내 Kaggle 데이터셋 목록에서 사용자 이름과 Goa RVC 모델 데이터셋을 찾음"""
    out = kg("datasets", "list", "--mine", "--csv").stdout
    lines = [l for l in out.splitlines() if l.strip()]
    start = next((i for i, l in enumerate(lines) if l.startswith("ref,")), None)
    if start is None:
        raise RuntimeError("Kaggle 데이터셋 목록을 읽지 못했어요: " + out[-300:])
    refs = [row["ref"] for row in csv.DictReader(io.StringIO("\n".join(lines[start:])))]
    if not refs:
        raise RuntimeError("Kaggle 에 데이터셋이 없어요. Goa RVC 모델(.pth, .index)을 비공개 데이터셋으로 올려 주세요.")
    global USER
    user = USER = refs[0].split("/")[0]
    mask(user)
    want = (plan.get("dataset") or "").strip()
    if want:
        ref = want if "/" in want else f"{user}/{want}"
        return user, ref
    cands = sorted(refs, key=lambda r: ("goa" not in r.lower(), r))
    for ref in cands:
        files = kg("datasets", "files", ref, "--csv", check=False).stdout
        if ".pth" in files and ".index" in files:
            return user, ref
    raise RuntimeError("Goa RVC 모델(.pth + .index)이 든 데이터셋을 못 찾았어요. plan.json 의 dataset 에 이름을 적어 주세요.")


def kernel_status(user, k):
    out = kg("kernels", "status", f"{user}/{KERNELS[k]}", check=False).stdout.lower()
    for word, st in (("running", "running"), ("queued", "running"), ("complete", "complete"),
                     ("cancel", "error"), ("error", "error")):
        if word in out:
            return st
    return "unknown:" + out.strip()[-200:]


def latest_sha():
    """Kaggle 에 올릴 코드 버전: main 의 최신 커밋. 이 실행이 몇 시간 감시하는 사이 main 에 올라간 수정도
    다시 시도하는 세션에 바로 들어가게 (못 알아내면 이 실행이 시작된 커밋)"""
    try:
        r = subprocess.run(["git", "ls-remote", "origin", "refs/heads/main"], cwd=REPO_DIR, timeout=60,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        sha = r.stdout.split()[0] if r.returncode == 0 and r.stdout.strip() else ""
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    except Exception as e:
        print("최신 커밋 확인 실패:", e, flush=True)
    return SHA


def push(user, dataset, plan, st, k, source):
    """세션 하나를 Kaggle 에 올려 실행 (k: a/b, source: 이어 받을 앞 세션 노트북 a/b 또는 None)"""
    params = {"repo": REPO, "sha": latest_sha(), "run_id": plan["run_id"], "session": st["session"],
              "langs": plan["langs"], "acoustic_steps": plan["acoustic_steps"], "variance_steps": plan["variance_steps"],
              "rvc_index_rate": plan.get("rvc_index_rate", 0.5), "rvc_protect": plan.get("rvc_protect", 0.33)}
    d = tempfile.mkdtemp()
    code = open(os.path.join(HERE, "kernel_entry.py"), encoding="utf-8").read()
    open(os.path.join(d, "goaloid_auto.py"), "w", encoding="utf-8").write(
        code.replace("__PARAMS__", json.dumps(params, ensure_ascii=False)))
    meta = {"id": f"{user}/{KERNELS[k]}", "title": KERNELS[k], "code_file": "goaloid_auto.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [dataset],
            "kernel_sources": [f"{user}/{KERNELS[source]}"] if source else [],
            "competition_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    r = kg("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4", check=False)
    if r.returncode and ("unrecognized" in r.stdout or "no such option" in r.stdout.lower()):
        r = kg("kernels", "push", "-p", d, check=False)          # 예전 kaggle 명령: GPU 종류 지정 없이
    shutil.rmtree(d, ignore_errors=True)
    text = r.stdout.strip()
    if r.returncode or "error" in text.lower() and "successfully" not in text.lower():
        raise RuntimeError(text[-500:])
    st.update(status="running", kernel=k, source=source, pushed_at=time.time(), pushed=now())
    print(f"세션 {st['session']} 시작 (노트북 {k}, 이어 받기: {source or '없음'})", flush=True)


def fetch_outputs(user, k, dst):
    """세션 결과 중 작은 파일과 보이스뱅크만 받음 (이어서 학습용 carry 폴더는 받지 않음)"""
    os.makedirs(dst, exist_ok=True)
    pat = r"^(?!carry/).*\.(json|txt|zip|oudep|log)$"
    r = kg("kernels", "output", f"{user}/{KERNELS[k]}", "-p", dst, "--file-pattern", pat, check=False, timeout=3600)
    if r.returncode:
        kg("kernels", "output", f"{user}/{KERNELS[k]}", "-p", dst, check=False, timeout=3600)
        shutil.rmtree(os.path.join(dst, "carry"), ignore_errors=True)
    return load(os.path.join(dst, "자동학습_상태.json"), None)


def is_source_quota(err, dst):
    """원본(공개 구글 드라이브 파일)의 받기 한도 초과로 끝난 세션인지"""
    if "GDRIVE_QUOTA" in (err or ""):
        return True
    if "gdown" not in (err or ""):
        return False
    for f in os.listdir(dst):                    # 예전 학습기: 표시가 없으니 노트북 기록에서 찾음
        if f.endswith((".log", ".txt")):
            t = open(os.path.join(dst, f), encoding="utf-8", errors="replace").read().lower()
            if "too many users have viewed or downloaded" in t:
                return True
    return False


def log_tail(dst, n=25):
    for name in ("학습_기록.txt",) + tuple(f for f in os.listdir(dst) if f.endswith(".log")):
        p = os.path.join(dst, name)
        if os.path.exists(p):
            lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
            return "\n".join(lines[-n:])
    return ""


# ───────────── 구글 드라이브 ─────────────
def parse_token(raw):
    """rclone authorize 출력에서 토큰을 꺼냄 (trainer/train.py 와 같은 방식)"""
    import base64
    raw = (raw or "").strip()
    a, b = raw.find("{"), raw.rfind("}")
    if a != -1 and b > a:
        try:
            t = json.loads(raw[a:b + 1])
            if isinstance(t, dict) and t.get("refresh_token"):
                return t
        except Exception:
            pass
    seg = raw.split("--->", 1)[-1].split("<---", 1)[0]
    for word in sorted(re.findall(r"[A-Za-z0-9+/_=-]{20,}", seg), key=len, reverse=True):
        w = word.rstrip("=")
        for dec in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                m = json.loads(dec(w + "=" * (-len(w) % 4)))
            except Exception:
                continue
            tok = m.get("token", m) if isinstance(m, dict) else None
            if isinstance(tok, str):
                try:
                    tok = json.loads(tok)
                except Exception:
                    continue
            if isinstance(tok, dict) and tok.get("refresh_token"):
                return tok
    return None


def drive_upload(files, sub):
    """GDRIVE_TOKEN 이 있으면 결과 파일을 내 드라이브/고아로이드_KO_학습결과/자동학습/<sub>/ 에 올림"""
    tok = parse_token(os.environ.get("GDRIVE_TOKEN", ""))
    if not tok:
        return "드라이브 키 없음 — 결과는 Kaggle 노트북 Output 에 있어요"
    d = tempfile.mkdtemp()
    conf, rc = os.path.join(d, "rclone.conf"), shutil.which("rclone")
    open(conf, "w").write("[gdrive]\ntype = drive\nscope = drive.file\ntoken = " + json.dumps(tok) + "\n")
    if not rc:
        z = os.path.join(d, "rclone.zip")
        # 기본 Python User-Agent 는 downloads.rclone.org 가 403 으로 막아서 curl 처럼 보이게 받음
        req = urllib.request.Request("https://downloads.rclone.org/rclone-current-linux-amd64.zip",
                                     headers={"User-Agent": "curl/8.5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(z, "wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(z) as zf:
            m = [n for n in zf.namelist() if n.endswith("/rclone")][0]
            rc = os.path.join(d, "rclone")
            open(rc, "wb").write(zf.read(m))
        os.chmod(rc, 0o755)
    bad = []
    for f in files:
        r = subprocess.run([rc, "--config", conf, "copyto", f, f"gdrive:{DRIVE_FOLDER}/{sub}/{os.path.basename(f)}",
                            "--retries", "5", "--drive-chunk-size", "64M"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            bad.append(os.path.basename(f))
    shutil.rmtree(d, ignore_errors=True)
    return "드라이브 업로드 실패: " + ", ".join(bad) if bad else "드라이브에 올림"


# ───────────── 한 번 확인 ─────────────
def tick():
    plan = load(PLAN, {})
    st = load(STATE, {})
    if not os.environ.get("KAGGLE_API_TOKEN") and not os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")) \
            and not os.environ.get("GOA_KAGGLE_CMD"):
        st.update(status=st.get("status", "idle"),
                  message="GitHub 저장소 Settings → Secrets and variables → Actions 에 KAGGLE_API_TOKEN 을 넣어 주세요")
        return save_state(st)
    new_run = plan.get("run_id") and plan.get("run_id") != st.get("run_id")
    if st.get("status") != "running" and not new_run and st.get("status") not in ("waiting", "paused"):
        return print("할 일 없음:", st.get("status", "idle"), st.get("message", ""))
    if st.get("status") == "paused" and not plan.get("enabled"):
        return print("멈춰 둔 상태 (plan.json 의 enabled 가 false)")
    if st.get("status") != "running" and not plan.get("enabled"):
        return print("plan.json 의 enabled 가 false 라서 시작하지 않아요")

    user, dataset = find_user_and_dataset(plan)

    # 1) 학습 중인 세션 확인
    if st.get("status") == "running":
        s = kernel_status(user, st["kernel"])
        if s == "running":
            st["message"] = f"세션 {st['session']} 학습 중 ({st.get('pushed', '')} 시작)"
            if new_run:
                st["message"] += " — 새 계획은 이 세션이 끝나면 시작해요"
            return save_state(st)
        if s.startswith("unknown"):
            st["message"] = f"Kaggle 상태를 알 수 없음: {s}"
            return save_state(st)
        dst = tempfile.mkdtemp()
        res = fetch_outputs(user, st["kernel"], dst)
        ok = s == "complete" and res and res.get("ok")
        entry = {"session": st["session"], "kernel": st["kernel"], "result": "완료" if ok else "오류",
                 "acoustic_step": (res or {}).get("acoustic_step"), "variance_step": (res or {}).get("variance_step"),
                 "hours": (res or {}).get("hours"), "time": now()}
        files = [os.path.join(dst, f) for f in os.listdir(dst) if os.path.isfile(os.path.join(dst, f))]
        renamed = []
        for f in files:                                  # 세션마다 기록 파일 이름을 따로
            if f.endswith((".txt", ".json", ".log")):
                b, e = os.path.splitext(f)
                nf = f"{b}_세션{st['session']}{e}"
                os.rename(f, nf)
                renamed.append(nf)
            else:
                renamed.append(f)
        try:                                             # 드라이브 문제로 학습이 멈추지 않게
            entry["drive"] = drive_upload(renamed, st["run_id"]) if renamed else "받은 파일 없음"
        except Exception as e:
            entry["drive"] = f"드라이브 업로드 오류 — 결과는 Kaggle 노트북 Output 에 있어요: {str(e)[-200:]}"
        st.setdefault("history", []).append(entry)
        if res:
            st["acoustic_step"], st["variance_step"] = res.get("acoustic_step"), res.get("variance_step")
        if not ok:
            st["last_error"] = ((res or {}).get("error") or log_tail(dst) or s)[-1500:]
            quota = is_source_quota(st["last_error"], dst)
            shutil.rmtree(dst, ignore_errors=True)
            if quota and not new_run and st.get("quota_waits", 0) < MAX_QUOTA_WAITS:
                # 원본 파일(구글 드라이브)의 받기 한도 초과는 우리 쪽 오류가 아님: 세지 않고 몇 시간 뒤 다시
                st["quota_waits"] = st.get("quota_waits", 0) + 1
                st["retry_after"] = time.time() + QUOTA_WAIT_HOURS * 3600
                st.update(status="waiting", message=(
                    f"세션 {st['session']}: 원본 구글 드라이브 파일 받기 한도 초과 → {QUOTA_WAIT_HOURS}시간 뒤 다시 "
                    f"({st['quota_waits']}/{MAX_QUOTA_WAITS})"))
                return save_state(st)
            st["fail_count"] = st.get("fail_count", 0) + 1
            if st["fail_count"] > MAX_FAILS or new_run:
                st.update(status="failed", message=f"세션 {st['session']} 이 {st['fail_count']}번 오류로 멈춤 — last_error 확인")
                if not new_run:
                    return save_state(st)
            else:
                st["message"] = f"세션 {st['session']} 오류 → 다시 시도 ({st['fail_count']}/{MAX_FAILS})"
                try:
                    push(user, dataset, plan, st, st["kernel"], st.get("source"))
                except Exception as e:
                    st.update(status="waiting", message=f"다시 시작 실패(쿼터 부족일 수 있음): {e}")
                return save_state(st)
        else:
            shutil.rmtree(dst, ignore_errors=True)
            st["fail_count"] = 0
            st["quota_waits"] = 0
            st["last_good"] = st["kernel"]
            if new_run:
                pass                                      # 아래에서 새 묶음 시작
            elif res.get("done"):
                st.update(status="finished", message=f"목표 스텝 도달 — {res.get('voicebank')} 완성")
                return save_state(st)
            elif st["session"] >= int(plan.get("max_sessions", 4)):
                st.update(status="stopped", message=f"최대 세션 수({plan.get('max_sessions', 4)})에 도달해서 멈춤")
                return save_state(st)
            elif not plan.get("enabled"):
                st.update(status="paused", message="세션 완료. plan.json 의 enabled 가 false 라 다음 세션은 쉼")
                return save_state(st)
            else:
                nxt = "b" if st["kernel"] == "a" else "a"
                st["session"] += 1
                try:
                    push(user, dataset, plan, st, nxt, st["last_good"])
                    st["message"] = f"세션 {st['session'] - 1} 완료 → 세션 {st['session']} 시작"
                except Exception as e:
                    st.update(status="waiting", kernel=nxt, source=st["last_good"],
                              message=f"다음 세션 시작 실패(쿼터 부족일 수 있음), 30분 뒤 다시: {e}")
                return save_state(st)

    # 2) 쉬는 중/기다리는 중이던 세션 다시 시작
    if not new_run and st.get("status") in ("waiting", "paused") and plan.get("enabled"):
        if time.time() < st.get("retry_after", 0):
            return print("기다리는 중:", st.get("message", ""))
        k = st.get("kernel") or "a"
        try:
            push(user, dataset, plan, st, k, st.get("source"))
            st["message"] = f"세션 {st['session']} 시작"
        except Exception as e:
            st["message"] = f"세션 시작 실패, 30분 뒤 다시: {e}"
        return save_state(st)

    # 3) 새 학습 묶음
    if new_run and plan.get("enabled"):
        hist = st.get("history", [])
        st = {"run_id": plan["run_id"], "session": 1, "fail_count": 0, "history": hist,
              "langs": plan["langs"], "acoustic_target": plan["acoustic_steps"], "variance_target": plan["variance_steps"]}
        try:
            push(user, dataset, plan, st, "a", None)
            st["message"] = f"새 학습 묶음 {plan['run_id']} 세션 1 시작"
        except Exception as e:
            st.update(status="waiting", kernel="a", source=None, message=f"세션 시작 실패, 30분 뒤 다시: {e}")
        return save_state(st)
    save_state(st)


def safe_tick():
    try:
        tick()
        return True
    except Exception as e:
        st = load(STATE, {})
        st["message"] = f"관리자 오류: {str(e)[-800:]}"
        save_state(st)
        print(st["message"], flush=True)
        return False


def snapshot():
    """다음 단계로 넘어갔는지 볼 때 쓰는 상태 요약 (message·updated 는 빼고)"""
    st = load(STATE, {})
    return (st.get("status"), st.get("session"), st.get("kernel"), st.get("fail_count"),
            st.get("quota_waits"), len(st.get("history", [])), st.get("run_id"))


def watch():
    """GitHub 예약 실행은 30분마다가 아니라 몇 시간씩 늦을 때가 많아서, 세션이 끝난 뒤 한참 놀게 돼요.
    그래서 한 번 확인한 뒤에도 학습 중이면 이 실행 안에서 GOA_WATCH_MINUTES 동안 몇 분마다 다시 확인해요.
    상태가 바뀌면(세션 끝 → 다음 세션 시작 등) 바로 멈춰서 워크플로가 state.json 을 저장하게 해요.
    (공개 저장소라 GitHub Actions 시간은 무료. 그동안 온 예약 실행은 줄 서서 기다렸다가 이어서 돌아요.)"""
    budget = float(os.environ.get("GOA_WATCH_MINUTES", "0") or 0) * 60
    interval = max(float(os.environ.get("GOA_WATCH_INTERVAL", "300") or 300), 5)
    t0 = time.time()
    ok = safe_tick()
    while budget > 0 and ok:
        st = load(STATE, {})
        if st.get("status") == "running":
            wait = interval
        elif st.get("status") == "waiting" and st.get("retry_after", 0) > time.time():
            wait = st["retry_after"] - time.time() + 30          # 정해진 기다림이 이 실행 안에 끝나면 그때 다시
        else:
            break
        if time.time() - t0 + wait > budget:
            print(f"확인 시간({budget / 60:.0f}분)이 다 돼서 다음 예약 실행에 넘겨요", flush=True)
            break
        before = snapshot()
        print(f"{now()} — {st.get('message', st.get('status'))} · {wait / 60:.0f}분 뒤 다시 확인", flush=True)
        time.sleep(wait)
        ok = safe_tick()
        if snapshot() != before:
            break


if __name__ == "__main__":
    watch()
    sys.exit(0)                # 상태 파일은 저장되게 실패로 끝내지 않음
