# 고아로이드 자동 학습 — Kaggle 에서 실행되는 파일
# GitHub Actions(auto/orchestrate.py)가 아래 P 값을 채워서 Kaggle 에 올려요. 직접 고칠 필요 없어요.
#   1) 저장소를 정해진 커밋으로 받기
#   2) 지난 세션의 Output(이어서 학습용 carry 폴더)이 Input 에 붙어 있으면 거기서 이어서
#   3) trainer/train.py 실행 → /kaggle/working 에 보이스뱅크, 기록, 다음 세션용 carry 폴더가 남음
import os, sys, glob, json, zipfile, urllib.request, runpy

P = json.loads(r'''__PARAMS__''')

print("고아로이드 자동 학습 — 세션", P["session"], "/ 학습 묶음", P["run_id"], flush=True)
src_zip = "/tmp/goaloid-src.zip"
for i in range(5):
    try:
        urllib.request.urlretrieve(f"https://github.com/{P['repo']}/archive/{P['sha']}.zip", src_zip)
        break
    except Exception as e:
        print("저장소 받기 재시도:", e, flush=True)
zipfile.ZipFile(src_zip).extractall("/tmp/goaloid-src")
root = glob.glob("/tmp/goaloid-src/*/trainer/train.py")[0].rsplit("/trainer/", 1)[0]

env = {
    "MPLBACKEND": "Agg",                      # Kaggle 기본 그림 설정 때문에 전처리가 멈추는 문제 방지
    "GOA_REPO": root,
    "GOA_LANGS": P["langs"],
    "GOA_ACOUSTIC_STEPS": str(P["acoustic_steps"]),
    "GOA_VARIANCE_STEPS": str(P["variance_steps"]),
    "GOA_INDEX_RATE": str(P["rvc_index_rate"]),
    "GOA_PROTECT": str(P["rvc_protect"]),
    "GOA_RUN_ID": P["run_id"],
    "GOA_SESSION": str(P["session"]),
    "GOA_CARRY_OUT": "/kaggle/working/carry",
}
carry = sorted(glob.glob("/kaggle/input/**/carry/meta.json", recursive=True))
if carry:
    env["GOA_CARRY_IN"] = os.path.dirname(carry[0])
    print("지난 세션 자료:", env["GOA_CARRY_IN"], flush=True)
os.environ.update(env)
sys.argv = ["train.py"]
runpy.run_path(os.path.join(root, "trainer", "train.py"), run_name="__main__")
