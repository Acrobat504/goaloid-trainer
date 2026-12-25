# Kaggle 에 올릴 짧은 노트북(goaloid_kaggle.ipynb) 만들기
# 노트북은 실행할 때마다 이 저장소의 최신 코드를 받아서 trainer/train.py 를 돌림
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

MD = """# 고아로이드 학습기 (Kaggle)

**Save Version → Save & Run All (Commit)** 으로 실행하면 브라우저를 꺼도 끝까지 돌아가요.
실행할 때마다 GitHub 저장소 `Acrobat504/goaloid-trainer` 의 최신 학습 코드를 받아서 써요.

실행 전에 확인할 것
1. 오른쪽 **Input** 에 Goa RVC 모델(.pth, .index)이 든 데이터셋이 붙어 있는지 (아이콘·포트레이트 이미지도 같이 넣어 두면 음원에 들어가요)
2. **Accelerator: GPU T4 x2**, **Internet: On**
3. **Add-ons → Secrets** 에 `GDRIVE_TOKEN` 이 있고 **Attached** 가 켜져 있는지

아래 `LANGS` 에 학습할 언어를 적어요. 비워 두면 저장소에 있는 언어 전부를 학습해요.
결과는 구글 드라이브 `고아로이드_KO_학습결과` 폴더와 이 노트북의 **Output** 에 생겨요.
"""

CODE = '''# 학습할 언어 (저장소 langs/ 폴더 이름, 쉼표로 구분. 비우면 전부)
LANGS = "ko,en,ja"
REPO = "Acrobat504/goaloid-trainer"
BRANCH = "main"

# ── 아래는 고치지 않아도 돼요: 최신 학습 코드를 받아서 실행 ──
import os, sys, shutil, zipfile, urllib.request, runpy
os.environ["MPLBACKEND"] = "Agg"
os.environ["GOA_LANGS"] = LANGS
dst = "/tmp/goaloid-trainer"
shutil.rmtree(dst, ignore_errors=True)
zpath = "/tmp/_trainer.zip"
urllib.request.urlretrieve(f"https://github.com/{REPO}/archive/refs/heads/{BRANCH}.zip", zpath)
with zipfile.ZipFile(zpath) as z:
    z.extractall("/tmp")
    top = z.namelist()[0].split("/")[0]
os.rename(os.path.join("/tmp", top), dst)
print("학습 코드 받음:", REPO, BRANCH)
runpy.run_path(os.path.join(dst, "trainer", "train.py"), run_name="__main__")
'''


def lines(t):
    return t.splitlines(keepends=True)


nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": lines(MD)},
        {"cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [], "source": lines(CODE)},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                   "language": "python", "sourceType": "notebook", "dataSources": []},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
out = os.path.join(HERE, "goaloid_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", out)
