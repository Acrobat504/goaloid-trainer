# 완성된 고아로이드(OpenUtau용 DiffSinger 음원)를 "결" 앱용 음원으로 바꿔요.
#   python tools/gyeol_pack.py <음원 zip 또는 폴더> <보코더 .oudep 또는 폴더> <결과 폴더> --version 2026.12.26
# 하는 일
#   1) 여러 폴더에 똑같이 들어 있는 모델은 하나만 남김
#   2) 큰 가중치를 절반 크기(float16)로 저장하고, 읽을 때 float32로 되돌림 → 내려받는 크기가 절반, 계산은 그대로
#   3) 모델 안의 무작위 잡음을 입력으로 꺼냄 → 앱이 같은 악보를 항상 똑같이 부르게 할 수 있음
#   4) 파일마다 SHA-256을 적은 voice.json 을 만듦. 앱은 이 파일만 보고 바뀐 것만 받음
#   5) --code-file 을 주면 고아로이드 모델을 초대 코드로 잠금(AES-256-GCM). 코드가 없으면 열 수 없음
#      이미 공개된 보코더와 출처 안내문은 잠그지 않음
# 사진(icon.png, portrait.png)과 원본 RVC 모델은 넣지 않아요.
# 필요한 것: pip install numpy onnx onnxruntime pyyaml cryptography
import argparse, base64, glob, hashlib, hmac, json, os, re, shutil, sys, tempfile, zipfile
import numpy as np, onnx, yaml
from onnx import helper, numpy_helper, TensorProto as T

FORMAT = 1                      # 앱이 읽을 수 있는 형식 번호. 구조가 바뀌면 올림


def open_dir(p, tmp):
    """zip/oudep 이면 풀고, 폴더면 그대로 돌려줌"""
    if os.path.isdir(p):
        return p
    d = tempfile.mkdtemp(dir=tmp)
    with zipfile.ZipFile(p) as z:
        z.extractall(d)
    return d


def find_root(d):
    """dsconfig.yaml 이 있는 가장 바깥 폴더"""
    hits = sorted(glob.glob(os.path.join(d, "**", "dsconfig.yaml"), recursive=True), key=lambda x: x.count(os.sep))
    if not hits:
        sys.exit("dsconfig.yaml 이 없어요. OpenUtau용 DiffSinger 음원인지 확인해 주세요.")
    return os.path.dirname(hits[0])


def noise_input(m):
    """RandomNormalLike 를 모델 입력 noise 로 바꿈. 모양은 잡음이 원래 만들던 것과 같음"""
    g = m.graph
    rn = [n for n in g.node if n.op_type in ("RandomNormalLike", "RandomNormal")]
    if len(rn) != 1:
        return False
    # 결과 이름은 그대로 두고 내용만 입력에서 받아 옴 (반복문 안에서도 이 이름을 쓰기 때문)
    at = list(g.node).index(rn[0])
    keep = helper.make_node("Identity", ["noise"], [rn[0].output[0]], name="noise_in")
    g.node.remove(rn[0])
    g.node.insert(at, keep)
    g.input.append(helper.make_tensor_value_info("noise", T.FLOAT, [None] * 4))
    while True:                                                   # 이제 안 쓰는 계산 정리
        used = {x for n in g.node for x in n.input} | {o.name for o in g.output} | _inner(g)
        dead = [n for n in g.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    return True


def _inner(g):
    """반복문(Loop/If) 안에서 바깥 값을 쓰는 이름들"""
    s = set()
    for n in g.node:
        for a in n.attribute:
            for sub in ([a.g] if a.type == 5 else list(a.graphs) if a.type == 10 else []):
                s |= {x for q in sub.node for x in q.input} | _inner(sub) | {o.name for o in sub.output}
    return s


def half(m):
    """큰 float32 가중치를 float16 으로 저장하고 Cast 로 되돌림"""
    g, cast = m.graph, []
    for i, t in enumerate(g.initializer):
        if t.data_type != T.FLOAT:
            continue
        a = numpy_helper.to_array(t)
        if a.size < 1024 or np.abs(a).max() > 60000:
            continue
        name = t.name
        t2 = numpy_helper.from_array(a.astype(np.float16), name + "__f16")
        g.initializer[i].CopyFrom(t2)
        cast.append(helper.make_node("Cast", [name + "__f16"], [name], to=T.FLOAT, name="f16_" + str(i)))
    for n in reversed(cast):
        g.node.insert(0, n)


def convert(src, dst):
    m = onnx.load(src)
    noisy = noise_input(m)
    half(m)
    del m.metadata_props[:]
    onnx.save(m, dst)
    return noisy


def check_models(out, noisy):
    """바꾼 모델이 실제로 열리는지 확인. 깨진 음원이 자동으로 배포되는 일을 막음"""
    try:
        import onnxruntime as ort
    except ImportError:
        return print("onnxruntime 이 없어서 모델 열기 확인은 건너뜀")
    for k, noise in noisy.items():
        s = ort.InferenceSession(os.path.join(out, k + ".onnx"), providers=["CPUExecutionProvider"])
        if noise != ("noise" in [i.name for i in s.get_inputs()]):
            sys.exit(f"{k} 모델의 입력이 예상과 달라요.")
        del s
    print("모델 열기 확인: 모두 정상")


def lock(out, files, code):
    """코드에서 만든 열쇠로 파일을 잠금. 내용이 같으면 잠근 결과도 같아서, 앱이 안 바뀐 파일을 다시 받지 않음"""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    clean = re.sub(r"[^A-Z0-9]", "", code.upper())
    if len(clean) < 20:
        sys.exit("초대 코드가 너무 짧아요. 20자 이상이어야 안전해요.")
    salt = b"gyeol-goaloid-v1"
    key = hashlib.scrypt(clean.encode(), salt=salt, n=32768, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)
    for f, x in files.items():
        if not f.endswith(".onnx") or f == "vocoder.onnx":
            continue
        p = os.path.join(out, f)
        nonce = hmac.new(key, ("nonce:" + f + ":" + x["sha256"]).encode(), hashlib.sha256).digest()[:12]
        b = b"GYE1" + nonce + AESGCM(key).encrypt(nonce, open(p, "rb").read(), None)
        x.update(asset=f + ".lock", locked=True, esize=len(b), esha=hashlib.sha256(b).hexdigest())
        open(p + ".lock", "wb").write(b)
        os.remove(p)
    return {"salt": base64.b64encode(salt).decode(), "check": hmac.new(key, b"check", hashlib.sha256).hexdigest()[:32]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voicebank"); ap.add_argument("vocoder"); ap.add_argument("out")
    ap.add_argument("--version", required=True, help="예: 2026.12.26 — 숫자와 점만")
    ap.add_argument("--name", default="")
    ap.add_argument("--base", default="", help="파일을 올려 둘 주소 (끝에 / 포함)")
    ap.add_argument("--run", default="", help="어느 학습 결과인지 적어 두는 이름 (같은 결과를 두 번 배포하지 않으려고)")
    ap.add_argument("--code-file", default="", help="초대 코드가 적힌 파일. 기록에 남지 않게 값이 아니라 파일로 받음")
    a = ap.parse_args()
    if not re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}(\.\d+)?", a.version):
        sys.exit("버전은 2026.12.26 처럼 적어 주세요.")
    tmp = tempfile.mkdtemp()
    os.makedirs(a.out, exist_ok=True)
    try:
        R, V = find_root(open_dir(a.voicebank, tmp)), open_dir(a.vocoder, tmp)
        rd = lambda *p: yaml.safe_load(open(os.path.join(R, *p), encoding="utf-8"))
        top, sub = rd("dsconfig.yaml"), rd("dsdur", "dsconfig.yaml")
        vocf = glob.glob(os.path.join(V, "**", "vocoder.yaml"), recursive=True)
        voc = yaml.safe_load(open(vocf[0], encoding="utf-8"))
        if top["vocoder"] != voc["name"]:
            sys.exit(f"음원이 쓰는 보코더({top['vocoder']})와 넣은 보코더({voc['name']})가 달라요.")
        phs = json.load(open(os.path.join(R, top["phonemes"]), encoding="utf-8"))
        vph = json.load(open(os.path.join(R, "dsdur", sub["phonemes"]), encoding="utf-8"))
        models, seen = {}, {}
        jobs = {"acoustic": os.path.join(R, top["acoustic"]), "vocoder": os.path.join(os.path.dirname(vocf[0]), voc["model"])}
        for key, folder in (("linguistic", "dsdur"), ("dur", "dsdur"), ("pitch", "dspitch"), ("variance", "dsvariance")):
            c = os.path.join(R, folder, "dsconfig.yaml")
            if os.path.exists(c):
                y = yaml.safe_load(open(c, encoding="utf-8"))
                if y.get(key):
                    jobs[key] = os.path.join(R, folder, y[key])
        for folder in ("dspitch", "dsvariance"):                    # 언어 모델이 폴더마다 같은지 확인
            c = os.path.join(R, folder, "dsconfig.yaml")
            if os.path.exists(c):
                y = yaml.safe_load(open(c, encoding="utf-8"))
                h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
                if h(os.path.join(R, folder, y["linguistic"])) != h(jobs["linguistic"]):
                    sys.exit(f"{folder} 의 언어 모델이 dsdur 와 달라서 아직 바꿀 수 없어요.")
        if top.get("use_lang_id") or top.get("use_spk_id") or top.get("speakers"):
            sys.exit("언어 ID나 여러 가수를 쓰는 음원은 아직 바꿀 수 없어요.")
        noisy = {}
        for k, p in jobs.items():
            dst = os.path.join(a.out, k + ".onnx")
            noisy[k] = convert(p, dst)
            print(f"{k}: {os.path.getsize(p) / 1e6:.0f}MB → {os.path.getsize(dst) / 1e6:.0f}MB")
        check_models(a.out, noisy)
        files = {}
        notice = [p for p in glob.glob(os.path.join(os.path.dirname(vocf[0]), "NOTICE.txt"))]
        if notice:
            shutil.copy(notice[0], os.path.join(a.out, "vocoder-NOTICE.txt"))
        readme = os.path.join(R, "readme.txt")
        if os.path.exists(readme):
            shutil.copy(readme, os.path.join(a.out, "readme.txt"))
        for f in sorted(os.listdir(a.out)):
            if f == "voice.json":
                continue
            b = open(os.path.join(a.out, f), "rb").read()
            files[f] = {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        char = {}
        for n in ("character.yaml",):
            if os.path.exists(os.path.join(R, n)):
                char = rd(n)
        langs = sorted({p.split("/")[0] for p in phs if "/" in p}, key=lambda x: ("ko", "en", "ja").index(x) if x in ("ko", "en", "ja") else 9) or \
            ["ko" if "eu" in phs else "ja" if "cl" in phs else "en"]
        rng = (top.get("augmentation_args") or {}).get("random_pitch_shifting", {}).get("range") or [0, 0]
        meta = {
            "format": FORMAT, "id": "goaloid", "version": a.version, "name": a.name or char.get("name") or "고아로이드",
            "langs": langs, "prefixed": any("/" in p for p in phs), "phonemes": phs, "variancePhonemes": None if vph == phs else vph,
            "sampleRate": top["sample_rate"], "hop": top["hop_size"], "mels": top["num_mel_bins"], "depth": top.get("max_depth", 1.0),
            "embeds": [k for k in ("energy", "breathiness", "voicing", "tension") if top.get(f"use_{k}_embed")],
            "predicts": [k for k in ("energy", "breathiness", "voicing", "tension") if (rd("dsvariance", "dsconfig.yaml") if "variance" in jobs else {}).get(f"predict_{k}")],
            "keyShift": [float(x) for x in rng], "noise": {k: v for k, v in noisy.items() if v},
            "best": [45, 60],                                         # 가장 자연스러운 음역 A2~C4
            "license": "CC BY-NC-SA 4.0 (비상업적 이용만, 출처 표시, 같은 조건으로 공유)",
            "credits": [
                "목소리: Goa — Applio(RVC) 모델 (만든 사람: 정다니엘 / Jung Daniel)",
                "학습 데이터: CSD: Children's Song Dataset (Soonbeom Choi 외, CC BY-NC-SA 4.0)" + (", PJS corpus (Junya Koguchi, Shinnosuke Takamichi, CC BY-SA 4.0), PJS Manual Labels (UtaUtaUtau, CC BY-SA 4.0)" if "ja" in langs else ""),
                "학습: DiffSinger (openvpi, Apache-2.0), 변환: Applio (IAHispano, MIT)",
                f"보코더: {voc['name']} (OpenVPI Team, CC BY-NC-SA 4.0). 가중치 저장 형식을 float16으로 바꿈",
                "자세한 출처: https://github.com/Acrobat504/goaloid-trainer"],
            "run": a.run, "base": a.base, "files": files}
        if a.code_file:
            meta["lock"] = lock(a.out, files, open(a.code_file, encoding="utf-8").read())
        json.dump(meta, open(os.path.join(a.out, "voice.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"완성: {meta['name']} {a.version}, 언어 {langs}, 모두 {sum(f['size'] for f in files.values()) / 1e6:.0f}MB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
