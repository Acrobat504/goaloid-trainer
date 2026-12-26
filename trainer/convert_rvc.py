# Applio(RVC)로 곡을 Goa 목소리로 바꾸기 (GPU 한 장마다 하나씩 실행)
# 사용법: python convert_rvc.py <Applio 폴더> <원본 폴더> <출력 폴더> <모델.pth> <인덱스.index> <곡 이름 목록 파일>
# 환경 변수 GOA_PITCH: 반음 단위 조옮김 (-12 = 한 옥타브 아래)
#          GOA_INDEX_RATE: Goa 학습 음성 조각을 섞는 비율 (높을수록 음색이 Goa에 가깝지만 발음이 흐려짐)
#          GOA_PROTECT: 무성 자음·숨소리 보호 (낮을수록 원본 자음을 더 살림, 0.5 = 보호 안 함)
import os, sys, numpy as np, soundfile as sf, soxr
applio, src, dst, pth, idx, names = sys.argv[1:7]
os.chdir(applio); sys.path.insert(0, applio)
from rvc.infer.infer import VoiceConverter
vc = VoiceConverter()
CHUNK, SEARCH, OUT_SR = 30, 5, 44100

def cut_points(y, sr):
    """약 30초마다 앞뒤 5초 안에서 가장 조용한 곳을 자르는 지점으로"""
    hop = sr // 100
    rms = np.sqrt(np.convolve(y ** 2, np.ones(hop * 5) / (hop * 5), "same")[::hop])
    pts, pos = [0], CHUNK
    while pos < len(y) / sr - SEARCH:
        a, b = int((pos - SEARCH) * 100), int((pos + SEARCH) * 100)
        k = a + int(np.argmin(rms[a:b])); pts.append(k * hop); pos = k / 100 + CHUNK
    pts.append(len(y)); return pts

for name in open(names).read().split():
    out = os.path.join(dst, name + ".wav")
    if os.path.exists(out):
        continue
    y, sr = sf.read(os.path.join(src, name + ".wav"))
    if y.ndim > 1:
        y = y.mean(axis=1)
    pts, parts = cut_points(y, sr), []
    for j in range(len(pts) - 1):
        seg = y[pts[j]:pts[j + 1]]
        tin, tout = os.path.join(dst, f"_in{j}_{name}.wav"), os.path.join(dst, f"_out{j}_{name}.wav")
        sf.write(tin, seg, sr, subtype="FLOAT")
        vc.convert_audio(audio_input_path=tin, audio_output_path=tout, model_path=pth, index_path=idx,
                         pitch=int(os.environ.get("GOA_PITCH", "0")), f0_method="rmvpe", index_rate=float(os.environ.get("GOA_INDEX_RATE", "0.5")),
                         protect=float(os.environ.get("GOA_PROTECT", "0.33")), volume_envelope=1.0, embedder_model="contentvec", resample_sr=0,
                         export_format="WAV")
        z, zsr = sf.read(tout)
        z = soxr.resample(z, zsr, OUT_SR, quality="VHQ")
        n = int(round(len(seg) * OUT_SR / sr))
        parts.append(np.pad(z, (0, max(0, n - len(z))))[:n])
        os.remove(tin); os.remove(tout)
    res = np.concatenate(parts)
    n = int(round(len(y) * OUT_SR / sr))
    res = np.pad(res, (0, max(0, n - len(res))))[:n]
    sf.write(out + ".tmp.wav", res, OUT_SR, subtype="PCM_16")
    os.replace(out + ".tmp.wav", out)
    print("변환", name, flush=True)
