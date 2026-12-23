# 원본 CSD 녹음에서 rmvpe로 f0(음높이) 추출 → 10ms 간격 npy로 저장 (0 = 무성음)
# 사용법: python3 extract_f0.py <wav폴더> <출력폴더> [최대 처리 초]
# 필요한 것: Applio 폴더 (환경 변수 APPLIO_DIR, 기본 ./Applio) 와 그 안의 rmvpe 모델
import os, sys, glob, time
import numpy as np, soundfile as sf, soxr, torch

wav_dir, out_dir = [os.path.abspath(p) for p in sys.argv[1:3]]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
os.makedirs(out_dir, exist_ok=True)
APPLIO = os.path.abspath(os.environ.get("APPLIO_DIR", "Applio"))
os.chdir(APPLIO)
sys.path.insert(0, APPLIO)
from rvc.lib.predictors.RMVPE import RMVPE0Predictor

torch.set_num_threads(2)
model = RMVPE0Predictor("rvc/models/predictors/rmvpe.pt", device="cpu")
t0 = time.time()
for f in sorted(glob.glob(os.path.join(wav_dir, "*.wav"))):
    out = os.path.join(out_dir, os.path.basename(f)[:-4] + ".npy")
    if os.path.exists(out):
        continue
    if time.time() - t0 > limit:
        break
    y, sr = sf.read(f)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y16 = soxr.resample(y, sr, 16000).astype(np.float32)
    with torch.no_grad():
        f0 = model.infer_from_audio(y16, thred=0.03)   # 16kHz, hop 160 → 10ms 간격
    np.save(out, f0.astype(np.float32))
    print(os.path.basename(f), len(f0), "프레임", flush=True)
print("완료", len(glob.glob(os.path.join(out_dir, "*.npy"))), "/ 100")
