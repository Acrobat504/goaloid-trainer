# CSD 원본 라벨 + 음높이 → 음소 정렬 → 쉼표에서 15초 이하 구간으로 자르기 → 구간 목록(segments.csv)
#   변환 음성은 Kaggle 학습기가 만들기 때문에 여기서는 "어느 곡의 몇 초~몇 초" 와 라벨만 저장
#   사용법: python build_segments.py <ko|en> <CSD 언어 폴더> <음높이 폴더> <출력 폴더>
#   GOA_WRITE_WAV=1 이면 원본 음성으로 구간 wav 도 저장 (시험용)
import os, sys, glob, csv
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
import importlib
LANG = sys.argv[1]
align_song = importlib.import_module({"ko": "align", "en": "align_en"}[LANG]).align_song

CSD = sys.argv[2]
F0 = sys.argv[3]
CONV = os.environ.get("GOA_CONV", os.path.join(CSD, "wav"))               # Goa 모델로 변환한 노래 (원본과 길이 동일)
OUT = sys.argv[4]
WRITE_WAV = os.environ.get("GOA_WRITE_WAV") == "1"
MAX_SEG = 15.0                                # 구간 최대 길이(초)
MIN_CUT_REST = 0.15                           # 이 길이 이상의 SP/AP에서만 자름

os.makedirs(os.path.join(OUT, "wavs"), exist_ok=True)
rows = []
skipped = []

for path in sorted(glob.glob(os.path.join(CSD, "csv", "*.csv"))):
    name = os.path.basename(path)[:-4]
    if not os.path.exists(os.path.join(CONV, name + ".wav")):
        print("  변환 전이라 건너뜀:", name)       # 변환이 끝난 곡만 먼저 만들 수 있게
        continue
    if not os.path.exists(os.path.join(F0, name + ".npy")):
        print("  음높이 추출 전이라 건너뜀:", name)
        continue
    groups, total = align_song(name, CSD, F0)
    if WRITE_WAV:
        audio, sr = sf.read(os.path.join(CONV, name + ".wav"))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

    # 자를 수 있는 지점: 길이 MIN_CUT_REST 이상인 쉼표 음소(SP 또는 AP)의 한가운데
    # (그룹 첫 음소가 쉼표여야 자른 뒤 양쪽 구간이 모두 쉼표로 시작·끝남)
    cuts = [0.0]
    cand = []
    for gi, (note, phs) in enumerate(groups):
        p, a, b = phs[0]
        if note == "rest" and p in ("SP", "AP") and b - a >= MIN_CUT_REST:
            cand.append((a + b) / 2)
    seg_start = 0.0
    last_ok = None
    for t in cand:
        if t - seg_start > MAX_SEG and last_ok is not None and last_ok > seg_start:
            cuts.append(last_ok); seg_start = last_ok
        last_ok = t
    if len(cuts) > 1 and total - cuts[-1] < 3.0:
        cuts.pop()                            # 마지막 구간이 3초보다 짧으면 앞 구간에 합침
    cuts.append(total)

    # 구간마다 그룹을 잘라 담기
    for si in range(len(cuts) - 1):
        t0, t1 = cuts[si], cuts[si + 1]
        seg_groups = []
        for note, phs in groups:
            ps = []
            for ph, a, b in phs:
                a2, b2 = max(a, t0), min(b, t1)
                if b2 - a2 > 1e-6:
                    ps.append((ph, a2, b2))
            if ps:
                # 그룹의 첫 음소가 잘려 나갔으면(앞 구간 소속) 남은 자음은 쉼표 그룹으로
                if ps[0][0] != phs[0][0] or ps[0][1] != max(phs[0][1], t0):
                    note = "rest"
                    ps = [("SP", t0, ps[0][1])] + ps if ps[0][1] - t0 > 1e-6 else ps
                seg_groups.append([note, ps])
        # 구간은 반드시 쉼표로 시작·끝나도록 확인
        assert seg_groups[0][1][0][0] in ("SP", "AP"), (name, si)
        # 노래 없이 쉼표만 있는 구간(간주 등)은 DiffSinger가 받지 않으므로 제외
        if all(note == "rest" for note, _ in seg_groups):
            skipped.append(f"{name}_{si:02d}")
            continue
        ph_seq, ph_dur, ph_num, note_seq, note_dur = [], [], [], [], []
        for note, ps in seg_groups:
            for ph, a, b in ps:
                ph_seq.append(ph); ph_dur.append(b - a)
            ph_num.append(len(ps))
            note_seq.append(note); note_dur.append(sum(b - a for _, a, b in ps))
        seg_name = f"{name}_{si:02d}"
        if WRITE_WAV:
            s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
            sf.write(os.path.join(OUT, "wavs", seg_name + ".wav"), audio[s0:s1], sr, subtype="PCM_16")
        assert min(ph_dur) > 0, (seg_name, min(ph_dur))
        rows.append(dict(
            name=seg_name, song=name, t0=f"{t0:.5f}", t1=f"{t1:.5f}",
            ph_seq=" ".join(ph_seq),
            ph_dur=" ".join(f"{d:.5f}" for d in ph_dur),
            ph_num=" ".join(map(str, ph_num)),
            note_seq=" ".join(note_seq),
            note_dur=" ".join(f"{d:.5f}" for d in note_dur),
        ))

with open(os.path.join(OUT, "segments.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["name", "song", "t0", "t1", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur"])
    w.writeheader(); w.writerows(rows)
print("구간 수", len(rows), "/ 쉼표뿐이라 제외", len(skipped))
