# CSD 음절 라벨 + 원본 녹음의 유성음/음량 정보 → 음소 단위 타임라인 (곡 하나씩)
# CSD 음절 시작 = 모음 시작(실측 확인). 초성 자음은 그 앞에, 받침은 음표 끝에 놓음.
import csv, os
import numpy as np, soundfile as sf
from phonemes import split_syllable

HOP = 0.01                                    # f0·음량 프레임 간격 (10ms)
UNVOICED_CAP = {                              # 무성 구간으로 길이를 재는 자음과 최대 길이(초)
    "s": 0.25, "ss": 0.25, "h": 0.15, "ch": 0.18, "jj": 0.15, "j": 0.15,
    "k": 0.15, "kk": 0.15, "t": 0.15, "tt": 0.15, "p": 0.15, "pp": 0.15,
    "g": 0.12, "d": 0.12, "b": 0.12,
}
FIXED = {                                     # 유성 자음(또는 측정 실패 시) 기본 길이(초)
    "n": 0.06, "m": 0.06, "r": 0.035, "g": 0.05, "d": 0.05, "b": 0.05, "j": 0.07,
    "s": 0.10, "ss": 0.12, "h": 0.07, "ch": 0.09, "jj": 0.08,
    "k": 0.06, "kk": 0.06, "t": 0.06, "tt": 0.06, "p": 0.06, "pp": 0.06,
}
MIN_PH = 0.02                                 # 음소 최소 길이
REST_MIN = 0.05                               # 이보다 짧은 틈은 쉼표 대신 앞 음소에 붙임
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


NOTE_SHIFT = int(__import__("os").environ.get("GOA_NOTE_SHIFT", "0"))   # 음표 조옮김 (-12 = 한 옥타브 아래)


def midi_name(p):
    p = p + NOTE_SHIFT
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


def frame_energy_db(y, sr):
    hop = int(sr * HOP)
    n = len(y) // hop
    rms = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    return 20 * np.log10(rms + 1e-9)


def align_song(name, csd_dir, f0_dir):
    y, sr = sf.read(os.path.join(csd_dir, "wav", name + ".wav"))
    if y.ndim > 1:
        y = y.mean(axis=1)
    total = len(y) / sr
    db = frame_energy_db(y, sr)
    f0 = np.load(os.path.join(f0_dir, name + ".npy"))
    m = min(len(db), len(f0))
    voiced, db = f0[:m] > 0, db[:m]
    floor = np.percentile(db, 5)              # 곡의 무음 바닥 음량
    sil_thr = floor + 15                      # 이보다 작으면 무음으로 봄
    breath_thr = floor + 6                    # 쉼표 안에서 이보다 크면 숨소리로 봄 (무음은 바닥 ±3dB에 몰려 있음)

    rows = list(csv.DictReader(open(os.path.join(csd_dir, "csv", name + ".csv"))))
    syl = []
    for r in rows:
        onset, nucleus, coda = split_syllable(r["syllable"])
        syl.append(dict(s=float(r["start"]), e=float(r["end"]), pitch=int(r["pitch"]),
                        onset=onset, nucleus=nucleus, coda=coda))

    def fr(t):
        return int(np.clip(round(t / HOP), 0, m - 1))

    # 1) 모음 시작점 다듬기: 무성 초성이면 ±50ms 안의 무성→유성 전환점으로
    for x in syl:
        x["v"] = x["s"]
        if x["onset"] and x["onset"][0] in UNVOICED_CAP:
            a, b = fr(x["s"] - 0.05), fr(x["s"] + 0.05)
            cand = [k for k in range(max(a, 1), b + 1) if voiced[k] and not voiced[k - 1]]
            if cand:
                k = min(cand, key=lambda k: abs(k * HOP - x["s"]))
                x["v"] = k * HOP

    # 2) 초성 자음 길이
    for i, x in enumerate(syl):
        x["c"] = x["v"]
        if not x["onset"]:
            continue
        c = x["onset"][0]
        prev_v = syl[i - 1]["v"] if i > 0 else 0.0
        after_rest = i == 0 or x["s"] - syl[i - 1]["e"] >= REST_MIN
        dur = None
        if c in UNVOICED_CAP:
            k = fr(x["v"]) - 1
            n = 0
            # 모음 앞쪽으로 무성 프레임을 셈. 쉼표 뒤라면 무음(바닥 음량)에서 멈춤
            while k > 0 and not voiced[k] and n * HOP < UNVOICED_CAP[c]:
                if after_rest and db[k] < sil_thr:
                    break
                k -= 1
                n += 1
            if n >= 2:
                dur = n * HOP
                # 앞 음절이 파열음 받침(K/P/T)으로 끝나면 무성 구간을 받침과 나눔
                if i > 0 and syl[i - 1]["coda"] and syl[i - 1]["coda"][-1] in ("K", "P", "T") and not after_rest:
                    dur *= 0.6
        if dur is None:
            dur = FIXED[c]
        # 앞 음표의 모음이 최소 50ms·40%는 남도록 제한
        if not after_rest:
            room = (x["v"] - prev_v) * 0.6
            dur = min(dur, max(MIN_PH, room), x["v"] - prev_v - 0.05)
        dur = max(MIN_PH, dur)
        x["c"] = x["v"] - dur

    # 3) 곡 전체 음소 타임라인 만들기 (음표 그룹 단위)
    groups = []                               # [note, [(음소, 시작, 끝), ...]]

    def add_rest(t0, t1):
        """쉼표 구간: 숨소리가 있으면 AP, 없으면 SP"""
        if t1 - t0 <= 0:
            return
        a, b = fr(t0), fr(t1)
        # 숨소리 = 성대가 울리지 않으면서(무성) 소리가 있는 프레임
        loud = np.flatnonzero((db[a:b] > breath_thr) & ~voiced[a:b]) if b > a else np.array([])
        # 숨소리 프레임을 덩어리로 묶음 (50ms 이하 틈은 이어 붙임), 80ms 이상만 AP로 인정
        clusters = []
        for k in loud:
            if clusters and k - clusters[-1][1] <= 5:
                clusters[-1][1] = k
            else:
                clusters.append([k, k])
        clusters = [(t0 + a_ * HOP, t0 + (b_ + 1) * HOP) for a_, b_ in clusters if (b_ - a_ + 1) * HOP >= 0.08]
        segs, t = [], t0
        for ap0, ap1 in clusters:
            ap1 = min(ap1, t1)
            if ap0 - t < 0.03:                # 30ms보다 짧은 SP는 만들지 않음
                ap0 = t
            if segs and segs[-1][0] == "AP" and ap0 == t:
                segs[-1] = ("AP", segs[-1][1], ap1)
            else:
                if ap0 > t:
                    segs.append(("SP", t, ap0))
                segs.append(("AP", ap0, ap1))
            t = ap1
        if t1 - t >= 0.03 or not segs:
            segs.append(("SP", t, t1))
        else:
            segs[-1] = (segs[-1][0], segs[-1][1], t1)
        for ph, s0, s1 in segs:
            if s1 - s0 > 0:
                groups.append(["rest", [(ph, s0, s1)]])

    first_c = syl[0]["c"]
    add_rest(0.0, first_c)
    for i, x in enumerate(syl):
        # 초성은 직전 그룹(앞 음표나 쉼표)의 끝에 붙음
        if x["onset"]:
            groups[-1][1].append((x["onset"][0], x["c"], x["v"]))
        nxt_c = syl[i + 1]["c"] if i + 1 < len(syl) else total
        end = min(x["e"], total) if nxt_c - x["e"] >= REST_MIN else nxt_c
        if nxt_c - end >= REST_MIN:
            # CSD 끝 시간 뒤에도 성대가 울리면(모음 여운) 음표를 그만큼 늘림
            k = fr(end)
            while k < m - 1 and voiced[k] and (k + 1) * HOP < nxt_c - REST_MIN:
                k += 1
            end = max(end, k * HOP)
        end = min(max(end, x["v"] + 0.06), nxt_c)
        note_len = end - x["v"]
        phs = []
        t = x["v"]
        nuc = x["nucleus"]
        # 반모음(y, w)이나 ㅢ의 eu는 짧게, 나머지 모음이 남은 시간을 채움
        coda_len = 0.0
        if x["coda"]:
            cc = x["coda"][0]
            coda_len = (0.05 if cc in ("K", "P", "T") else min(0.12, max(0.04, 0.3 * note_len)))
            coda_len = min(coda_len, 0.35 * note_len)
        head = nuc[:-1]
        head_len = min(0.06, 0.3 * (note_len - coda_len)) if head else 0.0
        for h in head:
            d = head_len / len(head)
            phs.append((h, t, t + d)); t += d
        v_end = end - coda_len
        phs.append((nuc[-1], t, v_end)); t = v_end
        if x["coda"]:
            phs.append((x["coda"][0], t, end))
        groups.append([midi_name(x["pitch"]), phs])
        if nxt_c - end > 1e-6:
            add_rest(end, nxt_c)
    # 곡 길이를 넘는 부분 잘라내기 (CSD 라벨이 녹음보다 길게 끝나는 곡이 있음)
    out = []
    for note, phs in groups:
        ps = [(p, min(a, total), min(b, total)) for p, a, b in phs]
        ps = [q for q in ps if q[2] - q[1] > 1e-6]
        if ps:
            out.append([note, ps])
    if out[-1][1][-1][0] not in ("SP", "AP"):
        # 마지막이 쉼표가 아니면 아주 짧은 SP를 마지막 모음에서 떼어 붙임
        p, a, b = out[-1][1][-1]
        out[-1][1][-1] = (p, a, b - 0.02)
        out.append(["rest", [("SP", b - 0.02, b)]])
    return out, total
