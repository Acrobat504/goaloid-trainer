# CSD 영어 음절 라벨 + 원본 녹음의 유성음/음량 정보 → 음소 단위 타임라인 (곡 하나씩)
# 한국어 align.py 와 같은 방식: CSD 음절 시작 = 모음 시작, 초성 자음들은 그 앞, 받침 자음들은 음표 끝.
# 영어는 초성·받침에 자음이 여러 개 올 수 있어서(str, nd 등) 길이를 자음별로 나눔.
# 음소 이름은 OpenUtau 영어 음소화기(ARPAbet)에 맞춤. 언어 구분(en/)은 DiffSinger 가 데이터셋 language 로 붙여 줌
# (DiffSinger 사전·라벨 안에서는 "/" 를 쓰면 안 됨)
import csv, os
import numpy as np, soundfile as sf

HOP = 0.01
# CSD 영어 표기 → ARPAbet
VOWEL_MAP = {"eo": "ah", "ao": "ah", "a": "aa", "ae": "ae", "e": "eh", "er": "er", "ei": "ey",
             "i": "ih", "ii": "iy", "ou": "ow", "oo": "ao", "u": "uh", "uu": "uw",
             "ai": "ay", "au": "aw", "oi": "oy"}
CONS_MAP = {"b": "b", "ch": "ch", "d": "d", "dh": "dh", "f": "f", "g": "g", "h": "hh", "j": "jh",
            "k": "k", "l": "l", "m": "m", "n": "n", "ng": "ng", "p": "p", "r": "r", "s": "s",
            "sh": "sh", "t": "t", "th": "th", "v": "v", "w": "w", "y": "y", "z": "z", "zh": "zh"}
EN_VOWELS = sorted(set(VOWEL_MAP.values()))
EN_CONSONANTS = sorted(set(CONS_MAP.values()))
UNVOICED = {"s", "sh", "f", "th", "hh", "ch", "p", "t", "k"}          # 무성 자음
UNVOICED_CAP = {"s": 0.25, "sh": 0.25, "f": 0.2, "th": 0.2, "hh": 0.15, "ch": 0.18,
                "p": 0.15, "t": 0.15, "k": 0.15}
FIXED = {"s": 0.10, "sh": 0.11, "f": 0.09, "th": 0.08, "hh": 0.07, "ch": 0.09, "jh": 0.08,
         "p": 0.06, "t": 0.06, "k": 0.06, "b": 0.05, "d": 0.05, "g": 0.05,
         "v": 0.06, "z": 0.08, "zh": 0.08, "dh": 0.04,
         "m": 0.06, "n": 0.06, "ng": 0.07, "l": 0.05, "r": 0.05, "w": 0.05, "y": 0.05}
CODA_BASE = {"m": 0.08, "n": 0.08, "ng": 0.09, "l": 0.08, "r": 0.08}   # 받침 자리 유성 자음은 조금 길게
MIN_PH = 0.02
REST_MIN = 0.05
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_SHIFT = int(os.environ.get("GOA_NOTE_SHIFT", "0"))   # -12 = 한 옥타브 아래(남성 음역, v2와 같음)


def P(x):
    return x


def split_syllable_en(s):
    """'s_t_u_d' → (['s','t'], 'uh', ['d'])  (ARPAbet)"""
    parts = s.split("_")
    vi = [i for i, p in enumerate(parts) if p in VOWEL_MAP]
    if len(vi) != 1:
        raise ValueError(f"모음 판별 실패: {s}")
    v = vi[0]
    return [CONS_MAP[p] for p in parts[:v]], VOWEL_MAP[parts[v]], [CONS_MAP[p] for p in parts[v + 1:]]


def midi_name(p):
    p = p + NOTE_SHIFT
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


def frame_energy_db(y, sr):
    hop = int(sr * HOP)
    n = len(y) // hop
    rms = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    return 20 * np.log10(rms + 1e-9)


def spread(phs, t0, t1, weights):
    """t0~t1 을 weights 비율로 나눠 음소 목록 [(음소, 시작, 끝)] 생성"""
    tot = sum(weights)
    out, t = [], t0
    for p, w in zip(phs, weights):
        d = (t1 - t0) * w / tot
        out.append((P(p), t, t + d))
        t += d
    return out


def align_song(name, csd_dir, f0_dir):
    y, sr = sf.read(os.path.join(csd_dir, "wav", name + ".wav"))
    if y.ndim > 1:
        y = y.mean(axis=1)
    total = len(y) / sr
    db = frame_energy_db(y, sr)
    f0 = np.load(os.path.join(f0_dir, name + ".npy"))
    m = min(len(db), len(f0))
    voiced, db = f0[:m] > 0, db[:m]
    floor = np.percentile(db, 5)
    sil_thr = floor + 15
    breath_thr = floor + 6

    rows = list(csv.DictReader(open(os.path.join(csd_dir, "csv", name + ".csv"))))
    syl = []
    for r in rows:
        onset, vowel, coda = split_syllable_en(r["syllable"])
        syl.append(dict(s=float(r["start"]), e=float(r["end"]), pitch=int(r["pitch"]),
                        onset=onset, vowel=vowel, coda=coda))

    def fr(t):
        return int(np.clip(round(t / HOP), 0, m - 1))

    # 1) 모음 시작점 다듬기: 모음 바로 앞 자음이 무성이면 ±50ms 안의 무성→유성 전환점으로
    for x in syl:
        x["v"] = x["s"]
        if x["onset"] and x["onset"][-1] in UNVOICED:
            a, b = fr(x["s"] - 0.05), fr(x["s"] + 0.05)
            cand = [k for k in range(max(a, 1), b + 1) if voiced[k] and not voiced[k - 1]]
            if cand:
                k = min(cand, key=lambda k: abs(k * HOP - x["s"]))
                x["v"] = k * HOP

    # 2) 초성 자음들 길이 (자음마다 기본 길이, 모음 바로 앞 무성 자음은 실제 무성 구간으로 잼)
    for i, x in enumerate(syl):
        x["c"] = x["v"]
        x["onset_w"] = []
        if not x["onset"]:
            continue
        prev_v = syl[i - 1]["v"] if i > 0 else 0.0
        after_rest = i == 0 or x["s"] - syl[i - 1]["e"] >= REST_MIN
        w = [FIXED[c] for c in x["onset"]]
        last = x["onset"][-1]
        if last in UNVOICED_CAP:
            k = fr(x["v"]) - 1
            n = 0
            while k > 0 and not voiced[k] and n * HOP < UNVOICED_CAP[last]:
                if after_rest and db[k] < sil_thr:
                    break
                k -= 1
                n += 1
            if n >= 2:
                meas = n * HOP
                if i > 0 and syl[i - 1]["coda"] and syl[i - 1]["coda"][-1] in UNVOICED and not after_rest:
                    meas *= 0.6           # 앞 음절 받침도 무성이면 무성 구간을 나눠 씀
                w[-1] = meas
        dur = sum(w)
        if not after_rest:
            room = (x["v"] - prev_v) * 0.6
            dur = min(dur, max(MIN_PH * len(w), room), x["v"] - prev_v - 0.05)
        dur = max(MIN_PH * len(w), dur)
        x["c"] = x["v"] - dur
        x["onset_w"] = w

    # 3) 곡 전체 음소 타임라인 (음표 그룹 단위, 쉼표 처리는 한국어와 같음)
    groups = []

    def add_rest(t0, t1):
        if t1 - t0 <= 0:
            return
        a, b = fr(t0), fr(t1)
        loud = np.flatnonzero((db[a:b] > breath_thr) & ~voiced[a:b]) if b > a else np.array([])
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
            if ap0 - t < 0.03:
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

    add_rest(0.0, syl[0]["c"])
    for i, x in enumerate(syl):
        if x["onset"]:                     # 초성 자음들은 직전 그룹 끝에 붙음
            groups[-1][1].extend(spread(x["onset"], x["c"], x["v"], x["onset_w"]))
        nxt_c = syl[i + 1]["c"] if i + 1 < len(syl) else total
        end = min(x["e"], total) if nxt_c - x["e"] >= REST_MIN else nxt_c
        if nxt_c - end >= REST_MIN:
            k = fr(end)
            while k < m - 1 and voiced[k] and (k + 1) * HOP < nxt_c - REST_MIN:
                k += 1
            end = max(end, k * HOP)
        end = min(max(end, x["v"] + 0.06), nxt_c)
        note_len = end - x["v"]
        coda_w = [CODA_BASE.get(c, FIXED[c]) for c in x["coda"]]
        coda_len = min(sum(coda_w), 0.45 * note_len) if x["coda"] else 0.0
        v_end = end - coda_len
        phs = [(P(x["vowel"]), x["v"], v_end)]
        if x["coda"]:
            phs.extend(spread(x["coda"], v_end, end, coda_w))
        groups.append([midi_name(x["pitch"]), phs])
        if nxt_c - end > 1e-6:
            add_rest(end, nxt_c)

    out = []
    for note, phs in groups:
        ps = [(p, min(a, total), min(b, total)) for p, a, b in phs]
        ps = [q for q in ps if q[2] - q[1] > 1e-6]
        if ps:
            out.append([note, ps])
    if out[-1][1][-1][0] not in ("SP", "AP"):
        p, a, b = out[-1][1][-1]
        out[-1][1][-1] = (p, a, b - 0.02)
        out.append(["rest", [("SP", b - 0.02, b)]])
    return out, total
