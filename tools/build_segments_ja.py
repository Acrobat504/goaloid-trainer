# PJS 수동 라벨(HTK .lab) → 일본어 언어 팩 (segments.csv, dictionary.txt, dsdict.yaml)
#   PJS 원본 음성은 구글 드라이브에만 있어서, 음표 높이는 여기서 정하지 않고 "?" 로 남겨 둠
#   → Kaggle 학습기(train.py)가 원본 노래의 음높이를 재서 "?" 를 채움
#   사용법: python build_segments_ja.py <라벨 폴더(v2)> <출력 폴더(langs/ja)>
import os, sys, glob, csv

LAB = sys.argv[1]
OUT = sys.argv[2]
MAX_SEG = 15.0          # 구간 최대 길이(초)
MIN_CUT_REST = 0.15     # 이 길이 이상의 SP/AP에서만 자름

VOWELS = ["a", "i", "u", "e", "o", "N"]          # 음표가 시작되는 음소 (N 은 'ん' 한 음표)
STARTERS = set(VOWELS) | {"cl", "SP", "AP"}       # cl('っ')도 자기 음표를 가짐
RENAME = {"U": "u", "I": "i", "gs": "cl", "exh": "AP"}   # 무성 모음은 보통 모음으로, 성문 닫힘은 cl, 날숨은 숨소리(AP)로
MERGE_NEXT = {"vf"}     # 성대 떨림(vocal fry)은 뒤 음소에 합침

# 자음 종류 (OpenUtau 사전용)
TYPES = {
    "k": "stop", "g": "stop", "t": "stop", "d": "stop", "p": "stop", "b": "stop",
    "ky": "stop", "gy": "stop", "py": "stop", "by": "stop", "cl": "stop",
    "s": "fricative", "sh": "fricative", "z": "fricative", "h": "fricative", "hy": "fricative", "f": "fricative",
    "ch": "affricate", "ts": "affricate", "j": "affricate",
    "m": "nasal", "my": "nasal", "n": "nasal", "ny": "nasal",
    "r": "liquid", "ry": "liquid",
    "w": "semivowel", "y": "semivowel",
}


def read_lab(path):
    """라벨 읽기 + 특수 기호 정리. 반환: [(음소, 시작초, 끝초)]"""
    raw = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) == 3:
            raw.append([RENAME.get(p[2], p[2]), int(p[0]) / 1e7, int(p[1]) / 1e7])
    out = []
    carry = None
    for ph, a, b in raw:
        if ph in MERGE_NEXT:
            carry = a if carry is None else carry
            continue
        if carry is not None:
            a, carry = carry, None
        if out and out[-1][0] == ph and ph in ("SP", "AP"):
            out[-1][2] = b                     # 같은 쉼표가 이어지면 하나로
            continue
        out.append([ph, a, b])
    if carry is not None:                      # 맨 끝의 성대 떨림은 앞 음소에 붙임
        out[-1][2] = raw[-1][2]
    return [tuple(x) for x in out]


def group(phs):
    """음표 단위 묶기: 모음·N·cl·쉼표에서 새 음표 시작, 그 앞 자음은 앞 음표에 붙음(DiffSinger 방식)"""
    groups = []
    for ph, a, b in phs:
        if ph in STARTERS or not groups:
            note = "rest" if ph in ("SP", "AP") else "?"
            groups.append([note, [(ph, a, b)]])
        else:
            groups[-1][1].append((ph, a, b))
    return groups


rows, skipped, used = [], [], set()
for path in sorted(glob.glob(os.path.join(LAB, "*.lab"))):
    name = os.path.basename(path)[:-4]
    phs = read_lab(path)
    used |= {p for p, _, _ in phs}
    groups = group(phs)
    total = phs[-1][2]
    assert groups[0][0] == "rest", name

    # 자를 수 있는 지점: 충분히 긴 쉼표의 한가운데
    cand = [(phs0[1] + phs0[2]) / 2 for note, ps in groups for phs0 in [ps[0]]
            if note == "rest" and phs0[2] - phs0[1] >= MIN_CUT_REST]
    cuts, seg_start, last_ok = [0.0], 0.0, None
    for t in cand:
        if t - seg_start > MAX_SEG and last_ok is not None and last_ok > seg_start:
            cuts.append(last_ok); seg_start = last_ok
        last_ok = t
    if len(cuts) > 1 and total - cuts[-1] < 3.0:
        cuts.pop()
    cuts.append(total)

    for si in range(len(cuts) - 1):
        t0, t1 = cuts[si], cuts[si + 1]
        seg = []
        for note, ps in groups:
            q = [(p, max(a, t0), min(b, t1)) for p, a, b in ps if min(b, t1) - max(a, t0) > 1e-6]
            if not q:
                continue
            if q[0][0] != ps[0][0] or q[0][1] != max(ps[0][1], t0):   # 앞부분이 잘린 묶음 → 쉼표 묶음으로
                note = "rest"
                if q[0][1] - t0 > 1e-6:
                    q = [("SP", t0, q[0][1])] + q
            seg.append([note, q])
        assert seg[0][1][0][0] in ("SP", "AP"), (name, si)
        if all(n == "rest" for n, _ in seg):
            skipped.append(f"{name}_{si:02d}")
            continue
        ph_seq, ph_dur, ph_num, note_seq, note_dur = [], [], [], [], []
        for note, q in seg:
            for p, a, b in q:
                ph_seq.append(p); ph_dur.append(b - a)
            ph_num.append(len(q))
            note_seq.append(note)
            note_dur.append(sum(b - a for _, a, b in q))
        assert min(ph_dur) > 0
        rows.append(dict(name=f"{name}_{si:02d}", song=name, t0=f"{t0:.5f}", t1=f"{t1:.5f}",
                         ph_seq=" ".join(ph_seq), ph_dur=" ".join(f"{d:.5f}" for d in ph_dur),
                         ph_num=" ".join(map(str, ph_num)), note_seq=" ".join(note_seq),
                         note_dur=" ".join(f"{d:.5f}" for d in note_dur)))

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "segments.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["name", "song", "t0", "t1", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur"])
    w.writeheader(); w.writerows(rows)

# DiffSinger 학습용 음소 목록 (쉼표 SP/AP 제외)
phones = sorted(used - {"SP", "AP"}, key=lambda p: (p not in VOWELS, p))
unknown = [p for p in phones if p not in VOWELS and p not in TYPES]
assert not unknown, unknown
with open(os.path.join(OUT, "dictionary.txt"), "w", encoding="utf-8") as f:
    f.write("".join(f"{p}\t{p}\n" for p in phones))

# OpenUtau 사전: 일본어 음소화기는 가나를 로마자로 바꾼 뒤 이 사전에서 찾음
CONS = {  # 로마자 자음 → 음소 (모음 앞)
    "": [], "k": ["k"], "g": ["g"], "s": ["s"], "z": ["z"], "t": ["t"], "d": ["d"], "n": ["n"], "h": ["h"],
    "b": ["b"], "p": ["p"], "m": ["m"], "y": ["y"], "r": ["r"], "w": ["w"], "f": ["f"],
}
entries = {}
def add(g, ps):
    if all(p in used or p in ("SP", "AP") for p in ps):
        entries.setdefault(g, ps)

for c, cp in CONS.items():
    for v in "aiueo":
        add(c + v, cp + [v])
# 헵번식 예외
for g, ps in {
    "shi": ["sh", "i"], "chi": ["ch", "i"], "tsu": ["ts", "u"], "fu": ["f", "u"], "ji": ["j", "i"],
    "si": ["sh", "i"], "zi": ["j", "i"], "di": ["d", "i"], "ti": ["t", "i"], "tu": ["t", "u"], "du": ["d", "u"],
    "hu": ["f", "u"], "wo": ["o"], "wi": ["w", "i"], "we": ["w", "e"], "ye": ["y", "e"], "yi": ["i"], "wu": ["u"],
    "vu": ["b", "u"], "va": ["b", "a"], "vi": ["b", "i"], "ve": ["b", "e"], "vo": ["b", "o"],
    "tsa": ["ts", "a"], "tsi": ["ts", "i"], "tse": ["ts", "e"], "tso": ["ts", "o"],
    "she": ["sh", "e"], "che": ["ch", "e"], "je": ["j", "e"],
    "N": ["N"], "n": ["N"], "nn": ["N"], "cl": ["cl"], "q": ["cl"], "xtsu": ["cl"], "ltsu": ["cl"], "xtu": ["cl"], "ltu": ["cl"],
}.items():
    add(g, ps)
# 요음 (kya 등)
for c, ph in {"ky": "ky", "gy": "gy", "ny": "ny", "hy": "hy", "by": "by", "py": "py", "my": "my", "ry": "ry",
              "sh": "sh", "ch": "ch", "j": "j", "jy": "j", "sy": "sh", "zy": "j", "cy": "ch", "ty": "ch", "dy": "j"}.items():
    for v in "auo":
        add(c + v, [ph, v])
for c, ph in {"ky": "ky", "gy": "gy", "ny": "ny", "hy": "hy", "by": "by", "py": "py", "my": "my", "ry": "ry"}.items():
    add(c + "e", [ph, "e"])

symbols = [{"symbol": p, "type": "vowel" if p in VOWELS else TYPES[p]} for p in phones]
with open(os.path.join(OUT, "dsdict.yaml"), "w", encoding="utf-8") as f:
    f.write("symbols:\n")
    f.write("".join(f"  - {{symbol: {s['symbol']}, type: {s['type']}}}\n" for s in symbols))
    f.write("entries:\n")
    f.write("".join(f"  - {{grapheme: {g}, phonemes: [{', '.join(ps)}]}}\n" for g, ps in sorted(entries.items())))

secs = sum(float(r["t1"]) - float(r["t0"]) for r in rows)
print(f"구간 {len(rows)}개, {secs/60:.1f}분 / 쉼표뿐이라 제외 {len(skipped)} / 음소 {len(phones)}개 / 사전 {len(entries)}개")
print("음소:", " ".join(phones))
