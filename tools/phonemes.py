# CSD 로마자 음절 → OpenUtau 한국어 G2P(DIFFS KO) 음소 체계로 변환
VOWELS = {"a", "e", "eo", "eu", "i", "o", "u", "ae", "oe", "ui"}
GLIDES = {"y", "w"}
CODA_MAP = {"k": "K", "n": "N", "l": "L", "m": "M", "p": "P", "ng": "NG", "t": "T",
            "g": "K", "d": "T", "b": "P", "s": "T", "r": "L"}   # 받침은 대표음으로
VOWEL_MAP = {"ae": ["e"],          # OpenUtau G2P는 ㅐ/ㅔ를 e로 합침
             "oe": ["w", "e"],     # ㅚ → [we]
             "ui": ["eu", "i"]}    # ㅢ → [ɯi]

ONSET_MAP = {"l": "r"}             # 초성 ㄹ은 G2P에서 r

def split_syllable(s):
    """'kk_y_o' → (['kk'], ['y','o'], []) 초성/중성(반모음 포함)/종성"""
    parts = s.split("_")
    vi = [i for i, p in enumerate(parts) if p in VOWELS]
    if len(vi) != 1:
        raise ValueError(f"모음 판별 실패: {s}")
    v = vi[0]
    g = v
    while g > 0 and parts[g - 1] in GLIDES:
        g -= 1
    onset, glide, vowel, coda = parts[:g], parts[g:v], parts[v], parts[v + 1:]
    onset = [ONSET_MAP.get(o, o) for o in onset]
    nucleus = glide + VOWEL_MAP.get(vowel, [vowel])
    coda = [CODA_MAP[c] for c in coda]
    return onset, nucleus, coda
