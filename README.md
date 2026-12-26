# goaloid-trainer

**고아로이드(Goaloid)** — OpenUtau 용 다국어 DiffSinger 보이스뱅크를 Kaggle 무료 GPU에서 한 번에 학습하는 코드예요.

공개된 노래 데이터(원본 가수의 녹음)를 **Goa** 목소리(Applio RVC 모델)로 바꾼 뒤, 언어별 라벨로 잘라 하나의 DiffSinger 음원으로 학습해요.
이 저장소에는 **코드와 라벨만** 있어요. 원본 노래 음성, Goa RVC 모델, 완성된 보이스뱅크는 들어 있지 않아요.
[Releases](../../releases) 의 파일은 편집기 "결" 전용으로, 초대 코드로 잠겨 있어서 직접 내려받아 쓸 수 없어요.

> **이용 조건 요약**: 보코더와 한국어·영어 학습 데이터(CSD)가 **CC BY-NC-SA 4.0** 이라서, 이 코드로 만든 보이스뱅크는 **비상업적 이용만** 가능하고 출처 표시와 같은 조건 공유가 필요해요. 일본어 데이터(PJS)는 **CC BY-SA 4.0** 이에요.

## 지원 언어

| 언어 팩 | 학습 데이터 | 분량 | OpenUtau 음소화기 |
| --- | --- | --- | --- |
| `langs/ko` 한국어 | CSD 한국어 50곡 × 2키 | 711구간 | DiffSinger Korean Phonemizer |
| `langs/en` 영어 | CSD 영어 50곡 × 2키 | 660구간, 약 138분 | DiffSinger English Phonemizer |
| `langs/ja` 일본어 | PJS 100곡 | 149구간, 약 27분 | DiffSinger Japanese Phonemizer |

한국어·영어는 원본(여성 가수)을 한 옥타브 내려(-12) 남성 음역으로 학습해요. 일본어 원본은 남성 가수라 음높이를 그대로(0) 써요. 가장 자연스러운 음역은 A2 ~ C4 근처예요.

## 출처

### 목소리
- **Goa** — Applio(RVC) 모델. 만든 사람: 정다니엘 (Jung Daniel). 모델 파일은 공개하지 않아요.

### 학습 데이터
- **CSD: Children's Song Dataset** — Soonbeom Choi, Wonil Kim, Saebyul Park, Sangeon Yong, Juhan Nam.
  [zenodo.org/records/4916302](https://zenodo.org/records/4916302) — **CC BY-NC-SA 4.0**
  - `langs/*/segments.csv` 의 라벨은 CSD 원본 라벨을 바탕으로 만든 2차 저작물이라 같은 **CC BY-NC-SA 4.0** 을 따라요.
  - 바꾼 점: 음절 라벨을 음소 단위로 나누고 시간 정렬(초성·받침 분리), 음 높이를 한 옥타브(-12) 내림, 영어 음소를 ARPAbet 으로 바꿈, 쉼표에서 15초 안팎 구간으로 자름.
- **PJS: Phoneme-balanced Japanese Singing voice corpus** ver1.1 — Junya Koguchi, Shinnosuke Takamichi.
  [sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) — **CC BY-SA 4.0**
- **PJS Manual Labels** v2 — UtaUtaUtau. [github.com/UtaUtaUtau/pjs-manual-labels](https://github.com/UtaUtaUtau/pjs-manual-labels) — **CC BY-SA 4.0**
  - `langs/ja/segments.csv` 는 이 라벨을 바탕으로 만들어 같은 **CC BY-SA 4.0** 을 따라요.
  - 바꾼 점: 무성 모음 U·I 를 u·i 로, 성문 닫힘(gs)을 cl 로, 날숨(exh)을 AP 로 바꾸고 성대 떨림(vf)은 뒤 음소에 합침, 쉼표에서 15초 안팎 구간으로 자름. 라벨에 음높이가 없어서 음표 높이(`?`)는 학습할 때 원본 노래의 음높이를 재서 채워요.

### 사용한 프로그램·모델

| 이름 | 만든 곳 | 라이선스 | 쓰는 곳 |
| --- | --- | --- | --- |
| [DiffSinger](https://github.com/openvpi/DiffSinger) | openvpi | Apache-2.0 | 음향·변이 모델 학습, ONNX 내보내기 |
| [pc_nsf_hifigan_44.1k_hop512_128bin_2025.02](https://github.com/openvpi/vocoders/releases/tag/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02) | openvpi | CC BY-NC-SA 4.0 | 보코더 |
| [Applio](https://github.com/IAHispano/Applio) | IAHispano | MIT | 원본 노래를 Goa 목소리로 변환 |
| [ContentVec](https://github.com/auspicious3000/contentvec) | auspicious3000 | MIT | RVC 변환의 음성 특징 추출 |
| [RMVPE](https://github.com/Dream-High/RMVPE) (가중치: [yxlllc/RMVPE](https://github.com/yxlllc/RMVPE)) | Dream-High, yxlllc | Apache-2.0 (코드) | 음 높이 추출 |
| [vocal-remover](https://github.com/tsurumeso/vocal-remover) hnsep (가중치: [yxlllc/vocal-remover](https://github.com/yxlllc/vocal-remover)) | tsurumeso, yxlllc | MIT | 숨소리·성대울림 분리 |
| [OpenUtau](https://github.com/stakira/OpenUtau) | stakira | MIT | 완성된 음원을 쓰는 편집기 (코드는 포함 안 함) |

완성된 보이스뱅크 안의 `readme.txt` 에도 같은 출처가 자동으로 들어가요.

## 쓰는 법 (Kaggle)

1. Kaggle 에 비공개 데이터셋을 하나 만들고 Goa RVC 모델(`.pth`, `.index`)을 올려요. `icon.png`, `portrait.png` 를 같이 넣으면 음원 이미지로 쓰여요.
2. `notebook/goaloid_kaggle.ipynb` 를 Kaggle 에서 **File → Import Notebook** 으로 불러와요. 한 번만 하면 돼요.
3. 노트북 설정: Input 에 1번 데이터셋 추가, **GPU T4 x2**, **Internet On**, Secrets 에 `GDRIVE_TOKEN`(rclone 구글 드라이브 토큰) 추가.
4. 노트북 맨 위 `LANGS` 에 학습할 언어를 적고 **Save Version → Save & Run All**.

노트북은 실행할 때마다 이 저장소의 최신 코드를 받아요. 코드나 언어 팩이 바뀌어도 노트북은 다시 불러오지 않아도 돼요.

### 학습기가 하는 일 (`trainer/train.py`)
1. 고른 언어 팩마다 원본 노래를 받고(`lang.json` 의 `source`), Applio 로 Goa 목소리로 바꿔요(GPU 두 장 병렬).
2. `segments.csv` 대로 잘라 DiffSinger 데이터셋을 만들고, 언어마다 사전을 붙인 다국어 설정을 만들어요.
3. 음향 모델(30,000스텝)과 변이 모델(20,000스텝)을 GPU 한 장씩 맡아 동시에 학습해요. 시작 10.5시간이 되면 멈추고 마무리해서 Kaggle 12시간 제한에 걸리지 않아요.
4. ONNX 로 내보내 OpenUtau 보이스뱅크로 묶고(`Goaloid_KO_EN.zip` 등), 구글 드라이브와 Kaggle Output 에 저장해요.

## 자동 학습 (컴퓨터 없이)

GitHub Actions 가 30분마다 Kaggle 을 확인하면서, Kaggle 무료 GPU 세션(최대 약 11시간)을 **여러 번 이어서** 돌려요. 컴퓨터를 켜 둘 필요가 없어요.

1. `auto/plan.json` 에 학습할 내용을 적어요 (언어, 목표 스텝, 변환 설정). `enabled` 를 `true` 로 바꾸면 시작해요.
2. GitHub Actions(`.github/workflows/auto-train.yml`)가 `auto/orchestrate.py` 를 실행해서
   - Kaggle 노트북 `goaloid-auto-a` 에 세션 1을 올려 실행하고,
   - 끝나면 결과(보이스뱅크 zip, 기록)를 구글 드라이브 `고아로이드_KO_학습결과/자동학습/<run_id>/` 에 올리고,
   - 목표 스텝이 남았으면 `goaloid-auto-b` 에 세션 2를 올려요. 세션 2는 세션 1의 Output(체크포인트·변환된 음성·음표 높이)을 Input 으로 붙여 **그 자리부터 이어서** 학습해요.
   - 오류가 나면 같은 세션을 2번까지 다시 시도하고, GPU 쿼터가 모자라면 30분마다 다시 시도해요.
3. 진행 상황은 `auto/state.json` 에 적혀요 (공개 저장소라 비밀값·Kaggle 사용자 이름은 넣지 않아요).
4. `run_id` 를 바꾸면 새 학습 묶음을 처음부터 시작해요. 언어 팩이나 설정 틀이 바뀌면 이어 받지 않고 처음부터 해요.

### 처음 한 번 설정

| GitHub Secret 이름 | 넣는 값 | 필수 |
|---|---|---|
| `KAGGLE_API_TOKEN` | Kaggle → Settings → API Tokens → Generate New Token 으로 만든 토큰 (`KGAT_` 로 시작) | 필수 |
| `GDRIVE_TOKEN` | `rclone authorize "drive" "eyJzY29wZSI6ImRyaXZlLmZpbGUifQ"` 출력 전체 (드라이브키.txt 내용) | 선택 — 없으면 결과가 Kaggle 노트북 Output 에만 남아요 |

넣는 곳: 저장소 **Settings → Secrets and variables → Actions → New repository secret**.
Kaggle 계정은 전화 인증이 돼 있어야 하고(GPU·인터넷), Goa RVC 모델(.pth, .index)과 icon.png·portrait.png 가 든 **비공개** 데이터셋이 있어야 해요(이름에 goa 가 들어가면 자동으로 찾고, 아니면 `plan.json` 의 `dataset` 에 적기).

### plan.json

| 항목 | 뜻 |
|---|---|
| `enabled` | `true` 면 학습을 시작·계속, `false` 면 지금 세션까지만 하고 쉼 |
| `run_id` | 학습 묶음 이름. 바꾸면 처음부터 새로 |
| `langs` | 학습할 언어 팩 (예: `ko,en,ja`) |
| `acoustic_steps`, `variance_steps` | 목표 스텝 (여러 세션에 걸쳐 채움) |
| `rvc_index_rate`, `rvc_protect` | Goa 변환 설정 (index_rate 가 낮을수록 발음이 또렷, protect 가 낮을수록 자음을 더 살림) |
| `max_sessions` | 세션 수 상한 (안전장치) |
| `dataset` | Goa 모델 데이터셋 이름 (비우면 자동으로 찾음) |

## 결(Gyeol) 앱에 배포하기

완성된 음원을 편집기 "결" 이 자동으로 받아 가도록 Releases 에 올려요. 음원은 **초대 코드로 잠기기 때문에** 코드를 아는 사람만 쓸 수 있어요.

1. 저장소 **Actions → 고아로이드 배포 → Run workflow** 를 눌러요. 음원 이름은 구글 드라이브 `고아로이드_KO_학습결과` 폴더 안의 zip 이름이에요.
2. 처음이면 같은 드라이브 폴더에 `결 초대 코드.txt` 가 생겨요. 같이 쓸 사람에게 코드만 알려 주세요.
3. 첫 배포를 한 뒤부터는 자동 학습이 끝날 때마다 새 음원이 알아서 배포돼요.

| 파일 | 하는 일 |
|---|---|
| `.github/workflows/publish-voice.yml` | 손으로 누르거나 자동 학습이 끝났을 때 배포 실행 |
| `auto/publish_voice.py` | 드라이브에서 음원과 코드를 받아 바꾸고, Release 를 만듦 |
| `tools/gyeol_pack.py` | 음원을 결 형식으로 바꾸고 잠금 (AES-256-GCM, 열쇠는 코드에서 scrypt 로 만듦) |

- 필요한 Secret 은 자동 학습과 같은 `GDRIVE_TOKEN` 하나예요.
- 실행 기록은 공개라서 코드는 출력하지 않아요. 코드는 드라이브에만 있어요.
- 코드를 바꾸려면 드라이브의 `결 초대 코드.txt` 를 고쳐요. 다음 배포부터 새 코드로 잠겨요.
- 공개된 보코더(CC BY-NC-SA 4.0)와 출처 안내문은 잠그지 않아요.

## 언어 팩 추가하기

`langs/<언어 코드>/` 에 아래 네 파일을 넣으면 돼요.

| 파일 | 내용 |
| --- | --- |
| `lang.json` | 언어 이름, 원본 받는 곳(`zip_url`, `gdrive`(공개 구글 드라이브 파일 id) 또는 `kaggle_input`, 꺼낼 파일 이름 바꾸기 `rename`/`rename_to`), RVC 변환 피치, 검증용 구간, OpenUtau 음소화기, 출처 |
| `segments.csv` | 구간마다 원본 곡 이름, 시작·끝 시각(`t0`, `t1`), 음소·길이·음표 라벨 (DiffSinger transcriptions 형식 + `song`, `t0`, `t1`). 음표 높이를 모르면 `?` 로 두면 학습기가 원본 음높이로 채워요 |
| `dictionary.txt` | DiffSinger 학습용 음소 목록 |
| `dsdict.yaml` | OpenUtau 사전 (음소 기호와 종류, 필요하면 단어별 발음). 언어 접두사(`ko/` 등)는 학습기가 붙여요 |

`tools/` 에 CSD 라벨에서 `segments.csv` 를 만드는 도구(`build_segments.py`, `align.py`, `align_en.py`, `extract_f0.py`)와 PJS 라벨에서 일본어 언어 팩을 만드는 도구(`build_segments_ja.py`)가 있어요.

## 이 저장소의 코드 라이선스
`trainer/`, `tools/`, `auto/`, `notebook/` 의 코드 라이선스는 아직 정하지 않았어요. CSD 에서 나온 라벨(`langs/ko`, `langs/en`)은 CC BY-NC-SA 4.0, PJS 에서 나온 라벨(`langs/ja`)은 CC BY-SA 4.0 이에요.
