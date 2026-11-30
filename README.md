# 🙈 리뷰 스포일러 탐지기 (Review Spoiler Detector)

영어 책 리뷰에서 **스포일러로 의심되는 문장만 찾아 가리고**, 나머지는 그대로 읽을 수 있게 하는 Python 프로젝트입니다.
〈영어데이터처리를위한프로그래밍〉 미니프로젝트.

![데모: 책을 검색해 고르면 스포일러 문장만 가려진 리뷰가 나오고, 마우스를 올리면 보인다](docs/demo.gif)

## 한눈에 보기

- **문제**: Goodreads에도 스포일러 가림 기능이 있지만 작성자가 직접 태그해야 동작합니다. 원본 리뷰 138만 개 중 태그가 달린 리뷰는 6.5%뿐이고, 태그 없이 결말을 말하는 리뷰도 많습니다.
- **방법**: 리뷰어가 문장마다 단 스포일러 태그(72만 문장)를 정답으로 삼아, 스포일러 문장의 영어적 특징을 분석하고 2단계 분류 모델을 학습했습니다.
- **결과**: 학습 때 보지 못한 책의 리뷰 14만 문장에서 F1 0.52를 얻었습니다(단서 단어 규칙은 0.19). 가린 문장 중 실제 스포일러의 비율은 44%로, 무작위로 가릴 때의 17%보다 높습니다.
- **결과물**: 책 1,000권의 실제 리뷰를 스포일러만 가려서 보여 주는 웹 데모.

## 바로 실행하기

Python 3.10 이상이 필요합니다.

```bash
git clone https://github.com/hsoo23/review-spoiler-detector.git
cd review-spoiler-detector
pip install -r requirements.txt
streamlit run app.py
```

학습된 모델(`models/`)과 데모용 데이터(`data/demo/`)가 레포에 들어 있어서, 데이터를 따로 받지 않아도 바로 실행됩니다.

| 탭 | 기능 |
|---|---|
| 📚 책 둘러보기 | Goodreads 인기 도서 **1,000권**을 제목·저자로 검색하거나 장르로 골라서 표지 목록에서 고르면, 그 책의 실제 리뷰(권당 최대 30개)가 **스포일러 문장만 가려진 채로** 나옴. 🎲 랜덤 추천, **정답 비교** 토글(맞게 가림 / 괜히 가림 / 놓친 스포일러), `?book=<id>` 링크 공유 |
| ✍️ 리뷰 직접 입력 | 목록에 없는 책이나 영화 리뷰를 붙여 넣으면 의심 문장을 가림. 어떤 책의 리뷰인지 고르면 작품 고유 단어도 활용. "왜 가렸나요?"에서 판단 근거 단어 표시 |

공통 기능: 민감도 슬라이더, 문장별 확률 표시, 가려진 문장에 마우스를 올리면 보임.

**데모 카탈로그를 만든 방법** (`src/build_demo_data.py`)
- 스포일러 리뷰가 5개 이상인 책 중 평점 수 기준 상위 1,000권 (리뷰 26,087개, 문장 421,735개)
- 실시간 크롤링 대신 문장별 확률을 미리 계산해 저장했습니다. Goodreads는 공개 API가 없어서, 크롤링하면 발표 중에 데모가 깨질 위험이 있기 때문입니다.
- **학습에 쓰인 리뷰는 하나도 넣지 않았습니다.** 그래서 1,000권 중 770권은 학습셋 책이지만, 화면에 보이는 리뷰는 모두 모델이 처음 보는 리뷰입니다.
  - 실제로 학습셋 책과 테스트셋 책(230권)의 성능은 F1 0.504 vs 0.505로 같습니다.
  - 화면에는 "처음 보는 책" / "학습에 쓰인 책" 배지로 구분해 표시합니다.

## 단계별로 사용한 Python 도구

| 단계 | 한 일 | 사용한 도구 | 파일 |
|---|---|---|---|
| 수집 | 620MB 리뷰 파일을 풀지 않고 한 줄씩 읽어 4만 개 샘플링, 2GB 책 정보를 내려받으면서 필요한 책만 추출 | `gzip` · `json` · `urllib` · `random` | `src/prepare_data.py` · `src/fetch_book_meta.py` |
| 처리 | 리뷰를 문장 단위로 펼치기, 책 단위 train/test 분리, 토큰화와 문장 분리 | `pandas` · `hashlib` · `re` | `src/prepare_data.py` · `src/textutils.py` |
| 분석 | 위치·길이·단어(log-odds)·장르별 비교 | `collections.Counter` · `pandas` · `numpy` | `src/eda.py` · `src/genres.py` |
| 문법 분석 | 품사 태깅, 개체명 인식, 의존 구문 분석으로 주어와 시제 측정 | `spaCy` | `src/linguistic.py` |
| 시각화 | 분석·평가 그림 11장 | `matplotlib` | `src/plot_style.py` · `figures/` |
| 모델 | TF-IDF + 로지스틱 회귀 → Gradient Boosting, 책 단위 교차검증 | `scikit-learn` · `scipy` | `src/model.py` · `src/train.py` · `src/item_specificity.py` |
| 데모 | 책 1,000권 둘러보기 웹 앱 | `Streamlit` · `joblib` | `app.py` · `src/build_demo_data.py` |

## 데이터

- **Goodreads Spoiler** (Wan et al., *Fine-grained Spoiler Detection from Large-Scale Review Corpora*, ACL 2019)
  - 리뷰 약 138만 개, 문장마다 작성자가 스포일러 태그를 달았는지(0/1)가 라벨로 붙어 있음
  - 스포일러 포함 리뷰는 6.5%(89,627개)뿐이라 **스포일러 포함 2만 + 미포함 2만 개**를 무작위 추출
- 샘플: 리뷰 40,000개 · 책 15,189권 · 문장 715,939개 (스포일러 문장 17.6%)
- 책 메타데이터(제목·저자·장르): 같은 데이터셋의 `goodreads_books`, `goodreads_book_genres_initial`
- **train/test는 책(book_id) 단위로 분리**: 같은 책이 양쪽에 섞이면 인물 이름을 외워서 성능이 부풀려지므로

## 텍스트 분석: 스포일러 문장은 무엇이 다른가

### 위치와 단어

<img src="figures/01_position.png" width="620" alt="리뷰 안에서의 위치별 스포일러 문장 비율">

<img src="figures/02_logodds_words.png" width="780" alt="일반 문장과 스포일러 문장의 특징 단어 (log-odds)">

| 그림 | 발견 |
|---|---|
| `01_position.png` | 스포일러 비율은 리뷰 앞부분(3%)에서 후반부(70~80% 지점, 43%)로 갈수록 높아지다가, 마지막 문장(별점·총평)에서 27%로 내려간다 |
| `02_logodds_words.png` | 스포일러 특징 단어는 **he, she, him, died, killed, death**, 일반 문장 특징 단어는 **this, book, read, I, stars, review**. 스포일러는 "인물에게 일어난 일", 일반 문장은 "나와 책에 대한 감상" |
| `03_length.png` | 문장 길이(중앙값 14 vs 13단어)는 거의 차이가 없다. 길이가 아니라 내용이 단서 |
| `04_linguistic_features.png` | 고유명사 추정(41% vs 31%)과 단서 단어(13% vs 6%)는 스포일러 문장에, 1인칭(44% vs 38%)과 감상 어휘(38% vs 24%)는 일반 문장에 많다 |
| `07_genre_rate.png` | 스포일러 포함 리뷰 비율은 **추리·스릴러 7.4%**가 가장 높고 **논픽션 2.4%**가 가장 낮다 (원본 138만 리뷰 기준) |
| `08_genre_words.png` | 장르마다 스포일러의 내용이 다르다. 로맨스: cheating, HEA, pregnant, married / 추리: killer, murderer, detective / 판타지: magic, queen, king / YA·역사: tris, katniss, jamie, atticus 같은 **인물 이름** |

- 단어 비교에는 **log-odds ratio with informative Dirichlet prior** (Monroe et al., 2008)를 사용했습니다. 단순 빈도 차이는 희귀어와 기능어에 휘둘리기 쉬워서, 이를 통계적으로 보정한 방법입니다.
- `08`은 같은 장르의 일반 문장이 아니라 **다른 장르의 스포일러 문장**과 비교했습니다. 같은 장르의 일반 문장과 비교하면 모든 장르에서 died/killed만 나오기 때문입니다.

### spaCy로 본 문법

<img src="figures/10_subject_tense.png" width="700" alt="중심 동사의 주어 유형과 시제 비교">

| 그림 | 발견 |
|---|---|
| `10_subject_tense.png` | (의존 구문 분석) 중심 동사의 주어가 **등장인물(he, she, 이름)인 비율은 스포일러 22% vs 일반 16%**, **책·작가(it, this book)는 13% vs 17%**. 반면 **시제(현재/과거)는 거의 같다**(현재형 42% vs 44%). 정규식(`04`)에서 보인 "줄거리식 현재형" 차이는 시제가 아니라 he/she 주어 차이였다 |
| `11_subject_verb.png` | (주어, 동사 원형) 쌍 비교. 일반 문장: *this be, book be, I read, I enjoy, I recommend*. 스포일러 문장: *[인물] die, [인물] say, he tell* 같은 **인물의 행동**과 함께 *I believe, I understand, I suspect, I know* 같은 **줄거리에 대한 추측·해석** |

- spaCy(`en_core_web_md`)의 품사 태깅·개체명 인식·의존 구문 분석으로 학습셋 문장 5만 개(클래스별 2.5만)를 분석했습니다 (`src/linguistic.py`).
- 정규식 고유명사 추정(문장 중간 대문자 단어)은 spaCy PERSON 개체명의 88%를 잡지만, 정규식이 잡은 것 중 PERSON은 65%뿐입니다.
- 반대로 뉴스로 학습된 NER은 *Dumbledore*를 PRODUCT로, *Katniss*를 NORP로 잡는 등 소설 속 이름에 약해서, 인물 판정에는 PERSON 개체명과 고유명사 품사(PROPN)를 함께 썼습니다.

## 모델

```
                     ┌ 1단계: TF-IDF(단어 1~2gram + 문자 3~5gram) + 로지스틱 회귀 → 문장 확률 p
리뷰 ─▶ 문장 분리 ─▶ ┤
                     └ 2단계: Gradient Boosting
                          · p
                          · 위치: 리뷰 내 상대 위치, 문장 수, 길이
                          · 문맥: 앞뒤 1~2문장의 p, 앞/뒤 최대 p, 리뷰 평균·최대 p
                          · 작품 고유 단어: DF-IIF 점수 (이 책 리뷰엔 흔하고 다른 책엔 드문 단어)
                     ─▶ 스포일러 확률 ─▶ 임계값 이상이면 가림
```

- 2단계 학습 데이터는 1단계의 **책 단위 3-fold out-of-fold 확률**로 만들었습니다. 같은 데이터로 학습하고 예측하면 p가 과신되어 2단계가 잘못 배웁니다.
- **작품 고유 단어 점수**(Wan et al.의 DF-IIF 아이디어): `DF(단어, 책) × log(전체 책 수 / 그 단어가 나온 책 수)`.
  - 라벨 없이 리뷰 텍스트만 쓰므로, 실제 서비스에서도 이미 올라온 리뷰로 계산할 수 있습니다.
  - 제목·저자 단어는 감상 문장에도 흔해서 제외했습니다.
  - 예시: 『메이즈 러너』 → thomas, newt, teresa, minho / 『IT』 → pennywise, derry
- 학습 때 20% 문장의 작품 특징을 일부러 비워서, 책 정보가 없는 직접 입력도 처리하게 했습니다.

## 성능 (테스트셋 140,298문장, 처음 보는 책들)

<img src="figures/09_ablation.png" width="640" alt="특징을 하나씩 더했을 때의 성능 변화">

| 모델 | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 규칙 기반 (단서 단어 30개) | 0.33 | 0.14 | 0.194 | - | - |
| 문장만 (TF-IDF+LR) | 0.33 | 0.59 | 0.422 | 0.740 | 0.39 |
| + 위치 | 0.37 | 0.61 | 0.457 | 0.781 | 0.44 |
| + 위치 + 문맥 | 0.43 | 0.63 | 0.515 | 0.822 | 0.52 |
| **+ 위치 + 문맥 + 작품 고유 단어 (최종)** | **0.44** | **0.64** | **0.520** | **0.825** | **0.52** |
| (참고) 최종 모델, 책 정보 없이 | 0.44 | 0.63 | 0.518 | 0.823 | 0.52 |

- 무작위로 가릴 때의 Precision은 0.17(스포일러 비율)입니다. 임계값은 학습 데이터 교차검증에서 F1이 최대가 되는 값입니다.
- **문맥이 가장 큰 향상**(F1 +0.06)을 냈습니다. 스포일러 문장 다음 문장이 또 스포일러일 확률은 83%이고, 일반 문장 다음은 4.5%입니다. 스포일러는 몰려서 나옵니다.
- **작품 고유 단어는 향상이 작았습니다**(+0.005). 단독 판별력도 AUC 0.55에 그쳤습니다. 인물 이름은 *"I loved Amy as a character"*처럼 감상 문장에도 자주 나오기 때문입니다. 원 논문과 다른 결과인데, 논문은 신경망 안에서 단어 단위로 결합했고, 우리는 문장 단위 요약값(최대·상위 3개 합)만 썼다는 차이가 있습니다.
- 그 밖의 평가 그림: `figures/05_pr_curve.png`(Precision-Recall 곡선), `figures/06_confusion.png`(혼동 행렬). 수치 원본은 `results/metrics.json`.

## 한계와 오답 분석 (`results/error_examples.json`)

- **라벨 노이즈**: 작성자가 리뷰 뒷부분을 통째로 스포일러 태그로 감싸면, *"The writing is extremely good"*이나 *"Four stars"* 같은 감상 문장도 스포일러로 라벨링됩니다. 스포일러 뒤에 오는 짧은 별점 문장의 29%가 스포일러 라벨입니다. 반대로 *"Snape kills Dumbledore."*처럼 명백한 스포일러에 태그가 없는 경우도 있습니다.
- **문맥 특징의 부작용**: 모델이 위 패턴을 배워서, 스포일러 직후의 무해한 문장을 같이 가리는 경향이 있습니다.
- **작품 지식 없음**: 줄거리를 모르고 말투 패턴으로만 판단하므로, 패턴 없이 은근히 흘리는 스포일러는 놓칩니다.
- **장르 분류**: 사용자 선반 이름 기반이라 『위대한 개츠비』가 역사·전기, 『1984』가 판타지로 잡히는 식의 오분류가 있습니다.
- **책 리뷰로 학습**: 영화 리뷰에도 적용은 되지만 도메인 차이가 있을 수 있습니다.

## 전체 재현

데모만 실행할 때는 필요 없습니다. 분석 그림(`figures/`), 수치(`results/`), 모델(`models/`)을 원본 데이터에서 처음부터 다시 만드는 절차입니다.

```bash
pip install -r requirements-full.txt
python -m spacy download en_core_web_md

mkdir -p data/raw
curl -L -o data/raw/goodreads_reviews_spoiler.json.gz \
  https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_spoiler.json.gz   # 620MB

python src/prepare_data.py      # 리뷰 4만 개 샘플링 → 문장 약 72만 개, 책 단위 train/test 분리 (20초)
python src/fetch_book_meta.py   # 책 제목·저자·장르. 2GB 메타데이터를 스트리밍으로 필터링 (네트워크에 따라 10~60분)
python src/eda.py               # 텍스트 분석 그림 figures/01~04, 07~08 (20초)
python src/linguistic.py        # spaCy 문법 분석 그림 figures/10~11 (30초)
python src/item_specificity.py  # 작품 고유 단어 점수 (30초)
python src/train.py             # 모델 학습·평가 figures/05~06, 09 (약 7분)
python src/build_demo_data.py   # 데모 카탈로그: 인기 도서 1,000권 리뷰 + 확률 미리 계산 (1분 30초)
```

- 샘플링과 학습에 난수 시드를 고정해서, 다시 실행해도 같은 결과가 나옵니다. 제출 전에 분석·학습 단계(`eda.py`, `linguistic.py`, `item_specificity.py`, `train.py`)를 다시 실행해 `figures/`와 `results/`가 레포에 저장된 것과 동일하게 나오는 것을 확인했습니다.
- 내려받은 원본(`data/raw/`)과 중간 산출물(`data/processed/`)은 용량이 커서 레포에 넣지 않았습니다(`.gitignore`).

## 폴더 구조

```
app.py                     Streamlit 데모 (책 둘러보기 / 리뷰 직접 입력)
requirements.txt           데모 실행용 패키지
requirements-full.txt      전체 재현용 패키지 (분석·학습 포함)
src/
  prepare_data.py          샘플링, 문장 단위로 펼치기, 책 단위 train/test 분리
  fetch_book_meta.py       책 제목·저자·장르 메타데이터
  textutils.py             토큰화, 문장 분리, 스포일러 단서 단어
  eda.py                   텍스트 분석 그림 (위치·단어·길이·장르)
  linguistic.py            spaCy 품사·개체명·의존 구문 분석 그림
  genres.py                대표 장르 결정
  plot_style.py            그림 공통 스타일
  item_specificity.py      작품 고유 단어 점수 (DF-IIF)
  model.py                 SpoilerModel(1단계), SpoilerModelV2(2단계 스태킹)
  train.py                 학습·평가·단계별 비교·오답 사례
  build_demo_data.py       데모 카탈로그 (책·리뷰·미리 계산한 확률)
data/demo/                 데모용 데이터: 책 1,000권, 리뷰 26,087개, 작품 고유 단어
models/                    학습된 모델 (spoiler_v2.joblib)
figures/                   분석·평가 그림 11장
results/                   분석 수치, 성능 지표, 오답 사례 (JSON)
docs/                      README용 데모 화면
```

## 참고 문헌과 데이터 출처

- Wan, M., Misra, R., Nakashole, N., & McAuley, J. (2019). *Fine-Grained Spoiler Detection from Large-Scale Review Corpora*. ACL 2019. 데이터: [UCSD Book Graph (Goodreads)](https://mengtingwan.github.io/data/goodreads)
- Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). *Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict*. Political Analysis, 16(4), 372–403.
- `data/demo/`의 리뷰는 위 공개 데이터셋에서 데모 실행을 위해 발췌한 것으로, 수업 과제(교육 목적)로만 사용합니다.
