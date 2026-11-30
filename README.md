# 🙈 리뷰 스포일러 탐지기 (Review Spoiler Detector)

책/영화 리뷰에서 **스포일러가 의심되는 문장만 가리고** 나머지는 읽을 수 있게 하는 서비스입니다.
〈영어데이터처리를위한프로그래밍〉 미니프로젝트.

## 데모

```bash
pip install -r requirements.txt
streamlit run app.py
```

학습된 모델(`models/`)과 데모용 데이터(`data/demo/`)가 레포에 들어 있어서, 데이터를 받지 않아도 바로 실행됩니다.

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

## 전체 재현

```bash
mkdir -p data/raw
curl -L -o data/raw/goodreads_reviews_spoiler.json.gz \
  https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_spoiler.json.gz   # 620MB

python src/prepare_data.py      # 리뷰 4만 개 샘플링 → 문장 약 72만 개, 책 단위 train/test 분리 (20초)
python src/fetch_book_meta.py   # 책 제목·저자·장르 (2GB 메타데이터를 스트리밍으로 필터링, 30~60분)
python src/eda.py               # 텍스트 분석 그림 figures/01~04, 07~08 (2분)
python -m spacy download en_core_web_md
python src/linguistic.py        # spaCy 문법 분석 그림 figures/10~11 (1분)
python src/item_specificity.py  # 작품 고유 단어 점수 (1분)
python src/train.py             # 모델 학습·평가 figures/05~06, 09 (약 10분)
python src/build_demo_data.py   # 데모 카탈로그: 인기 도서 1,000권 리뷰 + 확률 미리 계산 (3분)
```

## 데이터

- **Goodreads Spoiler** (Wan et al., *Fine-grained Spoiler Detection from Large-Scale Review Corpora*, ACL 2019)
  - 리뷰 약 138만 개, 문장마다 작성자가 스포일러 태그를 달았는지(0/1)가 라벨로 붙어 있음
  - 스포일러 포함 리뷰는 6.5%(89,627개)뿐이라 **스포일러 포함 2만 + 미포함 2만 개**를 무작위 추출
- 샘플: 리뷰 40,000개 · 책 15,189권 · 문장 715,939개 (스포일러 문장 17.6%)
- 책 메타데이터(제목·저자·장르): 같은 데이터셋의 `goodreads_books`, `goodreads_book_genres_initial`
- **train/test는 책(book_id) 단위로 분리**: 같은 책이 양쪽에 섞이면 인물 이름을 외워서 성능이 부풀려지므로

## 텍스트 분석: 스포일러 문장은 무엇이 다른가 (figures/)

| 그림 | 발견 |
|---|---|
| `01_position.png` | 스포일러 비율은 리뷰 앞부분(3%)에서 후반부(70~80% 지점, 43%)로 갈수록 높아지다가, 마지막 문장(별점·총평)에서 27%로 내려간다 |
| `02_logodds_words.png` | 스포일러 특징 단어는 **he, she, him, died, killed, death**, 일반 문장 특징 단어는 **this, book, read, I, stars, review**. 스포일러는 "인물에게 일어난 일", 일반 문장은 "나와 책에 대한 감상" |
| `03_length.png` | 문장 길이(중앙값 14 vs 13단어)는 거의 차이가 없다. 길이가 아니라 내용이 단서 |
| `04_linguistic_features.png` | 고유명사 추정(41% vs 31%)과 단서 단어(13% vs 6%)는 스포일러 문장에, 1인칭(44% vs 38%)과 감상 어휘(38% vs 24%)는 일반 문장에 많다 |
| `07_genre_rate.png` | 스포일러 포함 리뷰 비율은 **추리·스릴러 7.4%**가 가장 높고 **논픽션 2.4%**가 가장 낮다 (원본 138만 리뷰 기준) |
| `10_subject_tense.png` | (spaCy 의존 구문 분석) 중심 동사의 주어가 **등장인물(he, she, 이름)인 비율은 스포일러 22% vs 일반 16%**, **책·작가(it, this book)는 13% vs 17%**. 반면 **시제(현재/과거)는 거의 같다**(현재형 42% vs 44%). 정규식(`04`)에서 보인 "줄거리식 현재형" 차이는 시제가 아니라 he/she 주어 차이였다 |
| `11_subject_verb.png` | (주어, 동사 원형) 쌍 비교. 일반 문장: *this be, book be, I read, I enjoy, I recommend*. 스포일러 문장: *[인물] die, [인물] say, he tell* 같은 **인물의 행동**과 함께 *I believe, I understand, I suspect, I know* 같은 **줄거리에 대한 추측·해석** |
| `08_genre_words.png` | 장르마다 스포일러의 내용이 다르다. 로맨스: cheating, HEA, pregnant, married / 추리: killer, murderer, detective / 판타지: magic, queen, king / YA·역사: tris, katniss, jamie, atticus 같은 **인물 이름** |

단어 비교에는 **log-odds ratio with informative Dirichlet prior** (Monroe et al., 2008)를 사용했습니다.
단순 빈도 차이는 희귀어와 기능어에 휘둘리기 쉬워서, 이를 통계적으로 보정한 방법입니다.
`10`·`11`은 spaCy(`en_core_web_md`)의 품사 태깅·개체명 인식·의존 구문 분석으로 학습셋 문장 5만 개(클래스별 2.5만)를 분석했습니다 (`src/linguistic.py`).
정규식 고유명사 추정(문장 중간 대문자 단어)은 spaCy PERSON 개체명의 88%를 잡지만, 정규식이 잡은 것 중 PERSON은 65%뿐입니다.
반대로 뉴스로 학습된 NER은 *Dumbledore*를 PRODUCT로, *Katniss*를 NORP로 잡는 등 소설 속 이름에 약해서, 인물 판정에는 PERSON 개체명과 고유명사 품사(PROPN)를 함께 썼습니다.

`08`은 같은 장르의 일반 문장이 아니라 **다른 장르의 스포일러 문장**과 비교했습니다.
같은 장르의 일반 문장과 비교하면 모든 장르에서 died/killed만 나오기 때문입니다.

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

## 한계와 오답 분석 (`results/error_examples.json`)

- **라벨 노이즈**: 작성자가 리뷰 뒷부분을 통째로 스포일러 태그로 감싸면, *"The writing is extremely good"*이나 *"Four stars"* 같은 감상 문장도 스포일러로 라벨링됩니다. 스포일러 뒤에 오는 짧은 별점 문장의 29%가 스포일러 라벨입니다. 반대로 *"Snape kills Dumbledore."*처럼 명백한 스포일러에 태그가 없는 경우도 있습니다.
- **문맥 특징의 부작용**: 모델이 위 패턴을 배워서, 스포일러 직후의 무해한 문장을 같이 가리는 경향이 있습니다.
- **작품 지식 없음**: 줄거리를 모르고 말투 패턴으로만 판단하므로, 패턴 없이 은근히 흘리는 스포일러는 놓칩니다.
- **장르 분류**: 사용자 선반 이름 기반이라 『위대한 개츠비』가 역사·전기, 『1984』가 판타지로 잡히는 식의 오분류가 있습니다.
- **책 리뷰로 학습**: 영화 리뷰에도 적용은 되지만 도메인 차이가 있을 수 있습니다.

## 구조

```
app.py                     Streamlit 데모 (책 선택 / 직접 입력)
src/prepare_data.py        샘플링·문장 펼치기·책 단위 분리
src/fetch_book_meta.py     책 제목·저자·장르 메타데이터
src/eda.py                 텍스트 분석 그림
src/linguistic.py          spaCy 품사·개체명·의존 구문 분석 그림
src/genres.py              대표 장르 결정
src/item_specificity.py    작품 고유 단어 점수 (DF-IIF)
src/build_demo_data.py     데모 카탈로그 (책·리뷰·미리 계산한 확률)
src/model.py               SpoilerModel(1단계), SpoilerModelV2(2단계 스태킹)
src/train.py               학습·평가·단계별 비교·오답 사례
src/textutils.py           토큰화, 문장 분리, 단서 단어
data/demo/                 데모용 데이터 (레포 포함)
figures/  results/  models/
```
