# 🙈 스포일러 자동 가림막 (Spoiler Shield)

책/영화 리뷰를 입력하면 **스포일러가 의심되는 문장만 가리고** 나머지는 읽을 수 있게 하는 서비스입니다.
〈영어데이터처리를위한프로그래밍〉 미니프로젝트.

## 실행 방법

```bash
pip install -r requirements.txt

# 1) 데이터 다운로드 (약 620MB, Goodreads Spoiler 데이터셋)
mkdir -p data/raw
curl -L -o data/raw/goodreads_reviews_spoiler.json.gz \
  https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_spoiler.json.gz

# 2) 전처리 → 분석 → 학습
python src/prepare_data.py      # 리뷰 4만 개 샘플링 → 문장 약 72만 개 (약 20초)
python src/eda.py               # figures/01~04 텍스트 분석 그림 (약 1분)
python src/train.py             # 모델 학습/평가, figures/05~06 (약 10분)

# 3) 데모
streamlit run app.py
```

## 데이터

- **Goodreads Spoiler** (Wan et al., *Fine-grained Spoiler Detection from Large-Scale Review Corpora*, ACL 2019)
  - 리뷰 약 138만 개, 각 문장마다 작성자가 스포일러 태그를 달았는지 여부(0/1)가 라벨로 붙어 있음
  - 스포일러 포함 리뷰는 전체의 6.5%(89,627개)뿐이라, **스포일러 포함 2만 개 + 미포함 2만 개**를 무작위 추출
- 샘플: 리뷰 40,000개 · 책 15,189권 · 문장 715,939개 (스포일러 문장 17.6%)
- **train/test는 책(book_id) 단위로 분리**: 같은 책의 리뷰가 양쪽에 섞이면 인물 이름 등을 외워서 성능이 부풀려지기 때문

## 파이프라인

```
리뷰 원문 ─▶ 문장 분리 ─▶ 특징 추출 ──────────────────────▶ 로지스틱 회귀 ─▶ 스포일러 확률 ─▶ 임계값 이상이면 가림
                         · 단어 1~2gram TF-IDF
                         · 문자 3~5gram TF-IDF (오타/변형 대응)
                         · 리뷰 내 문장 위치
```

## 텍스트 분석 결과 (figures/)

| 그림 | 발견 |
|---|---|
| `01_position.png` | 스포일러는 리뷰 앞부분(3%)에서 후반부(70~80% 지점, 43%)로 갈수록 많아지다가, 마지막 문장(별점·총평)에서 다시 줄어든다 |
| `02_logodds_words.png` | 스포일러 문장의 특징 단어는 **he, she, him, her, died, killed, death, end**이고, 일반 문장은 **this, book, read, I, stars, review**다. 스포일러는 "인물에게 일어난 일", 일반 문장은 "나와 책에 대한 감상" |
| `03_length.png` | 문장 길이(중앙값 14 vs 13단어)는 거의 차이가 없다. 길이가 아니라 내용이 단서 |
| `04_linguistic_features.png` | 고유명사 추정(41% vs 31%)과 단서 단어(13% vs 6%)는 스포일러 문장에, 1인칭(44% vs 38%)과 감상 어휘(38% vs 24%)는 일반 문장에 많다 |

단어 비교에는 단순 빈도 대신 **log-odds ratio with informative Dirichlet prior** (Monroe et al., 2008)를 사용했습니다.
빈도 차이를 그대로 쓰면 희귀어와 기능어가 상위를 차지하는 문제를 통계적으로 보정하는 방법입니다.

## 모델 성능 (테스트셋 140,298문장, 처음 보는 책들)

| 모델 | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 규칙 기반 (단서 단어 30개) | 0.33 | 0.14 | 0.19 | - | - |
| TF-IDF + LR | 0.32 | 0.60 | 0.42 | 0.74 | 0.40 |
| **TF-IDF + LR + 위치** | **0.35** | **0.63** | **0.45** | **0.77** | **0.43** |

- 무작위로 가릴 때의 Precision은 0.17(스포일러 비율)입니다.
- 임계값은 검증셋(학습 데이터의 15%, 책 단위 분리)에서 F1이 최대가 되는 값으로 정했습니다.

## 한계와 오답 분석 (results/error_examples.json)

- **라벨 노이즈**: 작성자가 리뷰 전체를 스포일러 태그로 감싼 경우, *"The writing is extremely good"* 같은 감상 문장도 스포일러로 라벨링되어 있습니다. 반대로 *"Snape kills Dumbledore."* 처럼 명백한 스포일러에 태그가 없는 경우도 있습니다. 모델이 이런 문장을 맞게 판단해도 채점에서는 오답이 됩니다.
- **작품 지식 없음**: 모델은 작품 줄거리를 모르고 말투 패턴으로만 판단하므로, 패턴 없이 은근히 흘리는 스포일러는 놓칩니다.
- **책 리뷰로 학습**: 영화 리뷰에도 적용은 되지만 도메인 차이가 있을 수 있습니다.

## 구조

```
app.py                 Streamlit 데모
src/prepare_data.py    샘플링·문장 펼치기·책 단위 분리
src/eda.py             텍스트 분석 그림
src/model.py           SpoilerModel (TF-IDF + 위치 + LR)
src/train.py           학습·평가·오답 사례
src/textutils.py       토큰화, 문장 분리, 단서 단어
figures/  results/  models/
```
