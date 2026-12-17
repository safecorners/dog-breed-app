# 🐶 강아지 품종 분류기 (Orange3 + Streamlit)

Orange3에서 **Image Embedder(Inception v3) → Logistic Regression**으로 학습한 모델을 웹앱으로 만든 것입니다.
비글, 복서, 불독, 닥스훈트, 저먼 셰퍼드, 골든 리트리버, 래브라도 리트리버, 푸들, 로트와일러, 요크셔 테리어 — 10개 품종을 분류합니다.

## 파일 구성
| 파일 | 설명 |
|---|---|
| `app.py` | Streamlit 웹앱 |
| `model_weights.npz` | Orange3 모델(.pkcls)에서 뽑아낸 로지스틱 회귀 가중치 (앱이 사용) |
| `requirements.txt` | 필요한 패키지 |

## 동작 원리
1. 사진을 299×299로 줄여 Orange의 이미지 임베딩 서버(`api.garaza.io`, Inception v3)로 보냅니다.
   Orange의 Image Embedder 위젯과 같은 서버·같은 방식이라 학습 때와 똑같은 2048개 특징을 받습니다.
2. 그 특징에 로지스틱 회귀 가중치를 곱해 품종별 확률을 계산합니다. (Orange 예측값과 동일함을 확인)

## 내 컴퓨터에서 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud에 배포
1. 이 폴더의 파일을 GitHub 저장소에 올립니다.
2. https://share.streamlit.io 에서 **Create app** → 저장소 선택 → Main file: `app.py` → **Deploy**
