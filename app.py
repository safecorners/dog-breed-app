"""
🐶 강아지 품종 분류기 (Orange3 로지스틱 회귀 모델 + Streamlit)

동작 방식
1) 사진을 299x299로 줄여서 Orange의 이미지 임베딩 서버(Inception v3)에 보냄
   → Orange3 'Image Embedder' 위젯과 똑같은 방식으로 2048개의 숫자(특징)를 받음
2) Orange3에서 학습한 로지스틱 회귀 모델(model_weights.npz)로 품종 확률 계산
"""

import io
import random
import uuid

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

# ----------------------------------------------------------------------------
# 설정
# ----------------------------------------------------------------------------
EMBED_URL = "https://api.garaza.io/image/inception-v3"  # Orange Image Embedder 서버
IMAGE_SIZE = (299, 299)  # Inception v3 입력 크기 (Orange와 동일)

BREED_KO = {
    "Beagle": "비글",
    "Boxer": "복서",
    "Bulldog": "불독",
    "Dachshund": "닥스훈트",
    "German_Shepherd": "저먼 셰퍼드",
    "Golden_Retriever": "골든 리트리버",
    "Labrador_Retriever": "래브라도 리트리버",
    "Poodle": "푸들",
    "Rottweiler": "로트와일러",
    "Yorkshire_Terrier": "요크셔 테리어",
}

st.set_page_config(page_title="강아지 품종 분류기", page_icon="🐶", layout="centered")


# ----------------------------------------------------------------------------
# 모델 불러오기 (Orange3 .pkcls 에서 뽑아낸 가중치)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    data = np.load("model_weights.npz", allow_pickle=False)
    return {
        "coef": data["coef"],              # (10, 2048)
        "intercept": data["intercept"],    # (10,)
        "classes": [str(c) for c in data["classes"]],
        "impute_means": data["impute_means"],  # 빈 값 채우기용 평균 (Orange 전처리와 동일)
    }


def predict_proba(model, embedding):
    x = np.asarray(embedding, dtype=float)
    nan = np.isnan(x)
    x[nan] = model["impute_means"][nan]
    z = model["coef"] @ x + model["intercept"]
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()


# ----------------------------------------------------------------------------
# 이미지 → 임베딩 (Orange Image Embedder 서버 호출)
# ----------------------------------------------------------------------------
def image_to_jpeg_bytes(image: Image.Image) -> bytes:
    image = ImageOps.exif_transpose(image)  # 휴대폰 사진 회전 보정
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=200)
def get_embedding(jpeg_bytes: bytes):
    params = {
        "machine": str(uuid.getnode()),
        "session": str(random.randint(1, int(1e10))),
        "retry": 1,
    }
    for attempt in range(3):
        params["retry"] = attempt + 1
        resp = requests.post(
            EMBED_URL,
            params=params,
            data=jpeg_bytes,
            headers={"Content-Type": "image/jpeg"},
            timeout=60,
        )
        if resp.ok and resp.content:
            emb = resp.json().get("embedding")
            if emb:
                return emb
    raise RuntimeError(f"임베딩 서버 응답 오류 (HTTP {resp.status_code})")


# ----------------------------------------------------------------------------
# 화면
# ----------------------------------------------------------------------------
st.title("🐶 강아지 품종 분류기")
st.caption("Orange3에서 학습한 로지스틱 회귀 모델 · Inception v3 이미지 임베딩")

model = load_model()

with st.expander("분류할 수 있는 품종 (10종)"):
    st.write(", ".join(f"{BREED_KO.get(c, c)}({c})" for c in model["classes"]))

tab_upload, tab_camera = st.tabs(["📁 사진 올리기", "📷 카메라로 찍기"])
with tab_upload:
    uploaded = st.file_uploader("강아지 사진을 올려 주세요", type=["jpg", "jpeg", "png", "webp", "bmp"])
with tab_camera:
    camera = st.camera_input("카메라로 강아지를 찍어 주세요")

source = uploaded or camera
if source is None:
    st.info("사진을 올리거나 카메라로 찍으면 품종을 알려 줄게요.")
    st.stop()

image = Image.open(source)
st.image(ImageOps.exif_transpose(image), caption="입력한 사진", width="stretch")

jpeg = image_to_jpeg_bytes(image)
with st.spinner("사진의 특징을 뽑는 중... (Inception v3)"):
    try:
        embedding = get_embedding(jpeg)
    except Exception as e:  # noqa: BLE001
        st.error(
            "이미지 임베딩 서버(api.garaza.io)에 연결하지 못했어요. "
            "잠시 후 다시 시도해 주세요.\n\n" + f"자세한 오류: {e}"
        )
        st.stop()

if len(embedding) != model["coef"].shape[1]:
    st.error(f"임베딩 크기가 맞지 않아요: {len(embedding)}개 (필요: {model['coef'].shape[1]}개)")
    st.stop()

proba = predict_proba(model, embedding)
order = np.argsort(proba)[::-1]
best = order[0]
best_name = model["classes"][best]

st.subheader("결과")
st.success(f"이 강아지는 **{BREED_KO.get(best_name, best_name)}** ({best_name}) 같아요! — {proba[best]*100:.1f}%")
if proba[best] < 0.5:
    st.warning("확신이 낮아요. 학습한 10개 품종이 아니거나, 강아지가 잘 안 보이는 사진일 수 있어요.")

df = pd.DataFrame(
    {
        "품종": [f"{BREED_KO.get(model['classes'][i], model['classes'][i])}" for i in order],
        "확률(%)": [round(float(proba[i]) * 100, 2) for i in order],
    }
)
st.bar_chart(df.set_index("품종"), horizontal=True)
st.dataframe(df, hide_index=True, width="stretch")
