import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib

# =========================================================================
# ⚙️ 1. 페이지 기본 설정 및 디자인
# =========================================================================
st.set_page_config(
    page_title="실시간 AI 피싱 사이트 탐지기",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ 실시간 초경량 AI 피싱 사이트 탐지 시스템")
st.markdown("머신러닝 알고리즘(Random Forest)을 활용하여 입력하신 URL 주소의 위험성을 분석합니다.")
st.write("---")

# =========================================================================
# 💾 2. 학습된 초경량 AI 모델 패키지 불러오기
# =========================================================================
@st.cache_resource # 웹앱이 새로고침될 때마다 모델을 다시 로드하지 않도록 속도 최적화
def load_ai_model():
    try:
        # 코랩에서 추출한 초경량 모델 파일 이름 적용
        packet = joblib.load('final_lite_rfuck_model.pkl')
        return packet['model'], packet['columns']
    except FileNotFoundError:
        st.error("🚨 'final_lite_rfuck_model.pkl' 파일을 찾을 수 없습니다. 같은 폴더에 모델 파일을 넣어주세요.")
        return None, None

rf_model, X_train_columns = load_ai_model()

# =========================================================================
# 🌐 3. 주소 문자열을 6개 핵심 변수 수치로 파싱하는 엔진 함수 (코랩과 100% 동일)
# =========================================================================
def URL_to_Features_Lite_Streamlit(url, target_columns):
    features = {}
    
    # [규칙 1] IP 주소 포함 여부
    features['having_IPhaving_IP_Address'] = -1 if re.search(r'(([0-9]|[1-9][0-9]|1[0-9]{2}|2[0-4][0-9]|25[0-5])\.){3}([0-9]|[1-9][0-9]|1[0-9]{2}|2[0-4][0-9]|25[0-5])', url) else 1
    
    # [규칙 2] URL 길이
    features['URLURL_Length'] = 1 if len(url) < 54 else (0 if len(url) <= 75 else -1)
    
    # [규칙 3] 주소 축약 서비스
    features['Shortining_Service'] = -1 if re.search(r'bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im|is\.gd|cli\.gs', url) else 1
    
    # [규칙 4] 골뱅이 기호
    features['having_At_Symbol'] = -1 if "@" in url else 1
    
    # [규칙 5] 하이픈 기호
    features['Prefix_Suffix'] = -1 if "-" in url else 1
    
    # [규칙 6] HTTPS 연결 여부
    features['SSLfinal_State'] = -1 if url.startswith('http://') else 1

    # 모델 파일에 저장된 학습 당시의 6개 컬럼 순서와 완벽히 일치시켜 데이터프레임 반환
    return pd.DataFrame([features])[target_columns]

# =========================================================================
# 📥 4. 사용자 입력 창 및 탐지 가동
# =========================================================================
if rf_model is not None:
    # 텍스트 입력창 생성
    user_url = st.text_input("🔗 검사하고 싶은 웹사이트의 전체 링크(URL)를 입력하세요:", 
                            placeholder="https://www.google.com")
    
    # 검사하기 버튼 생성
    if st.button("🔍 실시간 검사 시작"):
        if not user_url.strip():
            st.warning("주소를 입력해 주세요!")
        else:
            with st.spinner("AI 엔진이 URL 내 패턴을 정밀 분석 중입니다..."):
                # 1. 텍스트 -> 코랩과 동일한 6개 변수 데이터프레임 변환
                input_data = URL_to_Features_Lite_Streamlit(user_url, X_train_columns)
                
                # 2. AI 예측 및 확률 계산
                url_prediction = rf_model.predict(input_data)
                probabilities = rf_model.predict_proba(input_data)[0]
                
                # 안전(1) 인덱스 찾아서 점수 변환
                normal_idx = np.where(rf_model.classes_ == 1)[0][0]
                safety_score = probabilities[normal_idx] * 100
                
            # =========================================================================
            # 📊 5. 최종 결과 대시보드 출력
            # =========================================================================
            st.write("### 🚨 AI 실시간 판독 결과 보고서")
            
            # 메트릭 카드로 안전 신뢰도 시각화
            st.metric(label="🛡️ AI가 분석한 이 사이트의 [안전 신뢰도]", value=f"{safety_score:.2f}%")
            
            # 프로그레스 바(진행 바)로 시각적 효과 부여
            st.progress(int(safety_score))
            
            st.write("---")
            
            # 최종 판정 조건문 (예측 결과가 -1이거나 안전 확률이 50% 미만일 때)
            if url_prediction[0] == -1 or safety_score < 50:
                st.error(f"❌ **위험: [{user_url}] 주소에서 피싱 패턴이 감지되었습니다!**")
                st.subheader(f"📢 안전 확률이 {safety_score:.2f}%로 낮으니 절대 접속하지 마십시오.")
            else:
                st.success(f"✅ **안전: [{user_url}] 주소는 정상적인 사이트로 판단됩니다.**")
                st.subheader("📢 안심하고 이용하셔도 좋습니다.")