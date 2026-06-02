import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
# 💡 정밀한 취향 분석 알고리즘 복구
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 0. 무료 고속 AI (Groq API) Secrets 연동 호출
# ==========================================
groq_api_key = st.secrets.get("keykey", None)

def call_llm_api(prompt):
    if not groq_api_key:
        return "ERROR: Streamlit Secrets에서 'keykey'를 불러올 수 없습니다."
        
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {
                "role": "system", 
                "content": "너는 미술관 큐레이터야. 유저의 관심사를 파고드는 질문을 제공해야 해. 인사말이나 서론, 결론은 모두 생략하고 오직 지정된 '질문:', '1.', '2.', '3.' 포맷으로만 답변을 채워줘."
            },
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
        else:
            return f"API_ERROR_CODE_{response.status_code}: {response.text}"
    except Exception as e:
        return f"EXCEPTION_ERROR: {str(e)}"

# ==========================================
# 1. 페이지 기본 설정 및 데이터 불러오기 (엑셀 & CSV 모두 지원하도록 방어)
# ==========================================
st.set_page_config(page_title="MMCA 전시 큐레이션", page_icon="🎨", layout="wide")

@st.cache_data
def load_data():
    # 💡 엑셀과 CSV 중 있는 파일로 자동으로 안전하게 읽어오도록 개선
    try:
        past_df = pd.read_excel('최종_4대장르_과거전시.xlsx')
        current_df = pd.read_excel('최종_4대장르_현재전시.xlsx')
    except Exception:
        try:
            past_df = pd.read_csv('past.csv', encoding='utf-8')
            current_df = pd.read_csv('current.csv', encoding='utf-8')
        except Exception:
            past_df = pd.read_csv('past.csv', encoding='cp949')
            current_df = pd.read_csv('current.csv', encoding='cp949')
            
    # 결측치 처리
    for col in ['top_tags', 'genres']:
        if col in past_df.columns:
            past_df[col] = past_df[col].fillna('')
        if col in current_df.columns:
            current_df[col] = current_df[col].fillna('')
            
    return past_df, current_df

past_df, current_df = load_data()

# ==========================================
# 2. 세션 스테이트(Session State) 초기화
# ==========================================
if 'page' not in st.session_state:
    st.session_state.page = 1  
if 'selected_titles' not in st.session_state:
    st.session_state.selected_titles = []
if 'current_q_idx' not in st.session_state:
    st.session_state.current_q_idx = 0      
if 'questions_list' not in st.session_state:
    st.session_state.questions_list = []    
if 'options_list' not in st.session_state:
    st.session_state.options_list = []      
if 'user_answers_accumulated' not in st.session_state:
    st.session_state.user_answers_accumulated = [] 

st.title("🎨 당신을 위한 맞춤형 전시 큐레이션")
st.caption("선택하신 과거 전시별로 맞춤형 심층 질문을 드려 취향 파악 후, 최적의 현재 전시를 추천합니다.")
st.markdown("---")

# ==========================================
# PAGE 1: 온보딩 (과거 전시 선택)
# ==========================================
if st.session_state.page == 1:
    st.markdown("#### STEP 1. 과거에 관람했거나 흥미로워 보이는 전시를 골라주세요! (최대 3개)")
    
    selected_past_titles = st.multiselect(
        "전시 검색 및 선택 (최대 3개까지 선택 가능)", 
        options=past_df['title'].tolist(),
        default=st.session_state.selected_titles,
        placeholder="여기를 클릭하여 전시를 선택하세요"
    )
    
    if len(selected_past_titles) > 3:
        st.error("🚨 전시는 최대 3개까지만 고를 수 있습니다! 3개 이하로 조정해주세요.")
        selected_past_titles = selected_past_titles[:3]

    if st.button("내 취향 분석 질문 생성하기 ➡️"):
        if not selected_past_titles:
            st.warning("최소 1개 이상의 전시를 선택해 주세요!")
        elif not groq_api_key:
            st.error("🔑 Streamlit Secrets에 'keykey' 설정 상태를 확인해주세요.")
        else:
            with st.spinner("선택하신 전시들 각각의 취향 분석 문항을 실시간으로 구성하는 중입니다..."):
                st.session_state.selected_titles = selected_past_titles
                
                generated_questions = []
                generated_options = []
                
                for title in selected_past_titles:
                    single_df = past_df[past_df['title'] == title].iloc[0]
                    user_tags = single_df['top_tags'] if 'top_tags' in past_df.columns else ''
                    user_genres = single_df['genres'] if 'genres' in past_df.columns else ''
                    
                    prompt = f"""
유저가 전시회 제목과 직관적인 키워드만 보고 흥미를 느껴 선택한 [{title}] 전시 정보입니다.
- 관련 장르: {user_genres}
- 핵심 태그 키워드: {user_tags}

이 전시의 제목과 태그를 보고 이 유저가 '어떤 관심이나 취향'을 가지고 이 전시를 골랐을지 유추하여, 유저의 관심 분야를 한 단계 더 깊게 파고들 수 있는 '구체적인 질문 1개'와 '명확한 객관식 선택지 3개'를 한국어로 만들어주세요.

[⚠️ 중요 작성 규칙]
1. 전시회의 세부 내용이나 해설을 구구절절 묻지 마세요. 유저가 이 전시의 '장르나 태그'에 왜 매력을 느꼈는지, 그 '관심사' 자체에 중점을 두고 질문을 만드세요.
2. 제3자를 지칭하는 말은 절대 쓰지 마세요. 화면을 보고 있는 사람에게 직접 질문하듯 "~에 관심이 가시나요?", "~를 선호하시나요?"처럼 친근한 대화체로 작성하세요.
3. 선택지(1, 2, 3)는 유저가 본인의 취향에 맞춰 확실하게 고를 수 있는 형태로 작성하세요.
4. 잡설은 생략하고 반드시 아래 형태로만 출력하세요.

질문: [유저의 직관적 관심사를 파고드는 질문]
1. [선택지 1]
2. [선택지 2]
3. [선택지 3]
"""
                    
                    llm_output = call_llm_api(prompt)
                    
                    if llm_output and not any(x in llm_output for x in ["ERROR", "API_ERROR", "EXCEPTION"]):
                        lines = [l.strip() for l in llm_output.split('\n') if l.strip()]
                        q_line = None
                        options = []
                        
                        for line in lines:
                            if "질문:" in line:
                                q_line = line.split("질문:")[-1].strip()
                            elif line.startswith("1.") or line.startswith("1번"):
                                options.append(line)
                            elif line.startswith("2.") or line.startswith("2번"):
                                options.append(line)
                            elif line.startswith("3.") or line.startswith("3번"):
                                options.append(line)
                                
                        if q_line and len(options) == 3:
                            generated_questions.append(q_line)
                            generated_options.append(options)
                        else:
                            generated_questions.append(f"[{title}] 전시의 어떤 분위기나 키워드에 가장 끌리셨나요?")
                            generated_options.append(["1. 전통과 현대가 융합된 독창적인 표현 기법", "2. 작품이 품고 있는 깊이 있는 시대적 메시지", "3. 전시가 전하는 고유한 감성과 새로운 시각적 자극"])
                    else:
                        generated_questions.append(f"[{title}] 전시의 어떤 분위기나 키워드에 가장 끌리셨나요?")
                        generated_options.append(["1. 전통과 현대가 융합된 독창적인 표현 기법", "2. 작품이 품고 있는 깊이 있는 시대적 메시지", "3. 전시가 전하는 고유한 감성과 새로운 시각적 자극"])

                st.session_state.questions_list = generated_questions
                st.session_state.options_list = generated_options
                st.session_state.current_q_idx = 0
                st.session_state.user_answers_accumulated = []
                st.session_state.page = 2
                st.rerun()

# ==========================================
# PAGE 2: 개별 전시 질문 루프 단계
# ==========================================
elif st.session_state.page == 2:
    idx = st.session_state.current_q_idx
    total_q = len(st.session_state.questions_list)
    current_title = st.session_state.selected_titles[idx]
    
    st.markdown(f"#### STEP 2. 당신의 취향 구체화 질문 ({idx + 1} / {total_q})")
    st.info(f"🎨 과거 전시 **[{current_title}]**에 대한 분석 문항입니다.")
    
    st.markdown(f"### ❓ {st.session_state.questions_list[idx]}")
    
    user_choice = st.radio(
        "가장 마음에 드는 답변 방향을 골라주세요:", 
        options=st.session_state.options_list[idx],
        key=f"q_radio_{idx}"
    )
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("⬅️ 처음으로 (전시 재선택)"):
            st.session_state.page = 1
            st.rerun()
            
    with col2:
        if idx == total_q - 1:
            if st.button("최종 전시 추천받기 🎯"):
                st.session_state.user_answers_accumulated.append(user_choice)
                
                with st.spinner("선택하신 모든 답변을 종합하여 알고리즘 유사도를 연산하고 있습니다..."):
                    user_selected_df = past_df[past_df['title'].isin(st.session_state.selected_titles)]
                    
                    user_tags = " ".join(user_selected_df['top_tags'].tolist()) if 'top_tags' in past_df.columns else ''
                    user_genres = " ".join(user_selected_df['genres'].tolist()) if 'genres' in past_df.columns else ''
                    
                    # 실시간 유저 선택지 단어를 추출해서 가중치 부여 (5번 반복)
                    answer_keywords = " ".join(st.session_state.user_answers_accumulated).replace('1.', '').replace('2.', '').replace('3.', '')
                    answer_boost = (answer_keywords + " ") * 5
                    
                    # 최종 프로필 텍스트 및 현재 전시 피처 텍스트 생성
                    user_profile_text = user_genres + " " + (user_tags + " ") * 3 + " " + answer_boost
                    current_df['features'] = current_df['genres'] + " " + (current_df['top_tags'] + " ") * 3
                    
                    # 💡 원본 라이브러리(TF-IDF + Cosine) 연산 복구 및 적용
                    tfidf = TfidfVectorizer()
                    all_text = [user_profile_text] + current_df['features'].tolist()
                    tfidf_matrix = tfidf.fit_transform(all_text)
                    
                    user_vector = tfidf_matrix[0:1]
                    current_vectors = tfidf_matrix[1:]
                    
                    sim_scores = cosine_similarity(user_vector, current_vectors).flatten()
                    current_df['similarity'] = sim_scores
                    
                    st.session_state.top_recommendations = current_df.sort_values(by='similarity', ascending=False).head(3)
                    st.session_state.page = 3
                    st.rerun()
        else:
            if st.button("다음 취향 질문 ➡️"):
                st.session_state.user_answers_accumulated.append(user_choice)
                st.session_state.current_q_idx += 1
                st.rerun()

# ==========================================
# PAGE 3: 최종 추천 결과 화면
# ==========================================
elif st.session_state.page == 3:
    st.balloons()  
    st.markdown("### ✨ 취향 종합 분석 완료! 당신을 위한 추천 전시 TOP 3")
    st.caption("유저님의 질문 답변 데이터가 고르게 반영된 개인 맞춤형 다이나믹 추천 결과입니다.")
    
    cols = st.columns(3)
    for idx, (i, row) in enumerate(st.session_state.top_recommendations.iterrows()):
        with cols[idx]:
            st.info(f"**{idx+1}위. {row['title']}**")
            
            # 유연한 컬럼명 맵핑 처리
            inst_col = 'cntc_instt_nm' if 'cntc_instt_nm' in current_df.columns else current_df.columns[1]
            period_col = 'period' if 'period' in current_df.columns else current_df.columns[2]
            tags_col = 'top_tags' if 'top_tags' in current_df.columns else current_df.columns[3]
            genres_col = 'genres' if 'genres' in current_df.columns else current_df.columns[4]
            
            st.write(f"🏢 **장소:** {row[inst_col]}")
            st.write(f"📅 **기간:** {row[period_col]}")
            st.write(f"🏷️ **핵심 태그:** {row[tags_col]}")
            st.caption(f"🎨 **매칭 장르:** {row[genres_col]}")
            
            # 순수 다이나믹 유사도 점수 반영
            st.metric(label="취향 일치도", value=f"{row['similarity'] * 100:.1f}%")
            
    st.markdown("---")
    if st.button("🔄 처음부터 다시 테스트하기"):
        st.session_state.page = 1
        st.session_state.selected_titles = []
        st.session_state.current_q_idx = 0
        st.session_state.questions_list = []
        st.session_state.options_list = []
        st.session_state.user_answers_accumulated = []
        st.rerun()