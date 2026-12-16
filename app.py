import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import platform
plt.rcParams["font.family"] = "Malgun Gothic" if platform.system() == "Windows" else "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

# 페이지 기본 설정
st.set_page_config(page_title="데이터 직군 연봉 예측기", page_icon="💼", layout="wide")

# 1. 데이터 로드 및 모델 학습 (캐싱 처리로 속도 최적화)
@st.cache_resource
def load_and_train_model():
    df = pd.read_excel("ds_salaries.csv.xlsx", sheet_name="ds_salaries")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    def categorize_job(title):
        t = str(title).lower()
        if any(k in t for k in ["machine learning", "ml", "ai", "deep learning", "nlp", "computer vision", "research"]):
            return "ML/AI & Research"
        elif "engineer" in t or "architect" in t or "etl" in t:
            return "Data Engineer"
        elif "scientist" in t:
            return "Data Scientist"
        elif "analyst" in t or "analytics" in t or "bi" in t:
            return "Data Analyst"
        else:
            return "Management / Other"

    df["job_category"] = df["job_title"].apply(categorize_job)
    df["exp_num"] = df["experience_level"].map({"EN": 0, "MI": 1, "SE": 2, "EX": 3})

    conditions = [
        (df["company_location"] == "US") & (df["employee_residence"] == "US"),
        (df["company_location"] == "US") & (df["employee_residence"] != "US"),
        (df["company_location"] != "US") & (df["employee_residence"] != "US"),
    ]
    choices = ["US Co / US Res", "US Co / Non-US Res", "Non-US Co / Non-US Res"]
    df["loc_res_group"] = np.select(conditions, choices, default="Other")

    features = ["work_year", "exp_num", "job_category", "loc_res_group", "remote_ratio", "company_size"]
    cat_cols = ["job_category", "loc_res_group", "company_size"]
    num_cols = ["work_year", "exp_num", "remote_ratio"]

    X = df[features]
    y = df["salary_in_usd"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    pipe = Pipeline([("pre", pre), ("reg", rf)])
    pipe.fit(X, y)

    # 피처 중요도 추출
    ohe_names = pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    importances = pd.Series(
        pipe.named_steps["reg"].feature_importances_,
        index=list(ohe_names) + num_cols
    ).sort_values(ascending=False)

    return pipe, importances

model, importances = load_and_train_model()

# 2. 헤더 영역
st.title("💼 데이터 직군 연봉 예측 및 가설 시뮬레이터")
st.markdown("가설 (**기업 위치 × 직원 거주지**) 기반 Random Forest 모델로 예상 연봉과 지역별 격차를 확인해 보세요.")
st.divider()

# 3. 사이드바 (사용자 입력)
st.sidebar.header("⚙️ 조건 설정")

job_category = st.sidebar.selectbox(
    "직군 (Job Category)",
    ["Data Scientist", "Data Engineer", "Data Analyst", "ML/AI & Research", "Management / Other"]
)
exp_label = st.sidebar.selectbox(
    "경력 수준 (Experience Level)",
    ["EN (주니어/신입)", "MI (미드레벨)", "SE (시니어)", "EX (임원/리드)"],
    index=2
)
exp_map = {"EN (주니어/신입)": 0, "MI (미드레벨)": 1, "SE (시니어)": 2, "EX (임원/리드)": 3}
exp_num = exp_map[exp_label]

is_us_co = st.sidebar.radio("기업 본사 위치", ["미국 (US)", "비미국 (Non-US)"])
is_us_res = st.sidebar.radio("직원 거주지", ["미국 (US)", "비미국 (Non-US)"])

remote_ratio = st.sidebar.select_slider("원격근무 비율 (%)", options=[0, 50, 100], value=100)
company_size = st.sidebar.radio("회사 규모", ["L (대기업)", "M (중견기업)", "S (소기업)"], index=1)
size_code = company_size.split()[0]
work_year = st.sidebar.selectbox("기준 연도", [2020, 2021, 2022], index=2)

# loc_res_group 매핑
if is_us_co == "미국 (US)" and is_us_res == "미국 (US)":
    loc_res_group = "US Co / US Res"
elif is_us_co == "미국 (US)" and is_us_res == "비미국 (Non-US)":
    loc_res_group = "US Co / Non-US Res"
elif is_us_co == "비미국 (Non-US)" and is_us_res == "비미국 (Non-US)":
    loc_res_group = "Non-US Co / Non-US Res"
else:
    loc_res_group = "Other"

# 4. 예측 수행 (평균 예측값 + 트리별 예측 분포로 범위 산출)
input_df = pd.DataFrame([{
    "work_year": work_year,
    "exp_num": exp_num,
    "job_category": job_category,
    "loc_res_group": loc_res_group,
    "remote_ratio": remote_ratio,
    "company_size": size_code
}])

pred_usd = model.predict(input_df)[0]

# 개별 트리(200개)의 예측값으로 25%~75% 신뢰 범위 계산
X_transformed = model.named_steps["pre"].transform(input_df)
tree_preds = np.array([tree.predict(X_transformed)[0] for tree in model.named_steps["reg"].estimators_])
q25, q75 = np.percentile(tree_preds, [25, 75])

# KPI 출력
col1, col2, col3 = st.columns(3)
col1.metric("예상 연봉 (USD)", f"${pred_usd:,.0f}")
col2.metric("예상 연봉 (원화, 1,350원 기준)", f"약 {pred_usd * 1350 / 10000:,.0f}만 원")
col3.metric("예측 분포 범위 (IQR 25%~75%)", f"${q25:,.0f} ~ ${q75:,.0f}")

st.divider()

# 5. 하단 2단 레이아웃: [좌] 가설 2 시뮬레이션 / [우] 피처 중요도
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("🌍 가설 시뮬레이션: 동일 스펙, 지역만 바꾸면?")
    sim_groups = ["US Co / US Res", "US Co / Non-US Res", "Non-US Co / Non-US Res"]
    sim_df = pd.concat([input_df.assign(loc_res_group=g) for g in sim_groups], ignore_index=True)
    sim_preds = model.predict(sim_df)

    fig1, ax1 = plt.subplots(figsize=(6.5, 4))
    colors = ["#E11D48" if g == loc_res_group else "#94A3B8" for g in sim_groups]
    bars = ax1.bar(sim_groups, sim_preds, color=colors, width=0.5)
    for bar, val in zip(bars, sim_preds):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 3000, f"${val:,.0f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax1.set_ylabel("Predicted Salary (USD)")
    ax1.set_ylim(0, max(sim_preds) * 1.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig1)
    st.caption("※ 빨간색 막대가 현재 선택한 조건입니다.")

with right_col:
    st.subheader("📊 모델의 핵심 판단 기준 (Feature Importance Top 6)")
    top6 = importances.head(6)
    fig2, ax2 = plt.subplots(figsize=(6.5, 4))
    bar_cols = ["#E11D48" if "loc_res_group" in idx else "#334155" for idx in top6.index]
    ax2.barh(top6.index[::-1], (top6.values * 100)[::-1], color=bar_cols[::-1], height=0.55)
    for i, v in enumerate((top6.values * 100)[::-1]):
        ax2.text(v + 0.8, i, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Importance (%)")
    ax2.set_xlim(0, 48)
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    st.pyplot(fig2)