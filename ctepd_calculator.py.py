#!/usr/bin/env python
# coding: utf-8

# In[5]:


import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# 页面配置
st.set_page_config(
    page_title="CTEPD风险预测计算器",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 慢性血栓栓塞性肺疾病（CTEPD）风险预测计算器")
st.markdown("基于LASSO回归筛选的5个临床预测变量")
st.markdown("---")

# 侧边栏
with st.sidebar:
    st.header("📊 模型信息")
    st.markdown("""
    **建模方法**：LASSO回归  
    **开发样本**：206例（CTEPD 64例）  
    **验证集AUC**：0.821  
    **验证集准确率**：72.6%  
    **验证集召回率**：73.7%  
    **入选变量**：5个
    """)

    st.markdown("---")
    st.header("📋 变量系数")
    coef_data = pd.DataFrame({
        "变量": ["肺栓塞病史", "红细胞计数", "胸痛", "晕厥", "呼吸困难"],
        "系数": [0.4028, 0.0947, -0.0494, 0.0485, 0.0203],
        "方向": ["危险因素 ↑", "危险因素 ↑", "保护因素 ↓", "危险因素 ↑", "危险因素 ↑"]
    })
    st.dataframe(coef_data)

# 输入变量
st.header("📋 输入临床指标")

col1, col2 = st.columns(2)

with col1:
    pe_history = st.selectbox("肺栓塞病史", [0, 1], format_func=lambda x: "无" if x == 0 else "有")
    syncope = st.selectbox("晕厥", [0, 1], format_func=lambda x: "无" if x == 0 else "有")
    dyspnea = st.selectbox("呼吸困难", [0, 1], format_func=lambda x: "无" if x == 0 else "有")

with col2:
    rbc = st.number_input("红细胞计数 (×10¹²/L)", 2.0, 7.0, 4.5, 0.1)
    chest_pain = st.selectbox("胸痛", [0, 1], format_func=lambda x: "无" if x == 0 else "有")

st.markdown("---")
if st.button("🧮 计算CTEPD风险", use_container_width=True):
    # 计算风险
    intercept = -0.8140
    linear = (intercept + 
              0.4028 * pe_history + 
              0.0947 * rbc + 
              -0.0494 * chest_pain + 
              0.0485 * syncope + 
              0.0203 * dyspnea)
    prob = 1 / (1 + np.exp(-linear))
    prob = np.clip(prob, 0.001, 0.999)

    # 风险分层
    if prob < 0.1:
        level, color, sugg = "低危", "#28a745", "常规随访，12个月后复查超声心动图"
    elif prob < 0.2:
        level, color, sugg = "中低危", "#17a2b8", "建议6-12个月复查超声心动图"
    elif prob < 0.3:
        level, color, sugg = "中高危", "#ffc107", "建议6个月复查超声心动图，考虑V/Q扫描"
    else:
        level, color, sugg = "高危", "#dc3545", "建议3-6个月进行V/Q扫描或CTPA，考虑延长抗凝"

    # 显示结果
    st.markdown("---")
    st.header("📊 预测结果")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"""
        <div style="text-align: center; padding: 25px; border-radius: 15px; 
                    background: linear-gradient(135deg, #f8f9fa, #e9ecef);">
            <h1 style="color: {color}; font-size: 48px;">{prob:.1%}</h1>
            <p style="font-size: 20px;">CTEPD风险概率</p>
            <p style="font-size: 24px; color: {color}; font-weight: bold;">{level}</p>
        </div>
        """, unsafe_allow_html=True)

    st.success(f"**临床建议**：{sugg}")

    # 简单贡献图
    st.subheader("📈 各因素贡献")
    contrib = pd.DataFrame({
        "变量": ["肺栓塞病史", "红细胞计数", "胸痛", "晕厥", "呼吸困难"],
        "贡献": [0.4028*pe_history, 0.0947*rbc, -0.0494*chest_pain, 0.0485*syncope, 0.0203*dyspnea]
    }).sort_values("贡献")

    fig = go.Figure()
    colors = ['#28a745' if x < 0 else '#dc3545' for x in contrib["贡献"]]
    fig.add_trace(go.Bar(x=contrib["贡献"], y=contrib["变量"], orientation='h', 
                         marker_color=colors))
    fig.update_layout(height=300, xaxis_title="贡献值")
    st.plotly_chart(fig)

