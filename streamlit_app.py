# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import shap
import matplotlib.pyplot as plt
import os
import sys

# 添加src目录到Python路径
sys.path.append('src')

# 设置页面配置
st.set_page_config(
    page_title="AKI预测模型系统",
    page_icon="🏥",
    layout="wide"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background-color: #f0f2f6;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# 标题
st.markdown('<h1 class="main-header">🏥 AKI预测模型系统</h1>', unsafe_allow_html=True)

# 加载模型和数据
@st.cache_data
def load_models():
    """加载所有训练好的模型"""
    models = {}
    model_files = [f for f in os.listdir('results/models') if f.endswith('_model.pkl')]
    for file in model_files:
        model_name = file.replace('_model.pkl', '')
        models[model_name] = joblib.load(f'results/models/{file}')
    return models

@st.cache_data
def load_performance_data():
    """加载模型性能数据"""
    if os.path.exists('results/reports/model_performance_comparison.csv'):
        return pd.read_csv('results/reports/model_performance_comparison.csv')
    return None

@st.cache_data
def load_feature_importance():
    """加载特征重要性数据"""
    if os.path.exists('results/reports/feature_importance_all_models.csv'):
        return pd.read_csv('results/reports/feature_importance_all_models.csv')
    return None

# 侧边栏
st.sidebar.title("导航")
page = st.sidebar.selectbox(
    "选择页面",
    ["主页", "模型对比", "特征降维分析", "单个预测", "批量预测", "SHAP分析"]
)

# 主页
if page == "主页":
    st.write("欢迎使用AKI预测模型系统！本系统基于11种机器学习算法构建，用于预测急性肾损伤风险。")
    
    st.markdown("---")  # 添加分隔线
    
    # 动态获取统计信息
    @st.cache_data
    def get_system_stats():
        # 获取模型数量
        model_count = len([f for f in os.listdir('results/models') if f.endswith('_model.pkl')])
        
        # 获取数据信息
        if os.path.exists('data/feature_sig_refA1A2.csv'):
            df = pd.read_csv('data/feature_sig_refA1A2.csv')
            sample_count = len(df)
            feature_count = len(df.columns) - 2  # 减去subject_name和group_info列
        else:
            sample_count = 0
            feature_count = 0
            
        return model_count, feature_count, sample_count
    
    model_count, feature_count, sample_count = get_system_stats()
    
    # 使用容器包装统计信息
    with st.container():
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("模型数量", f"{model_count}个")
        
        with col2:
            st.metric("特征数量", f"{feature_count}个")
        
        with col3:
            st.metric("样本数量", f"{sample_count}个")
    
    st.markdown("---")  # 添加分隔线
    
    # 系统特点
    st.markdown('<h2 class="sub-header">系统特点</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **多模型集成**
        - AdaBoost、ANN、决策树等11种算法
        - 网格搜索优化超参数
        - 交叉验证评估性能
        """)
        
        st.success("""
        **全面的评估指标**
        - AUC、准确率、敏感性、特异性
        - PPV、NPV、F1分数
        - ROC曲线、PR曲线、校准曲线
        """)
    
    with col2:
        st.warning("""
        **SHAP可解释性**
        - 特征重要性分析
        - 个体预测解释
        - 特征依赖关系可视化
        """)
        
        st.error("""
        **智能特征选择**
        - 基于SHAP值的特征降维
        - 自动识别最优特征数量
        - 保持模型性能的同时减少特征
        """)

# 模型对比页面
elif page == "模型对比":
    st.markdown('<h2 class="sub-header">模型性能对比</h2>', unsafe_allow_html=True)
    
    # 加载性能数据
    performance_df = load_performance_data()
    
    if performance_df is not None:
        # 创建标签页
        tab1, tab2, tab3, tab4 = st.tabs(["性能指标", "ROC曲线", "DeLong检验", "决策曲线"])
        
        with tab1:
            # 性能表格
            st.subheader("性能指标对比表")
            st.dataframe(performance_df, height=400)
            
            # AUC对比条形图
            st.subheader("AUC分数对比")
            fig_auc = px.bar(performance_df, x='Model', y='AUC', 
                             title='各模型AUC分数对比',
                             color='AUC', color_continuous_scale='Blues')
            fig_auc.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_auc, use_container_width=True)
            
            # 雷达图对比
            st.subheader("Top 5模型综合性能雷达图")
            top5_models = performance_df.head(5)
            
            categories = ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'F1']
            
            fig_radar = go.Figure()
            
            for _, row in top5_models.iterrows():
                values = [float(row[cat]) for cat in categories]
                fig_radar.add_trace(go.Scatterpolar(
                    r=values + values[:1],
                    theta=categories + [categories[0]],
                    fill='toself',
                    name=row['Model']
                ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=True,
                title="模型性能雷达图对比"
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        
        with tab2:
            st.subheader("ROC曲线对比")
            # 显示ROC曲线图片
            if os.path.exists('results/figures/roc_curves_comparison.png'):
                st.image('results/figures/roc_curves_comparison.png')
            else:
                st.warning("ROC曲线图尚未生成")
        
        with tab3:
            st.subheader("DeLong检验结果")
            # 加载DeLong检验结果
            if os.path.exists('results/reports/delong_test_pvalues.csv'):
                delong_pvalues = pd.read_csv('results/reports/delong_test_pvalues.csv', index_col=0)
                
                # 创建热图
                fig_delong = px.imshow(delong_pvalues.astype(float), 
                                     labels=dict(x="模型", y="模型", color="p值"),
                                     title="模型间AUC差异显著性检验 (p值)",
                                     color_continuous_scale='RdYlBu_r')
                st.plotly_chart(fig_delong, use_container_width=True)
                
                # 显示显著性差异
                st.write("**显著性差异说明** (p < 0.05):")
                for i in range(len(delong_pvalues)):
                    for j in range(i+1, len(delong_pvalues)):
                        p_val = float(delong_pvalues.iloc[i, j])
                        if p_val < 0.05:
                            st.write(f"- {delong_pvalues.index[i]} vs {delong_pvalues.columns[j]}: p = {p_val:.4f}")
            else:
                st.warning("DeLong检验结果尚未生成")
        
        with tab4:
            st.subheader("决策曲线分析")
            # 显示决策曲线图片
            if os.path.exists('results/figures/decision_curves.png'):
                st.image('results/figures/decision_curves.png')
                st.info("决策曲线分析评估了模型的临床实用性。曲线越高表示该模型在相应阈值下的净收益越大。")
            else:
                st.warning("决策曲线图尚未生成")
    else:
        st.warning("未找到模型性能数据，请先运行main.py训练模型。")

# 特征降维分析页面
elif page == "特征降维分析":
    st.markdown('<h2 class="sub-header">特征降维分析</h2>', unsafe_allow_html=True)
    
    st.info("""
    本页面展示基于SHAP值的特征选择分析结果。根据学术要求，我们测试了从3个到31个特征的所有组合，
    为每个模型找到最优的特征数量，确保在保持模型性能的同时减少特征复杂度。
    """)
    
    # 检查特征降维结果文件
    if os.path.exists('results/figures/feature_reduction_curves.png'):
        st.subheader("特征数量 vs AUC曲线")
        st.image('results/figures/feature_reduction_curves.png')
        
        # 显示特征降维报告（简化版）
        if os.path.exists('results/reports/feature_reduction_report.txt'):
            with st.expander("查看详细分析报告"):
                with open('results/reports/feature_reduction_report.txt', 'r', encoding='utf-8') as f:
                    report_content = f.read()
                st.text(report_content)
    else:
        st.warning("特征降维分析结果尚未生成。")

# 单个预测页面
elif page == "单个预测":
    st.markdown('<h2 class="sub-header">单个样本预测</h2>', unsafe_allow_html=True)
    
    # 加载模型
    models = load_models()
    
    if models:
        # 选择模型
        selected_model_name = st.selectbox("选择预测模型", list(models.keys()))
        selected_model = models[selected_model_name]
        
        # 输入特征
        st.subheader("请输入特征值")
        
        # 获取实际训练时使用的特征
        @st.cache_data
        def get_training_features():
            if os.path.exists('data/processed/train_data.csv'):
                train_df = pd.read_csv('data/processed/train_data.csv')
                # 去掉subject_name和group_info列
                feature_cols = [col for col in train_df.columns if col not in ['subject_name', 'group_info']]
                return feature_cols
            else:
                # 如果处理后的数据不存在，使用默认特征
                return ['P', 'FC4', 'FC11', 'PE1', 'PE3']
        
        feature_cols = get_training_features()
        
        # 使用列布局
        col1, col2, col3 = st.columns(3)
        input_values = {}
        
        for i, feature in enumerate(feature_cols):
            col = [col1, col2, col3][i % 3]
            with col:
                input_values[feature] = st.number_input(
                    feature, 
                    value=0.0,
                    format="%.4f",
                    key=f"input_{feature}"
                )
        
        # 预测按钮
        if st.button("进行预测", type="primary"):
            # 准备输入数据
            input_df = pd.DataFrame([input_values])
            
            # 进行预测
            prediction = selected_model.predict(input_df)[0]
            prediction_proba = selected_model.predict_proba(input_df)[0]
            
            # 显示结果
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("预测类别", f"组别 {int(prediction)}")
            
            with col2:
                st.metric("预测概率", f"{prediction_proba[1]:.4f}")
            
            # 概率条形图
            fig_prob = go.Figure(data=[
                go.Bar(x=['组别0', '组别1'], 
                      y=prediction_proba,
                      marker_color=['lightblue', 'lightcoral'])
            ])
            fig_prob.update_layout(title="预测概率分布", yaxis_title="概率")
            st.plotly_chart(fig_prob, use_container_width=True)
            
            # SHAP解释（如果可用）
            try:
                # 创建SHAP解释器
                if selected_model_name in ['RandomForest', 'XGBoost', 'LightGBM']:
                    explainer = shap.TreeExplainer(selected_model)
                    shap_values = explainer.shap_values(input_df)
                    
                    # 如果是二分类，选择正类的SHAP值
                    if isinstance(shap_values, list):
                        shap_values = shap_values[1]
                    
                    # SHAP瀑布图
                    st.subheader("SHAP特征贡献分析")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                                        base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
                                                        data=input_df.iloc[0],
                                                        feature_names=input_df.columns.tolist()), 
                                       max_display=15)
                    st.pyplot(fig)
            except:
                pass  # 静默处理SHAP错误
    
    else:
        st.warning("未找到训练好的模型，请先运行main.py训练模型。")

# 批量预测页面
elif page == "批量预测":
    st.markdown('<h2 class="sub-header">批量样本预测</h2>', unsafe_allow_html=True)
    
    # 加载模型
    models = load_models()
    
    if models:
        # 文件上传
        uploaded_file = st.file_uploader("上传CSV文件", type=['csv'])
        
        if uploaded_file is not None:
            # 读取数据
            df = pd.read_csv(uploaded_file)
            st.write(f"已上传 {len(df)} 个样本")
            
            # 显示数据预览
            st.subheader("数据预览")
            st.dataframe(df.head())
            
            # 选择模型
            selected_model_name = st.selectbox("选择预测模型", list(models.keys()))
            selected_model = models[selected_model_name]
            
            # 预测按钮
            if st.button("开始批量预测", type="primary"):
                try:
                    # 获取训练时使用的特征
                    if os.path.exists('data/processed/train_data.csv'):
                        train_df = pd.read_csv('data/processed/train_data.csv')
                        training_features = [col for col in train_df.columns if col not in ['subject_name', 'group_info']]
                    else:
                        training_features = ['P', 'FC4', 'FC11', 'PE1', 'PE3']
                    
                    # 检查上传的数据是否包含所需特征
                    missing_features = [f for f in training_features if f not in df.columns]
                    if missing_features:
                        st.error(f"上传的数据缺少以下特征: {', '.join(missing_features)}")
                        st.info(f"需要的特征: {', '.join(training_features)}")
                    else:
                        X = df[training_features]
                        
                        # 进行预测
                        predictions = selected_model.predict(X)
                        predictions_proba = selected_model.predict_proba(X)
                        
                        # 添加预测结果到数据框
                        df['predicted_class'] = predictions
                        df['probability_class_0'] = predictions_proba[:, 0]
                        df['probability_class_1'] = predictions_proba[:, 1]
                        
                        # 显示结果
                        st.subheader("预测结果")
                        if 'subject_name' in df.columns:
                            result_cols = ['subject_name', 'predicted_class', 'probability_class_0', 'probability_class_1']
                        else:
                            result_cols = ['predicted_class', 'probability_class_0', 'probability_class_1']
                        st.dataframe(df[result_cols].head(20))
                        
                        # 结果统计
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric("预测为组别0的样本数", sum(predictions == 0))
                        
                        with col2:
                            st.metric("预测为组别1的样本数", sum(predictions == 1))
                        
                        # 提供下载链接
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="下载预测结果",
                            data=csv,
                            file_name="prediction_results.csv",
                            mime="text/csv"
                        )
                        
                        # 概率分布图
                        fig = px.histogram(df, x='probability_class_1', nbins=20,
                                         title='组别1预测概率分布',
                                         labels={'probability_class_1': '预测概率'})
                        st.plotly_chart(fig, use_container_width=True)
                        
                except Exception as e:
                    st.error(f"预测过程中出现错误: {str(e)}")
                    st.info("请确保上传的数据格式正确，包含所需的特征列。")
    else:
        st.warning("未找到训练好的模型，请先运行main.py训练模型。")

# SHAP分析页面
elif page == "SHAP分析":
    st.markdown('<h2 class="sub-header">SHAP可解释性分析</h2>', unsafe_allow_html=True)
    
    # 创建标签页
    tab1, tab2, tab3 = st.tabs(["特征重要性", "特征降维分析", "SHAP图表"])
    
    with tab1:
        # 加载特征重要性数据
        feature_importance = load_feature_importance()
        
        if feature_importance is not None:
            # 平均特征重要性
            st.subheader("平均特征重要性排名")
            
            # 只显示实际的5个特征
            top_features = feature_importance.sort_values('mean_importance', ascending=False)
            
            fig = px.bar(top_features, x='mean_importance', y='feature', 
                        orientation='h', title='特征重要性排名（基于SHAP值）',
                        labels={'mean_importance': '平均重要性', 'feature': '特征'})
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            # 特征重要性热图
            st.subheader("模型间特征重要性对比")
            
            # 准备热图数据
            importance_cols = [col for col in feature_importance.columns 
                             if col.endswith('_importance') and col != 'mean_importance']
            
            if importance_cols:
                # 使用所有特征
                heatmap_data = feature_importance.set_index('feature')[importance_cols]
                heatmap_data.columns = [col.replace('_importance', '') for col in heatmap_data.columns]
                
                fig_heatmap = px.imshow(heatmap_data.T, 
                                      labels=dict(x="特征", y="模型", color="重要性"),
                                      title="特征重要性热图",
                                      color_continuous_scale='Blues')
                fig_heatmap.update_layout(height=400)
                st.plotly_chart(fig_heatmap, use_container_width=True)
        else:
            st.warning("未找到特征重要性数据，请先运行main.py进行SHAP分析。")
    
    with tab2:
        st.subheader("特征降维分析结果")
        
        # 显示特征降维曲线
        if os.path.exists('results/figures/feature_reduction_curves.png'):
            st.image('results/figures/feature_reduction_curves.png')
            
            # 加载特征降维报告
            if os.path.exists('results/reports/feature_reduction_report.txt'):
                with open('results/reports/feature_reduction_report.txt', 'r', encoding='utf-8') as f:
                    report_content = f.read()
                
                # 提取关键信息
                st.text_area("特征降维详细报告", report_content, height=400)
        else:
            st.warning("特征降维分析尚未完成")
        
        # 特征选择建议
        if feature_importance is not None:
            st.subheader("特征分析总结")
            
            col1, col2 = st.columns(2)
            
            top_features = feature_importance.sort_values('mean_importance', ascending=False)
            
            with col1:
                st.info(f"**特征重要性排序:**\n" + 
                       "\n".join([f"{i+1}. {feat}" for i, feat in enumerate(top_features['feature'].tolist())]))
            
            with col2:
                st.success(f"**当前配置:**\n- 使用5个核心特征\n- 已通过相关性分析优化\n- 保持了模型性能和可解释性的平衡")
    
    with tab3:
        st.subheader("SHAP可视化图表")
        
        # 选择模型查看SHAP图
        models = load_models()
        if models:
            selected_model = st.selectbox("选择模型查看SHAP分析", list(models.keys()))
            
            col1, col2 = st.columns(2)
            
            with col1:
                # SHAP条形图
                shap_bar_path = f'results/figures/shap_summary_bar_{selected_model}.png'
                if os.path.exists(shap_bar_path):
                    st.image(shap_bar_path, caption="SHAP特征重要性条形图")
                else:
                    st.warning("SHAP条形图不可用")
            
            with col2:
                # SHAP散点图
                shap_dot_path = f'results/figures/shap_summary_dot_{selected_model}.png'
                if os.path.exists(shap_dot_path):
                    st.image(shap_dot_path, caption="SHAP特征重要性散点图")
                else:
                    st.warning("SHAP散点图不可用")
            
            # SHAP依赖图
            shap_dep_path = f'results/figures/shap_dependence_{selected_model}.png'
            if os.path.exists(shap_dep_path):
                st.image(shap_dep_path, caption="SHAP特征依赖关系图")
            else:
                st.warning("SHAP依赖图不可用")
        else:
            st.warning("未找到训练好的模型")


# 页脚
st.markdown("---")
st.markdown("AKI预测模型系统 v1.0 | 基于机器学习的医疗决策支持系统")