# visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class Visualizer:
    def __init__(self):
        """初始化可视化器"""
        self.fig_dir = 'results/figures'
        os.makedirs(self.fig_dir, exist_ok=True)
        
    def plot_cross_validation_boxplot(self, models, X_train, y_train, cv_folds=5):
        """绘制交叉验证结果箱线图"""
        cv_results = {}
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        print("\n计算交叉验证分数...")
        for model_name, model in models.items():
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            cv_results[model_name] = scores
            print(f"{model_name}: {scores.mean():.4f} (+/- {scores.std():.4f})")
        
        # 创建箱线图
        plt.figure(figsize=(12, 8))
        
        # 准备数据
        data_to_plot = []
        labels = []
        for model_name, scores in cv_results.items():
            data_to_plot.append(scores)
            labels.append(model_name)
        
        # 按平均分数排序
        sorted_indices = sorted(range(len(data_to_plot)), 
                              key=lambda i: np.mean(data_to_plot[i]), 
                              reverse=True)
        data_to_plot = [data_to_plot[i] for i in sorted_indices]
        labels = [labels[i] for i in sorted_indices]
        
        # 绘制箱线图
        bp = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)
        
        # 设置颜色
        colors = plt.cm.Set3(np.linspace(0, 1, len(bp['boxes'])))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('AUC Score', fontsize=12)
        plt.title(f'{cv_folds}-Fold Cross-Validation Results', fontsize=14)
        plt.grid(True, alpha=0.3, axis='y')
        
        # 添加平均值线
        means = [np.mean(data) for data in data_to_plot]
        plt.plot(range(1, len(means) + 1), means, 'ro--', linewidth=2, markersize=8, label='Mean')
        plt.legend()
        
        plt.tight_layout()
        save_path = os.path.join(self.fig_dir, 'cross_validation_boxplot.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n交叉验证箱线图已保存到 {save_path}")
        
        return cv_results
    
    def plot_calibration_curves(self, evaluation_results, y_test):
        """绘制校准曲线"""
        from sklearn.calibration import calibration_curve
        
        plt.figure(figsize=(10, 8))
        
        # 选择前5个最好的模型
        sorted_models = sorted(evaluation_results.items(), 
                             key=lambda x: x[1]['metrics']['AUC'], 
                             reverse=True)[:5]
        
        for model_name, results in sorted_models:
            y_prob = results['y_prob'][:, 1]
            
            # 计算校准曲线
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_test, y_prob, n_bins=10, strategy='uniform'
            )
            
            # 绘制校准曲线
            plt.plot(mean_predicted_value, fraction_of_positives, 
                    marker='o', linewidth=2, label=model_name)
        
        # 绘制完美校准线
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        
        plt.xlabel('Mean Predicted Probability', fontsize=12)
        plt.ylabel('Fraction of Positives', fontsize=12)
        plt.title('Calibration Curves - Top 5 Models', fontsize=14)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.fig_dir, 'calibration_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"校准曲线已保存到 {save_path}")
    
    def plot_precision_recall_curves(self, evaluation_results):
        """绘制PR曲线"""
        plt.figure(figsize=(10, 8))
        
        # 按AUC排序
        sorted_models = sorted(evaluation_results.items(), 
                             key=lambda x: x[1]['metrics']['AUC'], 
                             reverse=True)
        
        for model_name, results in sorted_models:
            pr_curve = results['pr_curve']
            plt.plot(pr_curve['recall'], pr_curve['precision'], 
                    label=f'{model_name} (F1={results["metrics"]["F1"]:.3f})', 
                    linewidth=2)
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves - All Models', fontsize=14)
        plt.legend(loc='lower left', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1.05])
        
        plt.tight_layout()
        save_path = os.path.join(self.fig_dir, 'precision_recall_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"PR曲线已保存到 {save_path}")
    
    def create_interactive_dashboard(self, evaluation_results, feature_importance_all):
        """创建交互式仪表板"""
        # 准备数据
        metrics_data = []
        for model_name, results in evaluation_results.items():
            metrics = results['metrics']
            metrics_data.append({
                'Model': model_name,
                'AUC': metrics['AUC'],
                'Accuracy': metrics['Accuracy'],
                'Sensitivity': metrics['Sensitivity'],
                'Specificity': metrics['Specificity'],
                'F1': metrics['F1']
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Model Performance Comparison', 'Feature Importance Heatmap',
                          'AUC Score Distribution', 'Performance Metrics Radar'),
            specs=[[{'type': 'bar'}, {'type': 'heatmap'}],
                   [{'type': 'box'}, {'type': 'polar'}]]
        )
        
        # 1. 性能对比条形图
        fig.add_trace(
            go.Bar(x=metrics_df['Model'], y=metrics_df['AUC'], name='AUC',
                  marker_color='lightblue'),
            row=1, col=1
        )
        
        # 2. 特征重要性热图（如果有数据）
        if not feature_importance_all.empty:
            # 选择前10个特征和前5个模型
            top_features = feature_importance_all.head(10)['feature'].tolist()
            model_cols = [col for col in feature_importance_all.columns 
                         if col.endswith('_importance') and col != 'mean_importance'][:5]
            
            heatmap_data = feature_importance_all[feature_importance_all['feature'].isin(top_features)][['feature'] + model_cols]
            heatmap_data = heatmap_data.set_index('feature')
            
            fig.add_trace(
                go.Heatmap(
                    z=heatmap_data.values,
                    x=[col.replace('_importance', '') for col in heatmap_data.columns],
                    y=heatmap_data.index,
                    colorscale='Blues'
                ),
                row=1, col=2
            )
        
        # 3. AUC分数箱线图
        fig.add_trace(
            go.Box(y=metrics_df['AUC'], name='AUC Distribution',
                  boxpoints='all', jitter=0.3, pointpos=-1.8),
            row=2, col=1
        )
        
        # 4. 雷达图（选择前3个模型）
        top_3_models = metrics_df.nlargest(3, 'AUC')
        categories = ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'F1']
        
        for _, model_data in top_3_models.iterrows():
            values = [model_data[cat] for cat in categories]
            values += values[:1]  # 闭合雷达图
            
            fig.add_trace(
                go.Scatterpolar(
                    r=values,
                    theta=categories + [categories[0]],
                    fill='toself',
                    name=model_data['Model']
                ),
                row=2, col=2
            )
        
        # 更新布局
        fig.update_layout(
            title_text="Model Performance Dashboard",
            showlegend=True,
            height=800,
            width=1200
        )
        
        # 保存交互式图表
        save_path = os.path.join(self.fig_dir, 'interactive_dashboard.html')
        fig.write_html(save_path)
        print(f"\n交互式仪表板已保存到 {save_path}")
        
        return fig
    
    def plot_feature_correlation_network(self, correlation_matrix, threshold=0.5):
        """绘制特征相关性网络图"""
        import networkx as nx
        
        # 创建网络
        G = nx.Graph()
        
        # 添加节点和边
        features = correlation_matrix.columns
        for i in range(len(features)):
            for j in range(i+1, len(features)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > threshold:
                    G.add_edge(features[i], features[j], weight=abs(corr_value))
        
        # 绘制网络图
        plt.figure(figsize=(15, 12))
        
        # 计算布局
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_size=1000, node_color='lightblue', alpha=0.8)
        
        # 绘制边
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5)
        
        # 添加标签
        nx.draw_networkx_labels(G, pos, font_size=10)
        
        plt.title(f'Feature Correlation Network (|correlation| > {threshold})', fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        
        save_path = os.path.join(self.fig_dir, 'feature_correlation_network.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"特征相关性网络图已保存到 {save_path}")
    
    def plot_feature_importance_comparison(self, feature_importance_all, top_n=15):
        """绘制多模型特征重要性对比图"""
        # 选择平均重要性最高的特征
        top_features = feature_importance_all.nlargest(top_n, 'mean_importance')
        
        # 准备数据
        model_cols = [col for col in top_features.columns 
                     if col.endswith('_importance') and col != 'mean_importance']
        
        # 创建热图数据
        heatmap_data = top_features.set_index('feature')[model_cols]
        heatmap_data.columns = [col.replace('_importance', '') for col in heatmap_data.columns]
        
        # 绘制热图
        plt.figure(figsize=(12, 8))
        sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', 
                   cbar_kws={'label': '特征重要性'})
        plt.title(f'Top {top_n} 特征在不同模型中的重要性对比', fontsize=14)
        plt.xlabel('模型', fontsize=12)
        plt.ylabel('特征', fontsize=12)
        plt.tight_layout()
        
        save_path = os.path.join(self.fig_dir, 'feature_importance_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"特征重要性对比图已保存到 {save_path}")
    
    def plot_performance_bar_chart(self, evaluation_results):
        """绘制模型性能条形图对比"""
        # 准备数据
        metrics_data = []
        for model_name, results in evaluation_results.items():
            metrics = results['metrics']
            metrics_data.append({
                'Model': model_name,
                'AUC': metrics['AUC'],
                'Sensitivity': metrics['Sensitivity'],
                'Specificity': metrics['Specificity'],
                'Accuracy': metrics['Accuracy']
            })
        
        df = pd.DataFrame(metrics_data)
        df = df.sort_values('AUC', ascending=False)
        
        # 绘制分组条形图
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(df))
        width = 0.2
        
        bars1 = ax.bar(x - 1.5*width, df['AUC'], width, label='AUC', color='skyblue')
        bars2 = ax.bar(x - 0.5*width, df['Sensitivity'], width, label='Sensitivity', color='lightgreen')
        bars3 = ax.bar(x + 0.5*width, df['Specificity'], width, label='Specificity', color='lightcoral')
        bars4 = ax.bar(x + 1.5*width, df['Accuracy'], width, label='Accuracy', color='gold')
        
        # 添加数值标签
        for bars in [bars1, bars2, bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=8)
        
        ax.set_xlabel('模型', fontsize=12)
        ax.set_ylabel('分数', fontsize=12)
        ax.set_title('模型性能指标对比', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(df['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.fig_dir, 'performance_bar_chart.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"性能条形图已保存到 {save_path}")
    
    def create_comprehensive_report_plots(self, evaluation_results, cv_results, feature_importance_all):
        """创建综合报告所需的所有图表"""
        print("\n生成综合分析图表...")
        
        # 1. 性能条形图
        self.plot_performance_bar_chart(evaluation_results)
        
        # 2. 特征重要性对比
        if not feature_importance_all.empty:
            self.plot_feature_importance_comparison(feature_importance_all)
        
        # 3. 创建模型性能排名图
        self.plot_model_ranking(evaluation_results)
        
        print("所有图表生成完成！")
    
    def plot_model_ranking(self, evaluation_results):
        """绘制模型综合排名图"""
        # 计算综合得分
        ranking_data = []
        for model_name, results in evaluation_results.items():
            metrics = results['metrics']
            # 综合得分 = 0.4*AUC + 0.2*Sensitivity + 0.2*Specificity + 0.2*F1
            composite_score = (0.4 * metrics['AUC'] + 
                             0.2 * metrics['Sensitivity'] + 
                             0.2 * metrics['Specificity'] + 
                             0.2 * metrics['F1'])
            
            ranking_data.append({
                'Model': model_name,
                'Composite Score': composite_score,
                'AUC': metrics['AUC']
            })
        
        df = pd.DataFrame(ranking_data).sort_values('Composite Score', ascending=True)
        
        # 绘制水平条形图
        plt.figure(figsize=(10, 8))
        
        colors = plt.cm.RdYlGn(df['AUC'] / df['AUC'].max())
        bars = plt.barh(df['Model'], df['Composite Score'], color=colors)
        
        # 添加数值标签
        for i, (score, auc) in enumerate(zip(df['Composite Score'], df['AUC'])):
            plt.text(score + 0.01, i, f'{score:.3f} (AUC:{auc:.3f})', 
                    va='center', fontsize=10)
        
        plt.xlabel('综合得分', fontsize=12)
        plt.title('模型综合性能排名', fontsize=14)
        plt.xlim(0, 1.1)
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        save_path = os.path.join(self.fig_dir, 'model_ranking.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"模型排名图已保存到 {save_path}")
    
    def create_model_comparison_report(self, evaluation_results, cv_results):
        """创建模型对比报告"""
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("模型性能综合对比报告")
        report_lines.append("="*80)
        report_lines.append("")
        
        # 按AUC排序
        sorted_models = sorted(evaluation_results.items(), 
                             key=lambda x: x[1]['metrics']['AUC'], 
                             reverse=True)
        
        # 创建表格数据
        table_data = []
        for rank, (model_name, results) in enumerate(sorted_models, 1):
            metrics = results['metrics']
            cv_mean = np.mean(cv_results.get(model_name, [0]))
            cv_std = np.std(cv_results.get(model_name, [0]))
            
            table_data.append({
                'Rank': rank,
                'Model': model_name,
                'Test AUC': f"{metrics['AUC']:.4f}",
                'CV AUC': f"{cv_mean:.4f} ± {cv_std:.4f}",
                'Accuracy': f"{metrics['Accuracy']:.4f}",
                'Sensitivity': f"{metrics['Sensitivity']:.4f}",
                'Specificity': f"{metrics['Specificity']:.4f}",
                'F1 Score': f"{metrics['F1']:.4f}"
            })
        
        # 转换为DataFrame
        comparison_df = pd.DataFrame(table_data)
        
        # 添加到报告
        report_lines.append("模型性能排名:")
        report_lines.append(comparison_df.to_string(index=False))
        report_lines.append("")
        
        # 最佳模型总结
        best_model = sorted_models[0]
        report_lines.append("\n最佳模型总结:")
        report_lines.append("-"*50)
        report_lines.append(f"模型名称: {best_model[0]}")
        report_lines.append(f"测试集AUC: {best_model[1]['metrics']['AUC']:.4f}")
        report_lines.append(f"准确率: {best_model[1]['metrics']['Accuracy']:.4f}")
        report_lines.append(f"敏感性: {best_model[1]['metrics']['Sensitivity']:.4f}")
        report_lines.append(f"特异性: {best_model[1]['metrics']['Specificity']:.4f}")
        
        # 如果有Youden指数信息，也添加到报告
        if 'optimal_threshold' in best_model[1]:
            opt = best_model[1]['optimal_threshold']
            report_lines.append(f"\n最优阈值分析 (Youden):")
            report_lines.append(f"最优阈值: {opt['threshold']:.3f}")
            report_lines.append(f"Youden指数: {opt['youden_index']:.3f}")
            report_lines.append(f"该阈值下的敏感性: {opt['sensitivity']:.4f}")
            report_lines.append(f"该阈值下的特异性: {opt['specificity']:.4f}")
        
        # 保存报告
        report_path = os.path.join('results/reports', 'model_comparison_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print(f"\n模型对比报告已保存到 {report_path}")
        
        # 同时保存Excel版本
        comparison_df.to_excel('results/reports/model_comparison_table.xlsx', index=False)
        print("Excel版本已保存到 results/reports/model_comparison_table.xlsx")