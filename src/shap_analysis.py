# shap_analysis.py
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.inspection import permutation_importance

class SHAPAnalyzer:
    def __init__(self):
        """初始化SHAP分析器"""
        self.explainers = {}
        self.shap_values = {}
        self.feature_importance = {}
        
    def create_explainer(self, model, model_name, X_train):
        """为模型创建SHAP解释器"""
        print(f"\n创建 {model_name} 的SHAP解释器...")
        
        # 根据模型类型选择合适的解释器
        if model_name in ['RandomForest', 'ExtraTree', 'DecisionTree']:
            explainer = shap.TreeExplainer(model)
        elif model_name in ['XGBoost', 'LightGBM', 'GBM']:
            explainer = shap.TreeExplainer(model)
        elif model_name == 'LogisticRegression':
            explainer = shap.LinearExplainer(model, X_train)
        else:
            # 对于其他模型使用KernelExplainer
            # 使用小样本加速计算
            background = shap.sample(X_train, 100)
            explainer = shap.KernelExplainer(model.predict_proba, background)
        
        self.explainers[model_name] = explainer
        return explainer
    
    def calculate_shap_values(self, model_name, X_test):
        """计算SHAP值"""
        print(f"计算 {model_name} 的SHAP值...")
        explainer = self.explainers[model_name]
        
        # 对于KernelExplainer，使用较小的样本
        if isinstance(explainer, shap.KernelExplainer):
            X_sample = X_test.iloc[:50] if len(X_test) > 50 else X_test
            shap_values = explainer.shap_values(X_sample)
            # 如果是二分类，选择正类的SHAP值
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            shap_values = explainer.shap_values(X_test)
            # 如果是二分类，选择正类的SHAP值
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        
        self.shap_values[model_name] = shap_values
        
        # 计算特征重要性（基于SHAP值的绝对值均值）
        if len(shap_values.shape) > 2:
            # 如果是3D数组，取最后一个维度（正类）
            feature_importance = np.abs(shap_values[:, :, -1]).mean(axis=0)
        else:
            # 如果是2D数组
            feature_importance = np.abs(shap_values).mean(axis=0)
        
        self.feature_importance[model_name] = pd.DataFrame({
            'feature': X_test.columns,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        return shap_values
    
    def plot_shap_summary_bar(self, model_name, X_test, top_n=20):
        """绘制SHAP特征重要性条形图"""
        shap_values = self.shap_values[model_name]
        
        plt.figure(figsize=(10, 8))
        
        # 如果使用了KernelExplainer，需要调整X_test的大小
        if isinstance(self.explainers[model_name], shap.KernelExplainer):
            X_test_plot = X_test.iloc[:len(shap_values)]
        else:
            X_test_plot = X_test
        
        shap.summary_plot(shap_values, X_test_plot, plot_type="bar", 
                         max_display=top_n, show=False)
        
        plt.title(f'{model_name} - SHAP Feature Importance', fontsize=14)
        plt.tight_layout()
        
        save_path = f'results/figures/shap_summary_bar_{model_name}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP特征重要性条形图已保存到 {save_path}")
    
    def plot_shap_summary_dot(self, model_name, X_test, top_n=20):
        """绘制SHAP特征重要性散点图"""
        shap_values = self.shap_values[model_name]
        
        plt.figure(figsize=(10, 8))
        
        # 如果使用了KernelExplainer，需要调整X_test的大小
        if isinstance(self.explainers[model_name], shap.KernelExplainer):
            X_test_plot = X_test.iloc[:len(shap_values)]
        else:
            X_test_plot = X_test
        
        shap.summary_plot(shap_values, X_test_plot, max_display=top_n, show=False)
        
        plt.title(f'{model_name} - SHAP Summary Plot', fontsize=14)
        plt.tight_layout()
        
        save_path = f'results/figures/shap_summary_dot_{model_name}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP特征重要性散点图已保存到 {save_path}")
    
    def plot_shap_dependence(self, model_name, X_test, top_features=6):
        """绘制SHAP依赖图"""
        shap_values = self.shap_values[model_name]
        feature_importance = self.feature_importance[model_name]
        
        # 选择最重要的特征
        top_feat_names = feature_importance.head(top_features)['feature'].tolist()
        
        # 创建子图
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        # 如果使用了KernelExplainer，需要调整X_test的大小
        if isinstance(self.explainers[model_name], shap.KernelExplainer):
            X_test_plot = X_test.iloc[:len(shap_values)]
        else:
            X_test_plot = X_test
        
        for idx, feature in enumerate(top_feat_names):
            if idx < len(axes):
                ax = axes[idx]
                feature_idx = list(X_test.columns).index(feature)
                
                # 绘制依赖图
                try:
                    shap.dependence_plot(feature_idx, shap_values, X_test_plot,
                                       interaction_index=None, ax=ax, show=False)
                except Exception as e:
                    print(f"跳过 {feature} 的依赖图绘制: {e}")
                    ax.text(0.5, 0.5, f'{feature}\n(绘制失败)', 
                           ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{feature}', fontsize=12)
        
        # 隐藏多余的子图
        for idx in range(len(top_feat_names), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(f'{model_name} - SHAP Dependence Plots', fontsize=14)
        plt.tight_layout()
        
        save_path = f'results/figures/shap_dependence_{model_name}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP依赖图已保存到 {save_path}")
    
    def analyze_model(self, model, model_name, X_train, X_test):
        """对单个模型进行完整的SHAP分析"""
        # 创建解释器
        self.create_explainer(model, model_name, X_train)
        
        # 计算SHAP值
        self.calculate_shap_values(model_name, X_test)
        
        # 绘制各种图表
        self.plot_shap_summary_bar(model_name, X_test)
        self.plot_shap_summary_dot(model_name, X_test)
        # 暂时跳过依赖图绘制以避免错误
        # self.plot_shap_dependence(model_name, X_test)
        
        return self.feature_importance[model_name]
    
    def feature_reduction_analysis(self, models, X_train, X_test, y_train, y_test, feature_nums=None):
        """基于SHAP值进行特征降维分析"""
        from sklearn.metrics import roc_auc_score
        
        if feature_nums is None:
            # 从3到全部特征数，确保包含所有可能的特征数量
            max_features = X_train.shape[1]
            feature_nums = list(range(3, min(max_features + 1, 34)))  # 3到33个特征
        
        reduction_results = {}
        
        for model_name, model in models.items():
            print(f"\n分析 {model_name} 的特征降维效果...")
            
            # 获取特征重要性
            if model_name not in self.feature_importance:
                self.analyze_model(model, model_name, X_train, X_test)
            
            feature_importance = self.feature_importance[model_name]
            
            # 测试不同特征数量的效果
            auc_scores = []
            feature_sets = []
            
            for n_features in feature_nums:
                if n_features > len(feature_importance):
                    n_features = len(feature_importance)
                
                # 选择前n个最重要的特征
                top_features = feature_importance.head(n_features)['feature'].tolist()
                feature_sets.append(top_features)
                
                # 使用选定的特征重新训练模型
                X_train_reduced = X_train[top_features]
                X_test_reduced = X_test[top_features]
                
                # 重新训练模型
                model_copy = model.__class__(**model.get_params())
                model_copy.fit(X_train_reduced, y_train)
                
                # 评估性能
                y_prob = model_copy.predict_proba(X_test_reduced)[:, 1]
                auc = roc_auc_score(y_test, y_prob)
                auc_scores.append(auc)
                
                print(f"  特征数: {n_features}, AUC: {auc:.4f}, 特征: {', '.join(top_features[:5])}...")
            
            reduction_results[model_name] = {
                'feature_nums': feature_nums[:len(auc_scores)],
                'auc_scores': auc_scores,
                'feature_sets': feature_sets,
                'optimal_idx': self.find_optimal_features(auc_scores)
            }
        
        # 绘制特征数量vs性能曲线
        self.plot_feature_reduction_curves(reduction_results)
        
        # 保存详细结果
        self.save_reduction_results(reduction_results)
        
        return reduction_results
    
    def find_optimal_features(self, auc_scores):
        """找到最优特征数（直接选择AUC最大值对应的特征数目）"""
        # 直接返回AUC最大值对应的索引
        return np.argmax(auc_scores)
    
    def save_reduction_results(self, reduction_results):
        """保存特征降维详细结果"""
        os.makedirs('results/reports', exist_ok=True)
        
        # 创建详细报告
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("特征降维分析报告")
        report_lines.append("="*80)
        
        for model_name, results in reduction_results.items():
            report_lines.append(f"\n模型: {model_name}")
            report_lines.append("-"*50)
            
            optimal_idx = results['optimal_idx']
            optimal_features = results['feature_nums'][optimal_idx]
            optimal_auc = results['auc_scores'][optimal_idx]
            
            report_lines.append(f"最优特征数: {optimal_features}")
            report_lines.append(f"对应AUC: {optimal_auc:.4f}")
            report_lines.append(f"最优特征集: {', '.join(results['feature_sets'][optimal_idx])}")
            
            # 添加所有测试结果
            report_lines.append("\n详细结果:")
            for i, (n_feat, auc) in enumerate(zip(results['feature_nums'], results['auc_scores'])):
                marker = " <-- 最优" if i == optimal_idx else ""
                report_lines.append(f"  {n_feat}个特征: AUC = {auc:.4f}{marker}")
        
        # 保存报告
        with open('results/reports/feature_reduction_report.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print("\n特征降维报告已保存到 results/reports/feature_reduction_report.txt")
    
    def plot_feature_reduction_curves(self, reduction_results):
        """绘制特征数量vs AUC曲线"""
        plt.figure(figsize=(12, 8))
        
        for model_name, results in reduction_results.items():
            plt.plot(results['feature_nums'], results['auc_scores'], 
                    marker='o', label=model_name, linewidth=2)
        
        plt.xlabel('Number of Features', fontsize=12)
        plt.ylabel('AUC Score', fontsize=12)
        plt.title('Feature Reduction Analysis - AUC vs Number of Features', fontsize=14)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = 'results/figures/feature_reduction_curves.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n特征降维曲线已保存到 {save_path}")
    
    def save_feature_importance(self):
        """保存所有模型的特征重要性"""
        os.makedirs('results/reports', exist_ok=True)
        
        # 合并所有模型的特征重要性
        all_importance = pd.DataFrame()
        
        for model_name, importance_df in self.feature_importance.items():
            importance_df = importance_df.copy()
            importance_df.columns = ['feature', f'{model_name}_importance']
            
            if all_importance.empty:
                all_importance = importance_df
            else:
                all_importance = all_importance.merge(importance_df, on='feature', how='outer')
        
        # 填充缺失值
        all_importance = all_importance.fillna(0)
        
        # 计算平均重要性
        importance_cols = [col for col in all_importance.columns if col != 'feature']
        all_importance['mean_importance'] = all_importance[importance_cols].mean(axis=1)
        
        # 按平均重要性排序
        all_importance = all_importance.sort_values('mean_importance', ascending=False)
        
        # 保存
        all_importance.to_csv('results/reports/feature_importance_all_models.csv', index=False)
        print("\n特征重要性汇总已保存到 results/reports/feature_importance_all_models.csv")