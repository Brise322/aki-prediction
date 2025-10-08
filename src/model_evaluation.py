# model_evaluation.py
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, 
                           recall_score, f1_score, confusion_matrix, 
                           roc_curve, precision_recall_curve, auc)
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self):
        """初始化模型评估器"""
        self.evaluation_results = {}
        
    def delong_test(self, y_true, y_score1, y_score2):
        """
        DeLong检验：比较两个AUC的差异是否显著
        参考：DeLong et al. (1988)
        """
        n = len(y_true)
        
        # 计算AUC
        auc1 = roc_auc_score(y_true, y_score1)
        auc2 = roc_auc_score(y_true, y_score2)
        
        # DeLong方法计算方差和协方差
        def compute_midrank(x):
            """计算中秩"""
            n = len(x)
            if n == 0:
                return []
            
            order = np.argsort(x)
            ranks = np.empty(n)
            
            i = 0
            while i < n:
                j = i
                while j < n - 1 and x[order[j]] == x[order[j + 1]]:
                    j += 1
                
                for k in range(i, j + 1):
                    ranks[order[k]] = (i + j + 2) / 2.0
                
                i = j + 1
                
            return ranks
        
        # 计算Mann-Whitney U统计量
        pos_idx = y_true == 1
        neg_idx = y_true == 0
        
        n_pos = np.sum(pos_idx)
        n_neg = np.sum(neg_idx)
        
        # V10和V01矩阵
        V10_1 = np.zeros(n_pos)
        V01_1 = np.zeros(n_neg)
        V10_2 = np.zeros(n_pos)
        V01_2 = np.zeros(n_neg)
        
        # 计算V矩阵
        for i, pos_score_1 in enumerate(y_score1[pos_idx]):
            V10_1[i] = np.sum(pos_score_1 > y_score1[neg_idx]) / n_neg
            
        for i, neg_score_1 in enumerate(y_score1[neg_idx]):
            V01_1[i] = np.sum(neg_score_1 < y_score1[pos_idx]) / n_pos
            
        for i, pos_score_2 in enumerate(y_score2[pos_idx]):
            V10_2[i] = np.sum(pos_score_2 > y_score2[neg_idx]) / n_neg
            
        for i, neg_score_2 in enumerate(y_score2[neg_idx]):
            V01_2[i] = np.sum(neg_score_2 < y_score2[pos_idx]) / n_pos
        
        # 计算S矩阵
        S10 = np.cov(V10_1, V10_2)
        S01 = np.cov(V01_1, V01_2)
        
        # 计算方差
        var = (S10[0, 0] / n_pos + S01[0, 0] / n_neg - 2 * S10[0, 1] / n_pos - 2 * S01[0, 1] / n_neg + 
               S10[1, 1] / n_pos + S01[1, 1] / n_neg)
        
        # 计算z统计量
        z = (auc1 - auc2) / np.sqrt(var) if var > 0 else 0
        
        # 计算p值（双侧检验）
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        
        return {
            'auc1': auc1,
            'auc2': auc2,
            'auc_diff': auc1 - auc2,
            'z_statistic': z,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
    
    def calculate_youden_index(self, y_true, y_prob):
        """计算Youden指数并找到最优阈值"""
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        
        # Youden指数 = 敏感性 + 特异性 - 1 = TPR - FPR
        youden_index = tpr - fpr
        
        # 找到最大Youden指数对应的阈值
        optimal_idx = np.argmax(youden_index)
        optimal_threshold = thresholds[optimal_idx]
        optimal_youden = youden_index[optimal_idx]
        
        # 计算该阈值下的性能指标
        y_pred_optimal = (y_prob >= optimal_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_optimal).ravel()
        
        optimal_metrics = {
            'threshold': optimal_threshold,
            'youden_index': optimal_youden,
            'sensitivity': tp / (tp + fn),
            'specificity': tn / (tn + fp),
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'npv': tn / (tn + fn) if (tn + fn) > 0 else 0
        }
        
        return optimal_metrics, fpr, tpr, thresholds
    
    def calculate_metrics(self, y_true, y_pred, y_prob, use_youden=False):
        """计算所有评估指标"""
        # 如果使用Youden指数优化阈值
        if use_youden:
            optimal_metrics, _, _, _ = self.calculate_youden_index(y_true, y_prob[:, 1])
            optimal_threshold = optimal_metrics['threshold']
            y_pred = (y_prob[:, 1] >= optimal_threshold).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics = {
            'AUC': roc_auc_score(y_true, y_prob[:, 1]),
            'Accuracy': accuracy_score(y_true, y_pred),
            'Sensitivity': recall_score(y_true, y_pred),  # TPR
            'Specificity': tn / (tn + fp),  # TNR
            'PPV': precision_score(y_true, y_pred),  # Positive Predictive Value
            'NPV': tn / (tn + fn) if (tn + fn) > 0 else 0,  # Negative Predictive Value
            'F1': f1_score(y_true, y_pred),
            'TP': tp,
            'TN': tn,
            'FP': fp,
            'FN': fn
        }
        
        if use_youden:
            metrics['optimal_threshold'] = optimal_threshold
            metrics['youden_index'] = optimal_metrics['youden_index']
        
        return metrics
    
    def evaluate_single_model(self, model, model_name, X_test, y_test):
        """评估单个模型"""
        # 预测
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        
        # 计算指标
        metrics = self.calculate_metrics(y_test, y_pred, y_prob)
        
        # 计算ROC曲线
        fpr, tpr, thresholds = roc_curve(y_test, y_prob[:, 1])
        
        # 计算PR曲线
        precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob[:, 1])
        
        # 保存结果
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'roc_curve': {'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds},
            'pr_curve': {'precision': precision, 'recall': recall, 'thresholds': pr_thresholds},
            'y_pred': y_pred,
            'y_prob': y_prob
        }
        
        return metrics
    
    def evaluate_all_models(self, models, X_test, y_test, use_youden=True, ensemble_model=None):
        """评估所有模型（包括集成模型）"""
        print("\n开始评估所有模型...")
        print("="*80)
        
        # 评估单个模型
        for model_name, model in models.items():
            print(f"\n评估 {model_name}...")
            metrics = self.evaluate_single_model(model, model_name, X_test, y_test)
            
            # 如果使用Youden指数，重新计算最优阈值下的指标
            if use_youden:
                y_prob = model.predict_proba(X_test)
                optimal_metrics, _, _, _ = self.calculate_youden_index(y_test, y_prob[:, 1])
                
                print(f"最优阈值 (Youden): {optimal_metrics['threshold']:.3f}")
                print(f"Youden指数: {optimal_metrics['youden_index']:.3f}")
                
                # 更新评估结果中的最优阈值信息
                self.evaluation_results[model_name]['optimal_threshold'] = optimal_metrics
            
            # 打印主要指标
            print(f"AUC: {metrics['AUC']:.4f}")
            print(f"Accuracy: {metrics['Accuracy']:.4f}")
            print(f"Sensitivity: {metrics['Sensitivity']:.4f}")
            print(f"Specificity: {metrics['Specificity']:.4f}")
            print(f"F1 Score: {metrics['F1']:.4f}")
        
        # 评估集成模型
        if ensemble_model is not None:
            print(f"\n评估集成模型...")
            metrics = self.evaluate_single_model(ensemble_model, 'Ensemble', X_test, y_test)
            
            # 如果使用Youden指数，重新计算最优阈值下的指标
            if use_youden:
                y_prob = ensemble_model.predict_proba(X_test)
                optimal_metrics, _, _, _ = self.calculate_youden_index(y_test, y_prob[:, 1])
                
                print(f"最优阈值 (Youden): {optimal_metrics['threshold']:.3f}")
                print(f"Youden指数: {optimal_metrics['youden_index']:.3f}")
                
                # 更新评估结果中的最优阈值信息
                self.evaluation_results['Ensemble']['optimal_threshold'] = optimal_metrics
            
            # 打印主要指标
            print(f"AUC: {metrics['AUC']:.4f}")
            print(f"Accuracy: {metrics['Accuracy']:.4f}")
            print(f"Sensitivity: {metrics['Sensitivity']:.4f}")
            print(f"Specificity: {metrics['Specificity']:.4f}")
            print(f"F1 Score: {metrics['F1']:.4f}")
        
        # 生成性能对比表
        self.generate_performance_table()
        
        # 绘制ROC曲线对比图
        self.plot_roc_curves()
        
        # 绘制性能雷达图
        self.plot_performance_radar()
        
        # 进行DeLong检验
        print("\n进行DeLong检验...")
        all_models = models.copy()
        if ensemble_model is not None:
            all_models['Ensemble'] = ensemble_model
        self.perform_delong_tests(all_models, X_test, y_test)
        
        # 绘制决策曲线
        print("\n绘制决策曲线...")
        y_prob_dict = {}
        for model_name, results in self.evaluation_results.items():
            y_prob_dict[model_name] = results['y_prob'][:, 1]
        self.plot_decision_curves(y_test, y_prob_dict)
        
        # 绘制混淆矩阵
        self.plot_confusion_matrices()
        
        return self.evaluation_results
    
    def generate_performance_table(self):
        """生成模型性能对比表"""
        # 创建性能表
        performance_data = []
        for model_name, results in self.evaluation_results.items():
            metrics = results['metrics']
            performance_data.append({
                'Model': model_name,
                'AUC': f"{metrics['AUC']:.4f}",
                'Accuracy': f"{metrics['Accuracy']:.4f}",
                'Sensitivity': f"{metrics['Sensitivity']:.4f}",
                'Specificity': f"{metrics['Specificity']:.4f}",
                'PPV': f"{metrics['PPV']:.4f}",
                'NPV': f"{metrics['NPV']:.4f}",
                'F1': f"{metrics['F1']:.4f}"
            })
        
        # 转换为DataFrame并按AUC排序
        performance_df = pd.DataFrame(performance_data)
        performance_df['AUC_value'] = performance_df['AUC'].astype(float)
        performance_df = performance_df.sort_values('AUC_value', ascending=False)
        performance_df = performance_df.drop('AUC_value', axis=1)
        
        # 保存表格
        os.makedirs('results/reports', exist_ok=True)
        performance_df.to_csv('results/reports/model_performance_comparison.csv', index=False)
        
        # 打印表格
        print("\n\n模型性能对比表:")
        print("="*100)
        print(performance_df.to_string(index=False))
        
        return performance_df
    
    def plot_roc_curves(self):
        """绘制所有模型的ROC曲线对比图"""
        plt.figure(figsize=(10, 8))
        
        # 按AUC排序
        sorted_models = sorted(self.evaluation_results.items(), 
                             key=lambda x: x[1]['metrics']['AUC'], 
                             reverse=True)
        
        # 绘制每个模型的ROC曲线
        for model_name, results in sorted_models:
            roc = results['roc_curve']
            auc = results['metrics']['AUC']
            plt.plot(roc['fpr'], roc['tpr'], 
                    label=f'{model_name} (AUC = {auc:.4f})', 
                    linewidth=2)
        
        # 绘制对角线
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves Comparison - All Models', fontsize=14)
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/figures/roc_curves_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\nROC曲线对比图已保存到 results/figures/roc_curves_comparison.png")
    
    def plot_performance_radar(self):
        """绘制模型性能雷达图"""
        # 选择前5个表现最好的模型
        sorted_models = sorted(self.evaluation_results.items(), 
                             key=lambda x: x[1]['metrics']['AUC'], 
                             reverse=True)[:5]
        
        # 准备数据
        categories = ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'F1']
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='polar')
        
        # 设置角度
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        # 绘制每个模型
        for model_name, results in sorted_models:
            metrics = results['metrics']
            values = [metrics[cat] for cat in categories]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name)
            ax.fill(angles, values, alpha=0.25)
        
        # 设置标签
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        plt.title('Top 5 Models Performance Radar Chart', size=14, weight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig('results/figures/performance_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("性能雷达图已保存到 results/figures/performance_radar_chart.png")
    
    def decision_curve_analysis(self, y_true, y_prob_dict, thresholds=None):
        """
        决策曲线分析（Decision Curve Analysis, DCA）
        评估模型的临床实用性
        """
        if thresholds is None:
            thresholds = np.linspace(0.01, 0.99, 100)
        
        # 计算患病率
        prevalence = np.mean(y_true)
        
        # 存储每个模型的净收益
        net_benefits = {}
        
        # 计算"治疗所有人"的净收益
        net_benefits['Treat All'] = []
        for threshold in thresholds:
            nb = prevalence - (1 - prevalence) * (threshold / (1 - threshold))
            net_benefits['Treat All'].append(nb)
        
        # 计算"不治疗任何人"的净收益（始终为0）
        net_benefits['Treat None'] = [0] * len(thresholds)
        
        # 计算每个模型的净收益
        for model_name, y_prob in y_prob_dict.items():
            net_benefits[model_name] = []
            
            for threshold in thresholds:
                # 根据阈值进行预测
                y_pred = (y_prob >= threshold).astype(int)
                
                # 计算真阳性率和假阳性率
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
                n = len(y_true)
                
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                
                # 计算净收益
                # Net Benefit = (TP/n) - (FP/n) × (pt/(1-pt))
                # 其中pt是阈值概率
                nb = (tp/n) - (fp/n) * (threshold / (1 - threshold))
                net_benefits[model_name].append(nb)
        
        return net_benefits, thresholds
    
    def plot_decision_curves(self, y_true, y_prob_dict, save_path='results/figures/decision_curves.png'):
        """绘制决策曲线"""
        net_benefits, thresholds = self.decision_curve_analysis(y_true, y_prob_dict)
        
        plt.figure(figsize=(10, 8))
        
        # 绘制每个策略的曲线
        for strategy, benefits in net_benefits.items():
            if strategy == 'Treat All':
                plt.plot(thresholds, benefits, 'k--', label=strategy, linewidth=2)
            elif strategy == 'Treat None':
                plt.plot(thresholds, benefits, 'k-', label=strategy, linewidth=2)
            else:
                plt.plot(thresholds, benefits, label=strategy, linewidth=2)
        
        plt.xlim([0, 1])
        plt.ylim([-0.1, max([max(b) for b in net_benefits.values()]) * 1.1])
        plt.xlabel('Threshold Probability', fontsize=12)
        plt.ylabel('Net Benefit', fontsize=12)
        plt.title('Decision Curve Analysis', fontsize=14)
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"决策曲线已保存到 {save_path}")
    
    def perform_delong_tests(self, models, X_test, y_test):
        """对所有模型进行两两DeLong检验"""
        model_names = list(models.keys())
        n_models = len(model_names)
        
        # 获取所有模型的预测概率
        y_probs = {}
        for name, model in models.items():
            y_probs[name] = model.predict_proba(X_test)[:, 1]
        
        # 创建DeLong检验结果矩阵
        delong_results = pd.DataFrame(index=model_names, columns=model_names)
        delong_pvalues = pd.DataFrame(index=model_names, columns=model_names)
        
        for i in range(n_models):
            for j in range(n_models):
                if i == j:
                    delong_results.iloc[i, j] = '-'
                    delong_pvalues.iloc[i, j] = 1.0
                else:
                    result = self.delong_test(
                        y_test, 
                        y_probs[model_names[i]], 
                        y_probs[model_names[j]]
                    )
                    delong_results.iloc[i, j] = f"Δ={result['auc_diff']:.3f}"
                    delong_pvalues.iloc[i, j] = result['p_value']
        
        # 保存结果
        os.makedirs('results/reports', exist_ok=True)
        delong_results.to_csv('results/reports/delong_test_results.csv')
        delong_pvalues.to_csv('results/reports/delong_test_pvalues.csv')
        
        print("\nDeLong检验结果已保存")
        print("显著性差异（p<0.05）的模型对：")
        for i in range(n_models):
            for j in range(i+1, n_models):
                p_val = float(delong_pvalues.iloc[i, j])
                if p_val < 0.05:
                    print(f"{model_names[i]} vs {model_names[j]}: p={p_val:.4f}")
        
        return delong_results, delong_pvalues
    
    def plot_confusion_matrices(self, top_n=3):
        """绘制混淆矩阵"""
        # 选择前n个表现最好的模型
        sorted_models = sorted(self.evaluation_results.items(), 
                             key=lambda x: x[1]['metrics']['AUC'], 
                             reverse=True)[:top_n]
        
        fig, axes = plt.subplots(1, top_n, figsize=(5*top_n, 4))
        if top_n == 1:
            axes = [axes]
        
        for idx, (model_name, results) in enumerate(sorted_models):
            metrics = results['metrics']
            cm = np.array([[metrics['TN'], metrics['FP']], 
                          [metrics['FN'], metrics['TP']]])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Negative', 'Positive'],
                       yticklabels=['Negative', 'Positive'],
                       ax=axes[idx])
            axes[idx].set_title(f'{model_name}\nAUC: {metrics["AUC"]:.3f}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('results/figures/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Top {top_n} 模型的混淆矩阵已保存到 results/figures/confusion_matrices.png")