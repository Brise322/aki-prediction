# main.py
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import random
import joblib

# 设置全局随机种子
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# 添加src目录到Python路径
sys.path.append('src')

from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator
from shap_analysis import SHAPAnalyzer
from visualization import Visualizer

def main():
    """主程序入口"""
    print("="*80)
    print("AKI预测模型项目 - 基于11种机器学习算法")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. 数据预处理
    print("\n【步骤1: 数据预处理】")
    preprocessor = DataPreprocessor('data/feature_sig_refA1A2.csv')
    X_train, X_test, y_train, y_test, selected_features = preprocessor.prepare_data(random_state=RANDOM_STATE)
    
    # 2. 模型训练
    print("\n【步骤2: 模型训练】")
    trainer = ModelTrainer(n_jobs=-1, cv_folds=5, random_state=RANDOM_STATE)
    models = trainer.train_all_models(X_train, y_train)
    
    # 3. 模型评估（包括集成模型）
    print("\n【步骤3: 模型评估】")
    evaluator = ModelEvaluator()
    evaluation_results = evaluator.evaluate_all_models(models, X_test, y_test, use_youden=True, ensemble_model=trainer.ensemble_model)
    
    # 4. SHAP分析
    print("\n【步骤4: SHAP可解释性分析】")
    shap_analyzer = SHAPAnalyzer()
    
    # 选择表现最好的5个模型进行SHAP分析
    sorted_models = sorted(evaluation_results.items(), 
                         key=lambda x: x[1]['metrics']['AUC'], 
                         reverse=True)[:5]
    
    print(f"\n对Top 5模型进行SHAP分析:")
    for model_name, _ in sorted_models:
        print(f"\n分析 {model_name}...")
        shap_analyzer.analyze_model(models[model_name], model_name, X_train, X_test)
    
    # 特征降维分析（对所有模型进行分析）
    print("\n【步骤5: 特征降维分析（所有11种模型）】")
    print("对所有模型进行基于SHAP值的特征选择分析...")
    
    # 对所有模型进行特征降维分析
    reduction_results = shap_analyzer.feature_reduction_analysis(
        models, X_train, X_test, y_train, y_test
    )
    
    # 保存特征重要性
    shap_analyzer.save_feature_importance()
    
    # 5. 额外的可视化
    print("\n【步骤6: 生成额外的可视化图表】")
    visualizer = Visualizer()
    
    # 交叉验证箱线图
    cv_results = visualizer.plot_cross_validation_boxplot(models, X_train, y_train)
    
    # 校准曲线
    visualizer.plot_calibration_curves(evaluation_results, y_test)
    
    # PR曲线
    visualizer.plot_precision_recall_curves(evaluation_results)
    
    # 交互式仪表板
    feature_importance_all = pd.read_csv('results/reports/feature_importance_all_models.csv')
    visualizer.create_interactive_dashboard(evaluation_results, feature_importance_all)
    
    # 生成综合报告图表
    visualizer.create_comprehensive_report_plots(evaluation_results, cv_results, feature_importance_all)
    
    # 模型对比报告
    visualizer.create_model_comparison_report(evaluation_results, cv_results)
    
    # 6. 找出最优模型和最优特征数
    print("\n【最终结果总结】")
    print("="*50)
    
    # 找出最佳模型（基于全特征集的AUC）
    best_model_name = max(evaluation_results.items(), key=lambda x: x[1]['metrics']['AUC'])[0]
    
    # 单独显示集成模型结果
    if 'Ensemble' in evaluation_results:
        ensemble_auc = evaluation_results['Ensemble']['metrics']['AUC']
        print(f"\n集成模型性能:")
        print(f"测试集AUC: {ensemble_auc:.4f}")
        if 'optimal_threshold' in evaluation_results['Ensemble']:
            opt_thresh = evaluation_results['Ensemble']['optimal_threshold']
            print(f"最优阈值 (Youden): {opt_thresh['threshold']:.3f}")
            print(f"Youden指数: {opt_thresh['youden_index']:.3f}")
            print(f"敏感性: {opt_thresh['sensitivity']:.3f}")
            print(f"特异性: {opt_thresh['specificity']:.3f}")
        
        # 比较集成模型与最佳单模型
        if best_model_name != 'Ensemble':
            best_single_auc = evaluation_results[best_model_name]['metrics']['AUC']
            improvement = ensemble_auc - best_single_auc
            print(f"\n集成模型 vs 最佳单模型 ({best_model_name}):")
            print(f"AUC提升: {improvement:.4f} ({improvement/best_single_auc*100:.2f}%)")
        else:
            print(f"\n集成模型是表现最佳的模型！")
    
    # 分析特征降维结果
    optimal_results = []
    for model_name, results in reduction_results.items():
        optimal_idx = results['optimal_idx']
        optimal_features = results['feature_nums'][optimal_idx]
        optimal_auc = results['auc_scores'][optimal_idx]
        optimal_feature_set = results['feature_sets'][optimal_idx]
        
        optimal_results.append({
            'model': model_name,
            'optimal_features': optimal_features,
            'optimal_auc': optimal_auc,
            'feature_set': optimal_feature_set
        })
    
    # 输出最优结果
    print(f"\n最优模型: {best_model_name}")
    print(f"测试集AUC (全部特征): {evaluation_results[best_model_name]['metrics']['AUC']:.4f}")
    
    # 如果使用了Youden指数优化
    if 'optimal_threshold' in evaluation_results[best_model_name]:
        opt_thresh = evaluation_results[best_model_name]['optimal_threshold']
        print(f"最优阈值 (Youden): {opt_thresh['threshold']:.3f}")
        print(f"Youden指数: {opt_thresh['youden_index']:.3f}")
    
    for result in optimal_results:
        print(f"\n{result['model']}的最优特征数: {result['optimal_features']}")
        print(f"对应的AUC: {result['optimal_auc']:.4f}")
    
    # 获取最优特征列表
    optimal_features_list = optimal_results[0]['feature_set']
    
    print(f"\n最优的{optimal_results[0]['optimal_features']}个特征为:")
    feature_importance = shap_analyzer.feature_importance[best_model_name]
    for i, feat in enumerate(optimal_features_list, 1):
        importance = feature_importance[feature_importance['feature'] == feat]['importance'].values[0]
        print(f"  {i}. {feat} (重要性: {importance:.4f})")
    
    # 查看DeLong检验结果
    print("\n\n【模型间AUC差异显著性检验（DeLong test）】")
    delong_pvalues = pd.read_csv('results/reports/delong_test_pvalues.csv', index_col=0)
    
    # 找出与最佳模型有显著差异的模型
    best_model_pvalues = delong_pvalues.loc[best_model_name]
    significant_diff = best_model_pvalues[best_model_pvalues < 0.05]
    
    if len(significant_diff) > 0:
        print(f"{best_model_name} 与以下模型存在显著差异:")
        for model, pvalue in significant_diff.items():
            if model != best_model_name:
                print(f"  - {model}: p = {pvalue:.4f}")
    else:
        print(f"{best_model_name} 与其他模型无显著差异")
    
    print(f"\n项目完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # 保存最终结果
    final_results = {
        'best_model': best_model_name,
        'test_auc_full': evaluation_results[best_model_name]['metrics']['AUC'],
        'optimal_features_num': optimal_results[0]['optimal_features'],
        'optimal_auc': optimal_results[0]['optimal_auc'],
        'optimal_features': optimal_features_list
    }
    
    # 添加集成模型信息
    if 'Ensemble' in evaluation_results:
        final_results['ensemble_auc'] = evaluation_results['Ensemble']['metrics']['AUC']
        final_results['ensemble_better_than_best'] = evaluation_results['Ensemble']['metrics']['AUC'] > evaluation_results[best_model_name]['metrics']['AUC']
    
    pd.DataFrame([final_results]).to_csv('results/reports/final_results.csv', index=False)
    print("\n最终结果已保存到 results/reports/final_results.csv")
    
    # 保存最优模型文件
    best_model_optimal = models[best_model_name]
    optimal_model_path = f'results/models/{best_model_name}_optimal.pkl'
    joblib.dump(best_model_optimal, optimal_model_path)
    print(f"最优模型已保存到 {optimal_model_path}")
    
    # 如果集成模型更好，也保存集成模型
    if 'Ensemble' in evaluation_results and evaluation_results['Ensemble']['metrics']['AUC'] > evaluation_results[best_model_name]['metrics']['AUC']:
        ensemble_optimal_path = 'results/models/Ensemble_optimal.pkl'
        joblib.dump(trainer.ensemble_model, ensemble_optimal_path)
        print(f"最优集成模型已保存到 {ensemble_optimal_path}")

if __name__ == "__main__":
    main()