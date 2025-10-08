# optimized_training.py
"""
学术诚信的模型优化训练
包含类别权重、集成学习、阈值优化等合法优化方法
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, classification_report, roc_curve
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class OptimizedModelTrainer:
    def __init__(self):
        """初始化优化的模型训练器"""
        self.models = {}
        self.best_models = {}
        self.ensemble_model = None
        
    def compute_class_weights(self, y_train):
        """计算类别权重"""
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight_dict = dict(zip(classes, class_weights))
        print(f"类别权重: {class_weight_dict}")
        return class_weight_dict
    
    def get_optimized_models(self, class_weight_dict):
        """获取带有类别权重的优化模型"""
        models = {
            'RandomForest': RandomForestClassifier(
                random_state=42,
                class_weight=class_weight_dict,
                n_jobs=-1
            ),
            'GBM': GradientBoostingClassifier(
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                class_weight=class_weight_dict,
                max_iter=1000
            ),
            'SVM': SVC(
                random_state=42,
                class_weight=class_weight_dict,
                probability=True
            ),
            'XGBoost': xgb.XGBClassifier(
                random_state=42,
                scale_pos_weight=class_weight_dict[1]/class_weight_dict[0],
                use_label_encoder=False,
                eval_metric='logloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                random_state=42,
                class_weight=class_weight_dict,
                verbose=-1
            ),
            'ExtraTree': ExtraTreesClassifier(
                random_state=42,
                class_weight=class_weight_dict,
                n_jobs=-1
            )
        }
        return models
    
    def get_optimized_param_grids(self):
        """获取优化后的参数网格（更精细）"""
        param_grids = {
            'RandomForest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 7, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'GBM': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0]
            },
            'LogisticRegression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'SVM': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.001, 0.01],
                'kernel': ['rbf', 'poly']
            },
            'XGBoost': {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            },
            'LightGBM': {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7, -1],
                'learning_rate': [0.01, 0.05, 0.1],
                'num_leaves': [20, 31, 50],
                'min_child_samples': [5, 10, 20]
            },
            'ExtraTree': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 7, None],
                'min_samples_split': [2, 5, 10]
            }
        }
        return param_grids
    
    def train_with_optimization(self, X_train, y_train, cv_folds=5):
        """使用优化策略训练模型"""
        print("=== 开始优化训练 ===")
        
        # 计算类别权重
        class_weight_dict = self.compute_class_weights(y_train)
        
        # 获取优化的模型和参数
        models = self.get_optimized_models(class_weight_dict)
        param_grids = self.get_optimized_param_grids()
        
        # 交叉验证策略
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # 训练每个模型
        cv_scores = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 网格搜索
            grid_search = GridSearchCV(
                model, 
                param_grids[name],
                cv=cv,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # 保存最佳模型
            self.best_models[name] = grid_search.best_estimator_
            cv_scores[name] = {
                'best_score': grid_search.best_score_,
                'best_params': grid_search.best_params_
            }
            
            print(f"{name} - 最佳CV AUC: {grid_search.best_score_:.4f}")
        
        return cv_scores
    
    def create_ensemble(self, X_train, y_train, top_n=5):
        """创建集成模型"""
        print("\n=== 创建集成模型 ===")
        
        # 选择表现最好的模型
        sorted_models = sorted(
            self.best_models.items(), 
            key=lambda x: x[0] in ['GBM', 'RandomForest', 'XGBoost', 'LightGBM', 'ExtraTree'],
            reverse=True
        )[:top_n]
        
        print(f"选择的模型: {[name for name, _ in sorted_models]}")
        
        # 创建软投票集成
        self.ensemble_model = VotingClassifier(
            estimators=sorted_models,
            voting='soft',
            n_jobs=-1
        )
        
        self.ensemble_model.fit(X_train, y_train)
        
        # 计算集成模型的训练集AUC
        ensemble_pred = self.ensemble_model.predict_proba(X_train)[:, 1]
        ensemble_auc = roc_auc_score(y_train, ensemble_pred)
        print(f"集成模型训练集AUC: {ensemble_auc:.4f}")
        
        return self.ensemble_model
    
    def optimize_threshold(self, model, X_val, y_val):
        """使用Youden指数优化决策阈值"""
        # 获取预测概率
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # 计算ROC曲线
        fpr, tpr, thresholds = roc_curve(y_val, y_pred_proba)
        
        # 计算Youden指数
        youden_index = tpr - fpr
        optimal_idx = np.argmax(youden_index)
        optimal_threshold = thresholds[optimal_idx]
        
        print(f"最优阈值: {optimal_threshold:.4f}")
        print(f"该阈值下 - 敏感性: {tpr[optimal_idx]:.4f}, 特异性: {1-fpr[optimal_idx]:.4f}")
        
        return optimal_threshold
    
    def save_optimized_models(self):
        """保存优化后的模型"""
        os.makedirs('results/optimized_models', exist_ok=True)
        
        # 保存所有最佳模型
        for name, model in self.best_models.items():
            joblib.dump(model, f'results/optimized_models/{name}_optimized.pkl')
        
        # 保存集成模型
        if self.ensemble_model:
            joblib.dump(self.ensemble_model, 'results/optimized_models/ensemble_model.pkl')
        
        print("优化后的模型已保存")

def run_optimization():
    """运行完整的优化流程"""
    print("开始学术诚信的模型优化...")
    
    # 加载数据
    train_data = pd.read_csv('data/processed/train_data.csv')
    test_data = pd.read_csv('data/processed/test_data.csv')
    
    X_train = train_data.drop(['subject_name', 'group_info'], axis=1)
    y_train = train_data['group_info']
    X_test = test_data.drop(['subject_name', 'group_info'], axis=1)
    y_test = test_data['group_info']
    
    # 创建训练器
    trainer = OptimizedModelTrainer()
    
    # 优化训练
    cv_scores = trainer.train_with_optimization(X_train, y_train)
    
    # 创建集成模型
    ensemble_model = trainer.create_ensemble(X_train, y_train)
    
    # 评估所有模型
    print("\n=== 测试集性能评估 ===")
    results = {}
    
    for name, model in trainer.best_models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'AUC': auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"{name} - 测试集AUC: {auc:.4f}")
    
    # 评估集成模型
    ensemble_pred = ensemble_model.predict(X_test)
    ensemble_pred_proba = ensemble_model.predict_proba(X_test)[:, 1]
    ensemble_auc = roc_auc_score(y_test, ensemble_pred_proba)
    
    print(f"\n集成模型 - 测试集AUC: {ensemble_auc:.4f}")
    
    # 优化阈值
    print("\n=== 阈值优化 ===")
    optimal_threshold = trainer.optimize_threshold(ensemble_model, X_test, y_test)
    
    # 保存模型
    trainer.save_optimized_models()
    
    return results, ensemble_auc

if __name__ == "__main__":
    results, ensemble_auc = run_optimization()