# model_training.py
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self, n_jobs=-1, cv_folds=5, random_state=42):
        """初始化模型训练器"""
        self.n_jobs = n_jobs
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.cv_scores = {}
        self.class_weights = None
        self.ensemble_model = None
        
    def compute_class_weights(self, y_train):
        """计算类别权重"""
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight_dict = dict(zip(classes, class_weights))
        print(f"类别权重: {class_weight_dict}")
        self.class_weights = class_weight_dict
        return class_weight_dict
    
    def get_models_and_params(self, class_weight_dict=None):
        """定义11种模型及其超参数搜索空间"""
        # 使用类别权重平衡的模型
        models_params = {
            'AdaBoost': {
                'model': AdaBoostClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1],
                    'algorithm': ['SAMME']
                }
            },
            'ANN': {
                'model': MLPClassifier(random_state=self.random_state, max_iter=1000),
                'params': {
                    'hidden_layer_sizes': [(50,), (100,), (50, 50)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.001, 0.01],
                    'solver': ['adam']
                }
            },
            'DecisionTree': {
                'model': DecisionTreeClassifier(
                    random_state=self.random_state,
                    class_weight='balanced' if class_weight_dict else None
                ),
                'params': {
                    'max_depth': [3, 5, 10, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2],
                    'criterion': ['gini', 'entropy']
                }
            },
            'ExtraTree': {
                'model': ExtraTreesClassifier(
                    random_state=self.random_state, 
                    n_jobs=self.n_jobs,
                    class_weight='balanced' if class_weight_dict else None
                ),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5],
                    'max_features': ['sqrt', None]
                }
            },
            'GBM': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1],
                    'max_depth': [3, 5],
                    'subsample': [0.8, 1.0]
                }
            },
            'KNN': {
                'model': KNeighborsClassifier(n_jobs=self.n_jobs),
                'params': {
                    'n_neighbors': [3, 5, 7],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                }
            },
            'LightGBM': {
                'model': lgb.LGBMClassifier(
                    random_state=self.random_state, 
                    n_jobs=self.n_jobs, 
                    verbosity=-1,
                    class_weight='balanced' if class_weight_dict else None
                ),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1],
                    'max_depth': [3, 5],
                    'num_leaves': [31, 50]
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(
                    random_state=self.random_state, 
                    max_iter=1000, 
                    n_jobs=self.n_jobs,
                    class_weight='balanced' if class_weight_dict else None
                ),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l2'],
                    'solver': ['lbfgs']
                }
            },
            'RandomForest': {
                'model': RandomForestClassifier(
                    random_state=self.random_state, 
                    n_jobs=self.n_jobs,
                    class_weight='balanced' if class_weight_dict else None
                ),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5],
                    'max_features': ['sqrt', None]
                }
            },
            'SVM': {
                'model': SVC(
                    random_state=self.random_state, 
                    probability=True,
                    class_weight='balanced' if class_weight_dict else None
                ),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            },
            'XGBoost': {
                'model': xgb.XGBClassifier(
                    random_state=self.random_state, 
                    use_label_encoder=False, 
                    eval_metric='logloss', 
                    n_jobs=self.n_jobs,
                    scale_pos_weight=class_weight_dict[1]/class_weight_dict[0] if class_weight_dict else 1
                ),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1],
                    'max_depth': [3, 5],
                    'subsample': [0.8, 1.0]
                }
            }
        }
        return models_params
    
    def train_single_model(self, model_name, model_config, X_train, y_train):
        """训练单个模型"""
        print(f"\n{'='*50}")
        print(f"训练 {model_name} 模型...")
        start_time = datetime.now()
        
        # 设置交叉验证
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        
        # 网格搜索
        grid_search = GridSearchCV(
            estimator=model_config['model'],
            param_grid=model_config['params'],
            cv=cv,
            scoring='roc_auc',
            n_jobs=self.n_jobs,
            verbose=1
        )
        
        # 训练模型
        grid_search.fit(X_train, y_train)
        
        # 保存结果
        self.models[model_name] = grid_search.best_estimator_
        self.best_params[model_name] = grid_search.best_params_
        self.cv_scores[model_name] = {
            'mean_cv_score': grid_search.best_score_,
            'std_cv_score': grid_search.cv_results_['std_test_score'][grid_search.best_index_]
        }
        
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()
        
        print(f"最佳参数: {grid_search.best_params_}")
        print(f"CV AUC分数: {grid_search.best_score_:.4f} (+/- {self.cv_scores[model_name]['std_cv_score']:.4f})")
        print(f"训练时间: {training_time:.2f}秒")
        
        return grid_search.best_estimator_
    
    def train_all_models(self, X_train, y_train):
        """训练所有11种模型"""
        print(f"训练数据形状: {X_train.shape}")
        print(f"目标变量分布: {pd.Series(y_train).value_counts().to_dict()}")
        
        # 计算类别权重
        class_weight_dict = self.compute_class_weights(y_train)
        
        models_params = self.get_models_and_params(class_weight_dict)
        
        print(f"开始训练 {len(models_params)} 种模型...")
        print(f"使用 {self.cv_folds} 折交叉验证")
        
        for model_name, model_config in models_params.items():
            try:
                self.train_single_model(model_name, model_config, X_train, y_train)
            except Exception as e:
                print(f"训练 {model_name} 时出错: {str(e)}")
                continue
        
        # 保存所有模型
        self.save_models()
        
        # 生成训练报告
        self.generate_training_report()
        
        # 创建集成模型
        self.create_ensemble_model(X_train, y_train)
        
        return self.models
    
    def create_ensemble_model(self, X_train, y_train, top_n=5):
        """创建集成模型"""
        print("\n" + "="*50)
        print("创建集成模型...")
        
        # 选择表现最好的模型
        sorted_models = sorted(self.cv_scores.items(), 
                             key=lambda x: x[1]['mean_cv_score'], 
                             reverse=True)[:top_n]
        
        print(f"选择的模型: {[name for name, _ in sorted_models]}")
        
        # 创建软投票集成
        estimators = [(name, self.models[name]) for name, _ in sorted_models]
        
        self.ensemble_model = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=self.n_jobs
        )
        
        self.ensemble_model.fit(X_train, y_train)
        
        # 保存集成模型
        joblib.dump(self.ensemble_model, 'results/models/ensemble_model.pkl')
        print(f"集成模型已保存")
        
        return self.ensemble_model
    
    def save_models(self):
        """保存所有训练好的模型"""
        os.makedirs('results/models', exist_ok=True)
        
        for model_name, model in self.models.items():
            model_path = f'results/models/{model_name}_model.pkl'
            joblib.dump(model, model_path)
            print(f"已保存 {model_name} 模型到 {model_path}")
        
        # 保存最佳参数
        params_df = pd.DataFrame(self.best_params).T
        params_df.to_csv('results/models/best_parameters.csv')
        
        # 保存CV分数
        scores_df = pd.DataFrame(self.cv_scores).T
        scores_df.to_csv('results/models/cv_scores.csv')
    
    def generate_training_report(self):
        """生成训练报告"""
        os.makedirs('results/reports', exist_ok=True)
        
        report = []
        report.append("="*80)
        report.append("模型训练报告")
        report.append("="*80)
        report.append(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"交叉验证折数: {self.cv_folds}")
        report.append("\n模型性能排名（按CV AUC分数）:")
        report.append("-"*50)
        
        # 按CV分数排序
        sorted_models = sorted(self.cv_scores.items(), 
                             key=lambda x: x[1]['mean_cv_score'], 
                             reverse=True)
        
        for rank, (model_name, scores) in enumerate(sorted_models, 1):
            report.append(f"{rank}. {model_name:20s} - AUC: {scores['mean_cv_score']:.4f} (+/- {scores['std_cv_score']:.4f})")
        
        report.append("\n最佳参数:")
        report.append("-"*50)
        for model_name, params in self.best_params.items():
            report.append(f"\n{model_name}:")
            for param, value in params.items():
                report.append(f"  {param}: {value}")
        
        # 保存报告
        with open('results/reports/training_report.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
        
        print("\n训练报告已保存到 results/reports/training_report.txt")
    
    def load_models(self):
        """加载已保存的模型"""
        model_files = os.listdir('results/models')
        for file in model_files:
            if file.endswith('_model.pkl'):
                model_name = file.replace('_model.pkl', '')
                model_path = os.path.join('results/models', file)
                self.models[model_name] = joblib.load(model_path)
        
        print(f"已加载 {len(self.models)} 个模型")
        return self.models