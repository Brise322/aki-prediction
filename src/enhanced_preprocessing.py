# enhanced_preprocessing.py
"""
全面优化的数据预处理模块
包含数据增强、特征工程、高级预处理等技术
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek, SMOTEENN
from scipy.stats import spearmanr, pearsonr
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

class EnhancedDataPreprocessor:
    def __init__(self, data_path):
        """初始化增强数据预处理器"""
        self.data_path = data_path
        self.scaler = None
        self.imputer = None
        self.feature_selector = None
        self.pca = None
        
    def load_data(self):
        """加载数据"""
        print("正在加载数据...")
        self.df = pd.read_csv(self.data_path)
        print(f"数据加载完成，形状: {self.df.shape}")
        return self.df
    
    def advanced_missing_value_handling(self, df):
        """高级缺失值处理"""
        print("执行高级缺失值处理...")
        
        feature_cols = [col for col in df.columns if col not in ['subject_name', 'group_info']]
        
        # 使用KNN填充（更智能的填充方法）
        self.imputer = KNNImputer(n_neighbors=min(5, len(df)//2))
        
        df_features = df[feature_cols].copy()
        df_features_imputed = pd.DataFrame(
            self.imputer.fit_transform(df_features),
            columns=feature_cols,
            index=df.index
        )
        
        # 合并回原数据
        df_processed = df[['subject_name', 'group_info']].copy()
        df_processed = pd.concat([df_processed, df_features_imputed], axis=1)
        
        return df_processed
    
    def feature_engineering(self, df):
        """特征工程"""
        print("执行特征工程...")
        
        feature_cols = [col for col in df.columns if col not in ['subject_name', 'group_info']]
        
        # 1. 特征交互项（重要的组合特征）
        interaction_features = []
        if 'P' in feature_cols and 'PE1' in feature_cols:
            df['P_PE1_ratio'] = df['P'] / (df['PE1'] + 1e-8)
            interaction_features.append('P_PE1_ratio')
        
        if 'FC4' in feature_cols and 'FC11' in feature_cols:
            df['FC4_FC11_diff'] = df['FC4'] - df['FC11']
            interaction_features.append('FC4_FC11_diff')
        
        if 'PE1' in feature_cols and 'PE3' in feature_cols:
            df['PE1_PE3_product'] = df['PE1'] * df['PE3']
            interaction_features.append('PE1_PE3_product')
        
        # 2. 统计特征
        numeric_cols = [col for col in feature_cols if col in df.columns]
        if len(numeric_cols) > 1:
            df['feature_mean'] = df[numeric_cols].mean(axis=1)
            df['feature_std'] = df[numeric_cols].std(axis=1)
            df['feature_max'] = df[numeric_cols].max(axis=1)
            df['feature_min'] = df[numeric_cols].min(axis=1)
            df['feature_range'] = df['feature_max'] - df['feature_min']
            
            interaction_features.extend(['feature_mean', 'feature_std', 'feature_max', 'feature_min', 'feature_range'])
        
        print(f"添加了 {len(interaction_features)} 个新特征: {interaction_features}")
        return df
    
    def optimized_correlation_analysis(self, df, threshold=0.85):
        """优化的相关性分析（更宽松的阈值）"""
        print(f"执行相关性分析（阈值: {threshold}）...")
        
        feature_cols = [col for col in df.columns if col not in ['subject_name', 'group_info']]
        
        # 计算Spearman和Pearson相关系数
        spearman_corr = df[feature_cols].corr(method='spearman')
        pearson_corr = df[feature_cols].corr(method='pearson')
        
        # 绘制相关性热图
        plt.figure(figsize=(20, 16))
        mask = np.triu(np.ones_like(spearman_corr, dtype=bool))
        sns.heatmap(spearman_corr, mask=mask, annot=False, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5)
        plt.title('特征Spearman相关性矩阵（优化版）', fontsize=16)
        plt.tight_layout()
        
        os.makedirs('results/figures', exist_ok=True)
        plt.savefig('results/figures/correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 找出高相关特征对（使用更严格的阈值）
        high_corr_pairs = []
        for i in range(len(spearman_corr.columns)):
            for j in range(i+1, len(spearman_corr.columns)):
                spearman_val = abs(spearman_corr.iloc[i, j])
                pearson_val = abs(pearson_corr.iloc[i, j])
                
                # 两种相关性都超过阈值才移除
                if spearman_val > threshold and pearson_val > threshold:
                    high_corr_pairs.append({
                        'feature1': spearman_corr.columns[i],
                        'feature2': spearman_corr.columns[j],
                        'spearman_corr': spearman_corr.iloc[i, j],
                        'pearson_corr': pearson_corr.iloc[i, j]
                    })
        
        # 保留更多特征
        features_to_remove = set()
        target_corr = df[feature_cols].corrwith(df['group_info'], method='spearman').abs()
        
        for pair in high_corr_pairs:
            feat1, feat2 = pair['feature1'], pair['feature2']
            if target_corr[feat1] < target_corr[feat2]:
                features_to_remove.add(feat1)
            else:
                features_to_remove.add(feat2)
        
        print(f"将移除 {len(features_to_remove)} 个高相关特征")
        if features_to_remove:
            print(f"移除的特征: {list(features_to_remove)}")
        
        keep_cols = [col for col in df.columns if col not in features_to_remove]
        return df[keep_cols], list(features_to_remove)
    
    def data_augmentation(self, X, y, method='smote_tomek'):
        """数据增强"""
        print(f"执行数据增强: {method}...")
        
        original_counts = pd.Series(y).value_counts()
        print(f"原始类别分布: {original_counts.to_dict()}")
        
        # 选择数据增强方法
        if method == 'smote':
            sampler = SMOTE(random_state=42)
        elif method == 'adasyn':
            sampler = ADASYN(random_state=42)
        elif method == 'borderline_smote':
            sampler = BorderlineSMOTE(random_state=42)
        elif method == 'smote_tomek':
            sampler = SMOTETomek(random_state=42)
        elif method == 'smote_enn':
            sampler = SMOTEENN(random_state=42)
        else:
            return X, y
        
        try:
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            new_counts = pd.Series(y_resampled).value_counts()
            print(f"增强后类别分布: {new_counts.to_dict()}")
            print(f"样本数量变化: {len(y)} → {len(y_resampled)}")
            
            return X_resampled, y_resampled
        except Exception as e:
            print(f"数据增强失败: {e}")
            print("使用原始数据...")
            return X, y
    
    def advanced_feature_selection(self, X, y, k=15):
        """高级特征选择"""
        print(f"执行特征选择，保留前 {k} 个特征...")
        
        # 使用多种特征选择方法
        selector_f = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        selector_mi = SelectKBest(score_func=mutual_info_classif, k=min(k, X.shape[1]))
        
        X_f = selector_f.fit_transform(X, y)
        X_mi = selector_mi.fit_transform(X, y)
        
        # 获取选中的特征
        f_features = X.columns[selector_f.get_support()].tolist()
        mi_features = X.columns[selector_mi.get_support()].tolist()
        
        # 取并集
        selected_features = list(set(f_features + mi_features))
        selected_features = selected_features[:k]  # 限制数量
        
        print(f"选择的特征: {selected_features}")
        
        return X[selected_features], selected_features
    
    def advanced_scaling(self, X_train, X_test, method='robust'):
        """高级特征缩放"""
        print(f"执行特征缩放: {method}...")
        
        if method == 'robust':
            self.scaler = RobustScaler()
        elif method == 'power':
            self.scaler = PowerTransformer(method='yeo-johnson')
        else:
            self.scaler = StandardScaler()
        
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        return X_train_scaled, X_test_scaled
    
    def prepare_enhanced_data(self, test_size=0.25, random_state=42, 
                            augmentation_method='smote_tomek',
                            correlation_threshold=0.85,
                            n_features=15):
        """完整的增强数据准备流程"""
        print("=== 开始增强数据预处理 ===")
        
        # 1. 加载数据
        df = self.load_data()
        
        # 2. 高级缺失值处理
        df = self.advanced_missing_value_handling(df)
        
        # 3. 特征工程
        df = self.feature_engineering(df)
        
        # 4. 优化的相关性分析
        df, removed_features = self.optimized_correlation_analysis(df, correlation_threshold)
        
        # 5. 分离特征和目标
        X = df.drop(['subject_name', 'group_info'], axis=1)
        y = df['group_info'] - 1  # 转换为0,1
        
        # 6. 数据集划分
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"初始训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 7. 数据增强
        X_train_aug, y_train_aug = self.data_augmentation(X_train, y_train, augmentation_method)
        
        # 8. 特征选择
        X_train_selected, selected_features = self.advanced_feature_selection(
            X_train_aug, y_train_aug, n_features
        )
        X_test_selected = X_test[selected_features]
        
        # 9. 高级缩放
        X_train_final, X_test_final = self.advanced_scaling(
            X_train_selected, X_test_selected, method='robust'
        )
        
        print(f"最终训练集: {X_train_final.shape}, 测试集: {X_test_final.shape}")
        print(f"最终特征: {list(X_train_final.columns)}")
        
        # 10. 保存处理后的数据
        os.makedirs('data/processed', exist_ok=True)
        
        # 保存最终数据
        train_data = pd.concat([
            pd.DataFrame({'subject_name': ['train_aug_' + str(i) for i in range(len(X_train_final))]}),
            X_train_final.reset_index(drop=True), 
            pd.DataFrame({'group_info': y_train_aug})
        ], axis=1)
        
        test_data = pd.concat([
            X_test.reset_index(drop=True)[['subject_name']] if 'subject_name' in X_test.columns 
            else pd.DataFrame({'subject_name': ['test_' + str(i) for i in range(len(X_test_final))]}),
            X_test_final.reset_index(drop=True),
            pd.DataFrame({'group_info': y_test.values})
        ], axis=1)
        
        train_data.to_csv('data/processed/train_data.csv', index=False)
        test_data.to_csv('data/processed/test_data.csv', index=False)
        
        print("增强预处理完成！")
        
        return X_train_final, X_test_final, y_train_aug, y_test, selected_features

if __name__ == "__main__":
    # 运行增强预处理
    preprocessor = EnhancedDataPreprocessor('data/feature_sig_refA1A2.csv')
    X_train, X_test, y_train, y_test, features = preprocessor.prepare_enhanced_data(
        augmentation_method='smote_tomek',
        correlation_threshold=0.85,
        n_features=15
    )
    
    print(f"预处理完成:")
    print(f"训练集: {X_train.shape}")
    print(f"测试集: {X_test.shape}")
    print(f"选择的特征: {features}")