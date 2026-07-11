# OTC-SiteRec-Replication
SIGIR 2024 Optimal Transport Enhanced Cross-City Site Recommendation 完整复现工程
实验配套代码、标准化OpenSiteRec数据集
论文仓库永久链接：https://github.com/05-jack/OTC-SiteRec-Replication

## 论文信息
Li X, Zhao X, Wang Z, et al. Optimal Transport Enhanced Cross-City Site Recommendation[SIGIR 2024]
任务：跨城市商铺选址推荐，解决单城交互数据稀疏问题，基于Gromov-Wasserstein最优传输实现多城市知识迁移

## 数据集结构（遵循官方OpenSiteRec规范）
data/opensiterec_full/
├─ Chicago/
│  ├─ Chicago_KG_plus.pkl
│  ├─ Chicago_brands.pkl
│  ├─ Chicago_regions.pkl
│  ├─ Chicago_Region.geojson
│  └─ Chicago_BA.geojson
├─ NYC/
├─ Singapore/
└─ Tokyo/

官方数据集加载依赖：pandas、geopandas，data_process.py完成标准化预处理：
1. 5-core过滤：仅保留门店≥5的品牌
2. 逐品牌70%训练 / 10%验证 / 20%测试划分
3. 输出品牌-区域二部交互图、训练/验证/测试邻接矩阵

## 环境部署
### 1. 安装依赖
pip install -r requirements.txt
### 2. 硬件要求
NVIDIA V100 / 同等GPU，内存≥32G

## 运行流程
1. 数据集标准化预处理
python data_process.py
2. 单城市LightGCN基线训练（输出各城市品牌、区域嵌入）
python model/lightgcn.py
3. OTC完整模型（GW跨城对齐+多源分数融合）训练&评测
python main_otc.py
4. 消融实验（对比仅区域GW、仅品牌GW、完整OTC）
python ablation.py
5. 融合权重γ网格搜索(0~5，步长0.5)
python param_search.py
6. Bootstrap自举检验（50次重采样，95%置信区间）
python bootstrap_test.py

## 文件说明
- data_process.py：官方数据加载、过滤、划分、图构建
- model/lightgcn.py：LightGCN骨干，BPR排序损失，单城嵌入导出
- ot/gw_transport.py：基于POT库GW求解传输矩阵，跨城市嵌入投影、跨城打分
- main_otc.py：多源城市预测加权融合，Recall@20 / nDCG@20评测
- ablation.py：组件有效性对比实验
- param_search.py：超参数γ敏感性实验
- bootstrap_test.py：统计显著性检验，排除训练随机误差

## 复现结论说明
1. 第一阶段：未标准化破损数据集，基线指标偏移、OTC无增益
2. 第二阶段：完整官方数据集+标准预处理，LightGCN基线与论文对齐，OTC稳定正向提升，提升幅度略低于原文最优值