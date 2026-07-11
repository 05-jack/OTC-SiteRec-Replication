import os
import random
import pandas as pd
import numpy as np
import geopandas as gpd
from tqdm import tqdm
import torch

# 固定随机种子保证可复现
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = "./data/opensiterec_full"
CITIES = ["Chicago", "NYC", "Singapore", "Tokyo"]
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2
MIN_POI = 5  # 5-core过滤

def load_city_raw(city_name):
    """按官方规范加载单城市原始数据"""
    city_path = os.path.join(ROOT, city_name)
    poi_df = pd.read_pickle(os.path.join(city_path, f"{city_name}_KG_plus.pkl"))
    brand_rel = pd.read_pickle(os.path.join(city_path, f"{city_name}_brands.pkl"))
    region_rel = pd.read_pickle(os.path.join(city_path, f"{city_name}_regions.pkl"))
    # 地理文件可选加载，本复现仅用ID交互
    return poi_df, brand_rel, region_rel

def filter_5core(poi_df):
    """5-core过滤：保留门店数量>=5的品牌"""
    brand_cnt = poi_df["brand"].value_counts()
    valid_brands = brand_cnt[brand_cnt >= MIN_POI].index.tolist()
    filtered = poi_df[poi_df["brand"].isin(valid_brands)].copy()
    return filtered

def split_poi_per_brand(poi_df):
    """逐品牌划分7:1:2"""
    train_rec, val_rec, test_rec = [], [], []
    brands = poi_df["brand"].unique()
    for b in tqdm(brands, desc="划分数据集"):
        sub = poi_df[poi_df["brand"] == b].reset_index(drop=True)
        n = len(sub)
        idx = list(range(n))
        random.shuffle(idx)
        tr_end = int(n * TRAIN_RATIO)
        va_end = tr_end + int(n * VAL_RATIO)
        tr_idx = idx[:tr_end]
        va_idx = idx[tr_end:va_end]
        te_idx = idx[va_end:]
        train_rec.append(sub.iloc[tr_idx])
        val_rec.append(sub.iloc[va_idx])
        test_rec.append(sub.iloc[te_idx])
    train = pd.concat(train_rec)
    val = pd.concat(val_rec)
    test = pd.concat(test_rec)
    return train, val, test

def build_graph(df, brand2id, region2id):
    """构建品牌-区域二部图边索引"""
    u = [brand2id[b] for b in df["brand"]]
    v = [region2id[r] for r in df["region"]]
    edge = torch.LongTensor([u, v])
    return edge

def process_single_city(city):
    print(f"===== 处理城市 {city} =====")
    poi_df, _, _ = load_city_raw(city)
    # 5-core过滤
    poi_filtered = filter_5core(poi_df)
    print(f"过滤前POI:{len(poi_df)}, 过滤后POI:{len(poi_filtered)}")
    # 编码ID
    unique_brands = sorted(poi_filtered["brand"].unique())
    unique_regions = sorted(poi_filtered["region"].unique())
    brand2id = {b:i for i,b in enumerate(unique_brands)}
    region2id = {r:i for i,r in enumerate(unique_regions)}
    M = len(unique_brands)
    N = len(unique_regions)
    print(f"品牌数{M}, 区域数{N}")
    # 划分
    train_df, val_df, test_df = split_poi_per_brand(poi_filtered)
    # 构图
    train_edge = build_graph(train_df, brand2id, region2id)
    val_edge = build_graph(val_df, brand2id, region2id)
    test_edge = build_graph(test_df, brand2id, region2id)
    # 保存处理后数据
    save_dir = f"./data/processed/{city}"
    os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "brand2id": brand2id,
        "region2id": region2id,
        "M": M,
        "N": N,
        "train_edge": train_edge,
        "val_edge": val_edge,
        "test_edge": test_edge
    }, os.path.join(save_dir, "data.pt"))
    print(f"{city} 处理完成，保存至 {save_dir}\n")

if __name__ == "__main__":
    os.makedirs("./data/processed", exist_ok=True)
    for city in CITIES:
        process_single_city(city)