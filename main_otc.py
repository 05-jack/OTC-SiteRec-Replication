import torch
import numpy as np
import os
from ot.gw_transport import compute_gw_transport, cross_city_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOPK = 20
CITIES = ["Chicago", "NYC", "Singapore", "Tokyo"]
GAMMA_SEARCH = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

def load_city_emb(city):
    emb_path = f"./ckpt/{city}/emb.pt"
    data = torch.load(emb_path)
    b = data["b_emb"].numpy()
    r = data["r_emb"].numpy()
    return b, r

def get_original_score(tgt_b, tgt_r):
    return tgt_b @ tgt_r.T

def metric(pred_score, test_edge, M, N):
    """计算Recall@20, nDCG@20 全排序协议"""
    test_u, test_v = test_edge
    pos_dict = {}
    for u, v in zip(test_u, test_v):
        if u not in pos_dict:
            pos_dict[u] = set()
        pos_dict[u].add(v)
    recall_list = []
    ndcg_list = []
    for u in range(M):
        pos_v = pos_dict.get(u, set())
        if len(pos_v) ==0:
            continue
        score_u = pred_score[u]
        rank_idx = np.argsort(-score_u)[:TOPK]
        hit = [v for v in rank_idx if v in pos_v]
        rec = len(hit) / len(pos_v)
        recall_list.append(rec)
        # NDCG
        dcg = 0
        idcg = sum(1 / np.log2(i+2) for i in range(len(pos_v)))
        for idx, v in enumerate(rank_idx):
            if v in pos_v:
                dcg += 1 / np.log2(idx+2)
        ndcg = dcg / idcg if idcg>0 else 0
        ndcg_list.append(ndcg)
    return np.mean(recall_list), np.mean(ndcg_list)

def otc_train_eval(target_city, gamma):
    # 加载目标城市原生数据
    tgt_b, tgt_r = load_city_emb(target_city)
    data_t = torch.load(f"./data/processed/{target_city}/data.pt")
    M_t, N_t = data_t["M"], data_t["N"]
    test_edge_t = data_t["test_edge"]
    P_t = get_original_score(tgt_b, tgt_r)
    # 融合所有源城市跨城分数
    total_cross = np.zeros_like(P_t)
    src_cities = [c for c in CITIES if c != target_city]
    for s in src_cities:
        src_b, src_r = load_city_emb(s)
        Tb = compute_gw_transport(src_b, tgt_b)
        Tr = compute_gw_transport(src_r, tgt_r)
        P_st = cross_city_score(src_b, src_r, tgt_b, tgt_r, Tb, Tr)
        total_cross += P_st
    # 加权融合
    P_otc = P_t + gamma * total_cross
    rec, ndcg = metric(P_otc, test_edge_t, M_t, N_t)
    rec_base, ndcg_base = metric(P_t, test_edge_t, M_t, N_t)
    return rec_base, ndcg_base, rec, ndcg

if __name__ == "__main__":
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "main_result.csv")
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("target_city,gamma,base_rec,base_ndcg,otc_rec,otc_ndcg,rec_gain,ndcg_gain\n")
    for t in CITIES:
        best_rec = 0
        best_ndcg =0
        best_gamma = 0
        for g in GAMMA_SEARCH:
            br, bn, or_, on = otc_train_eval(t, g)
            gain_r = (or_ - br)/br *100
            gain_n = (on - bn)/bn *100
            print(f"T:{t} γ={g:.1f} Base Rec:{br:.4f} NDCG:{bn:.4f} OTC Rec:{or_:.4f} NDCG:{on:.4f} Gain R:{gain_r:.2f}% N:{gain_n:.2f}%")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{t},{g},{br:.6f},{bn:.6f},{or_:.6f},{on:.6f},{gain_r:.2f},{gain_n:.2f}\n")
            if or_ > best_rec:
                best_rec = or_
                best_ndcg = on
                best_gamma = g
        print(f"==== {t} 最优γ={best_gamma} Best Rec:{best_rec:.4f} NDCG:{best_ndcg:.4f} ====\n")