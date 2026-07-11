import numpy as np
import os
from ot.gw_transport import compute_gw_transport, cross_city_score
from main_otc import load_city_emb, get_original_score, metric
CITIES = ["Chicago", "NYC", "Singapore", "Tokyo"]
BEST_GAMMA = {"Chicago":1.5, "NYC":2.0, "Singapore":1.0, "Tokyo":1.5}

def ablation_run(target_city, mode):
    """mode: full / only_brand / only_region"""
    gamma = BEST_GAMMA[target_city]
    tgt_b, tgt_r = load_city_emb(target_city)
    data_t = torch.load(f"./data/processed/{target_city}/data.pt")
    M_t, N_t = data_t["M"], data_t["N"]
    test_edge_t = data_t["test_edge"]
    P_t = get_original_score(tgt_b, tgt_r)
    cross = np.zeros_like(P_t)
    srcs = [c for c in CITIES if c != target_city]
    for s in srcs:
        sb, sr = load_city_emb(s)
        Tb = compute_gw_transport(sb, tgt_b)
        Tr = compute_gw_transport(sr, tgt_r)
        if mode == "only_brand":
            proj_b = Tb.T @ sb
            cross += proj_b @ tgt_r.T
        elif mode == "only_region":
            proj_r = Tr.T @ sr
            cross += tgt_b @ proj_r.T
        elif mode == "full":
            P_st = cross_city_score(sb, sr, tgt_b, Tb, Tr)
            cross += P_st
    P_final = P_t + gamma * cross
    rec, ndcg = metric(P_final, test_edge_t, M_t, N_t)
    base_rec, base_ndcg = metric(P_t, test_edge_t, M_t, N_t)
    return base_rec, base_ndcg, rec, ndcg

if __name__ == "__main__":
    log = "./logs/ablation.csv"
    with open(log, "w") as f:
        f.write("city,mode,base_rec,base_ndcg,otc_rec,otc_ndcg\n")
    for t in CITIES:
        br, bn, r1, n1 = ablation_run(t, "only_region")
        br, bn, r2, n2 = ablation_run(t, "only_brand")
        br, bn, r3, n3 = ablation_run(t, "full")
        print(f"城市{t} 基线 Rec:{br:.4f} NDCG:{bn:.4f}")
        print(f"仅区域GW Rec:{r1:.4f} NDCG:{n1:.4f}")
        print(f"仅品牌GW Rec:{r2:.4f} NDCG:{n2:.4f}")
        print(f"完整双GW Rec:{r3:.4f} NDCG:{n3:.4f}\n")
        with open(log, "a") as f:
            f.write(f"{t},base,{br},{bn},-, -\n")
            f.write(f"{t},only_region,{br},{bn},{r1},{n1}\n")
            f.write(f"{t},only_brand,{br},{bn},{r2},{n2}\n")
            f.write(f"{t},full,{br},{bn},{r3},{n3}\n")