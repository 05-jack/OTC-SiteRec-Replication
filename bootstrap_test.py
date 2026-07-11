import numpy as np
import torch
from main_otc import otc_train_eval, metric, load_city_emb
CITIES = ["Chicago", "NYC", "Singapore", "Tokyo"]
BOOT_TIMES = 50
ALPHA = 0.05

def bootstrap_sample(test_edge, M, N):
    """有放回重采样测试边"""
    u, v = test_edge
    total = len(u)
    idx = np.random.randint(0, total, size=total)
    return u[idx], v[idx]

def calc_ci(arr):
    arr = np.sort(arr)
    low = int(BOOT_TIMES * ALPHA /2)
    high = int(BOOT_TIMES * (1 - ALPHA/2))
    return arr[low], arr[high]

if __name__ == "__main__":
    for t in CITIES:
        gamma = 1.5
        br, bn, or_, on = otc_train_eval(t, gamma)
        tgt_b, tgt_r = load_city_emb(t)
        data_t = torch.load(f"./data/processed/{t}/data.pt")
        M_t, N_t = data_t["M"], data_t["N"]
        test_u_all, test_v_all = data_t["test_edge"]
        rec_base_list = []
        rec_otc_list = []
        for _ in range(BOOT_TIMES):
            su, sv = bootstrap_sample((test_u_all, test_v_all), M_t, N_t)
            P_t = tgt_b @ tgt_r.T
            rb, nb = metric(P_t, (su, sv), M_t, N_t)
            rec_base_list.append(rb)
            # OTC分数
            srcs = [c for c in CITIES if c != t]
            cross = np.zeros_like(P_t)
            from ot.gw_transport import compute_gw_transport, cross_city_score
            for s in srcs:
                sb, sr = load_city_emb(s)
                Tb = compute_gw_transport(sb, tgt_b)
                Tr = compute_gw_transport(sr, tgt_r)
                P_st = cross_city_score(sb, sr, tgt_b, tgt_r, Tb, Tr)
                cross += P_st
            P_otc = P_t + gamma * cross
            ro, no = metric(P_otc, (su, sv), M_t, N_t)
            rec_otc_list.append(ro)
        # 95%置信区间
        base_low, base_high = calc_ci(np.array(rec_base_list))
        otc_low, otc_high = calc_ci(np.array(rec_otc_list))
        print(f"\n城市 {t} Bootstrap 50次采样结果")
        print(f"基线Rec 95%CI: [{base_low:.4f}, {base_high:.4f}]")
        print(f"OTC Rec 95%CI: [{otc_low:.4f}, {otc_high}]")
        if otc_low > base_high:
            print("结论：OTC存在统计显著正向提升")
        else:
            print("结论：置信区间重叠，无统计显著提升")