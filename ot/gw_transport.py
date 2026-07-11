import ot
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GW_EPS = 1e-9
LOSS_FUNC = "square_loss"

def get_dist_mat(emb):
    """计算嵌入内部L2距离矩阵"""
    dist = np.sum(emb**2, axis=1, keepdims=True) + np.sum(emb**2, axis=1).T - 2 * emb @ emb.T
    return dist

def compute_gw_transport(src_emb, tgt_emb):
    """
    输入源/目标嵌入矩阵 numpy array
    返回GW最优传输矩阵 T: [n_src, n_tgt]
    """
    Cs = get_dist_mat(src_emb)
    Ct = get_dist_mat(tgt_emb)
    n_s, n_t = Cs.shape[0], Ct.shape[0]
    p = ot.unif(n_s)
    q = ot.unif(n_t)
    gw_loss, T = ot.gromov.gromov_wasserstein(
        Cs, Ct, p, q, loss_fun=LOSS_FUNC, epsilon=GW_EPS, verbose=False
    )
    return T

def project_emb(src_emb, T_st):
    """源嵌入经传输矩阵投影到目标空间"""
    proj = T_st.T @ src_emb
    return proj

def cross_city_score(src_b, src_r, tgt_b, tgt_r, Tb, Tr):
    """
    计算跨城推断得分 P^st
    src_b:源城市品牌嵌入 np [Ms, d]
    src_r:源城市区域嵌入 np [Ns, d]
    Tb:品牌传输 [Ms, Mt]
    Tr:区域传输 [Ns, Nt]
    return P_st [Mt, Nt]
    """
    proj_b = project_emb(src_b, Tb)
    proj_r = project_emb(src_r, Tr)
    P_st = proj_b @ proj_r.T
    return P_st