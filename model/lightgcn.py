import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.nn import LGConv
import numpy as np
from tqdm import tqdm
import os

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMB_DIM = 64
LAYER_NUM = 2
LR = 0.001
LAMBDA = 1e-4
EPOCHS = 100
PATIENT = 10

class LightGCN(nn.Module):
    def __init__(self, num_brand, num_region, emb_dim, layers):
        super().__init__()
        self.M = num_brand
        self.N = num_region
        self.emb_dim = emb_dim
        self.total = self.M + self.N
        self.embedding = nn.Embedding(self.total, emb_dim)
        self.convs = nn.ModuleList([LGConv() for _ in range(layers)])
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, edge_index):
        x = self.embedding.weight
        xs = [x]
        for conv in self.convs:
            x = conv(x, edge_index)
            xs.append(x)
        out = torch.stack(xs, dim=0).mean(dim=0)
        brand_emb = out[:self.M]
        region_emb = out[self.M:]
        return brand_emb, region_emb

    def predict(self, b_emb, r_emb):
        return torch.matmul(b_emb, r_emb.T)

def bpr_loss(pos_score, neg_score, params, lam):
    loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
    reg = 0
    for p in params:
        reg += torch.sum(p **2)
    loss += lam * reg
    return loss

def sample_neg(edge, M, N):
    """负采样：每个品牌随机采样未交互区域"""
    pos_u, pos_v = edge
    pos_set = set(zip(pos_u.cpu().numpy(), pos_v.cpu().numpy()))
    neg_v = []
    for u in pos_u:
        while True:
            v = torch.randint(0, N, (1,)).item()
            if (u.item(), v) not in pos_set:
                neg_v.append(v)
                break
    return torch.LongTensor(neg_v).to(DEVICE)

def train_single_city(city):
    data_path = f"./data/processed/{city}/data.pt"
    data = torch.load(data_path)
    M, N = data["M"], data["N"]
    train_edge = data["train_edge"].to(DEVICE)
    val_edge = data["val_edge"].to(DEVICE)
    # 拼接二部图节点：品牌0~M-1，区域M~M+N-1
    train_edge[1] += M
    val_edge[1] += M
    model = LightGCN(M, N, EMB_DIM, LAYER_NUM).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    best_val_loss = 1e9
    patient_cnt = 0
    save_root = f"./ckpt/{city}"
    os.makedirs(save_root, exist_ok=True)
    emb_save = os.path.join(save_root, "emb.pt")
    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad()
        b_emb, r_emb = model(train_edge)
        pos_u, pos_v = train_edge
        pos_v_raw = pos_v - M
        pos_score = (b_emb[pos_u] * r_emb[pos_v_raw]).sum(dim=1)
        neg_v_raw = sample_neg(train_edge, M, N)
        neg_score = (b_emb[pos_u] * r_emb[neg_v_raw]).sum(dim=1)
        loss = bpr_loss(pos_score, neg_score, model.parameters(), LAMBDA)
        loss.backward()
        opt.step()
        # 验证
        model.eval()
        with torch.no_grad():
            val_b, val_r = model(val_edge)
            val_u, val_v = val_edge
            val_v_raw = val_v - M
            val_pos = (val_b[val_u] * val_r[val_v_raw]).sum(dim=1)
            val_neg_v = sample_neg(val_edge, M, N)
            val_neg = (val_b[val_u] * val_r[val_neg_v]).sum(dim=1)
            val_loss = bpr_loss(val_pos, val_neg, model.parameters(), LAMBDA)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patient_cnt = 0
            torch.save({"b_emb":b_emb.cpu(), "r_emb":r_emb.cpu()}, emb_save)
        else:
            patient_cnt +=1
            if patient_cnt >= PATIENT:
                print(f"{city} 早停 epoch {epoch}")
                break
        if epoch %10 ==0:
            print(f"{city} Epoch{epoch:3d} TrainLoss:{loss:.4f} ValLoss:{val_loss:.4f}")
    print(f"{city} 训练完成，嵌入保存 {emb_save}\n")

if __name__ == "__main__":
    cities = ["Chicago", "NYC", "Singapore", "Tokyo"]
    for c in cities:
        train_single_city(c)