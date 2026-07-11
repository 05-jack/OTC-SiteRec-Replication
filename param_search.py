from main_otc import otc_train_eval, CITIES
if __name__ == "__main__":
    gammas = [0.1,0.3,0.8,1.2,1.8,2.2,2.8,3.5,4.2,4.8]
    for t in CITIES:
        print(f"\n==== 参数扫描 目标城市 {t} ====")
        for g in gammas:
            br,bn,or_,on = otc_train_eval(t,g)
            gr = (or_-br)/br*100
            gn = (on-bn)/bn*100
            print(f"γ={g:.2f} Rec增益 {gr:.2f}% NDCG增益 {gn:.2f}%")