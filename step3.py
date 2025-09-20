import numpy as np

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    recall_score,
    f1_score,
    precision_score,
    precision_recall_curve,
    auc
)

def label_propagation(S, F_init, theta=0.8, max_iter=100, tol=1e-6):
    """
    标签传播算法 (对应公式21)

    参数:
    S : np.ndarray       # 归一化后的相似性矩阵 (n×n)
    F_init : np.ndarray  # 初始关联矩阵 (n×m)
    theta : float        # 传播衰减因子

    返回:
    F : 传播后的关联矩阵 (n×m)
    """
    F = F_init.copy()
    for _ in range(max_iter):
        F_new = theta * S @ F + (1 - theta) * F_init / 2
        delta = np.linalg.norm(F_new - F)
        if delta < tol:
            break
        F = F_new
    return F


def integrated_prediction(F_c, F_d, eta=0.5):
    """最终预测矩阵融合 (对应公式22)"""
    return eta * F_c + (1 - eta) * F_d


# ======================== 完整工作流程示例 ========================
if __name__ == "__main__":
    # 生成模拟数据
    np.random.seed(42)


    # 1. 原始相似性矩阵和初始关联矩阵
    CC = np.loadtxt(r"circRNA_SMF-D1.txt", dtype=float)
    DD = np.loadtxt(r"disease_SMF-D1.txt", dtype=float)
    CC1 = np.loadtxt(r"circRNA_CC-D1.txt", dtype=float)
    DD1 = np.loadtxt(r"disease_DD-D1.txt", dtype=float)
    Y = np.loadtxt(r"association1.txt", dtype=float)
    print(Y.shape)
    #Y_R2 = np.loadtxt(r"association-R2.txt", dtype=float)
    Y_R1 = np.loadtxt(r"association-R1.txt", dtype=float)
    Y_R = Y_R1

    m, n = Y.shape
    F_init = np.random.rand(m, n)  # 初始关联矩阵

    #F_init = 0.5*(Y+Y_R)
    F_init=Y_R


    # 2. 归一化相似性矩阵 (对应CC̄和DD̄)
    CC_norm = 0.5*(CC+CC1)
    DD_norm = 0.5*(DD+DD1)

    # 3. 双空间标签传播
    #theta = 0.1  # 传播衰减因子
    theta=0.1
    F_c = label_propagation(CC_norm, F_init, theta=theta)
    F_d = label_propagation(DD_norm, F_init.T, theta=theta).T  # 注意转置

    # 4. 结果融合
    eta = 0.5  # 平衡超参数
    F_final = integrated_prediction(F_c, F_d, eta=eta)

    # 5. 结果验证
    print("预测矩阵示例:")
    print(F_final, F_final.shape)
    np.savetxt('prediction.txt', F_final, fmt='%6f', delimiter='\t')

    # 评估指标 (示例使用AUC)
    from sklearn.metrics import roc_auc_score

    # 假设存在真实标签矩阵Y_true
    Y_true = (Y > 0).astype(int)  # 随机生成二值标签
    print(F_final.flatten())
    print(Y_true.flatten())
    #print(np.sum(F_final > 0.4))
    F_final1 = (F_final > 0.05).astype(int)
    print("AUC:", roc_auc_score(Y_true.flatten(), F_final.flatten()))
    acc = accuracy_score(Y_true.flatten(), F_final1.flatten())
    print('ACC:',acc)
    aupr = average_precision_score(Y_true.flatten(), F_final1.flatten())
    print('AUPR:',aupr)
    recall = recall_score(Y_true.flatten(), F_final1.flatten())
    print('Recall:', recall)
    f1 = f1_score(Y_true.flatten(), F_final1.flatten())
    print('F1:',f1)
    precision = precision_score(Y_true.flatten(), F_final1.flatten())
    print('pre:',precision)