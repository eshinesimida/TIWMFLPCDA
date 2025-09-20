import numpy as np
from scipy.sparse.linalg import svds


CC=np.loadtxt(r"circRNA_SMF-D1.txt", dtype = float)
DD = np.loadtxt(r"disease_SMF-D1.txt", dtype = float)
Y = np.loadtxt(r"association1.txt", dtype=float)
print(Y.shape, np.sum(Y==1))
circRNA_disease_k = np.loadtxt(r"known-D1.txt", dtype = int)
circRNA_disease_uk = np.loadtxt(r"unknown-D1.txt",dtype =int)

import numpy as np
from scipy.sparse.linalg import svds


def tikhonov_mf(Y, k=50, lambda_=0.1, max_iter=100, tol=1e-6):
    # 动态调整k不超过矩阵秩
    k = min(k, min(Y.shape) - 1)

    # SVD初始化
    try:
        U, s, Vt = svds(Y.astype(float), k=k)
    except ValueError as e:
        print(f"SVD失败，调整k值: {e}")
        k = min(Y.shape) // 2
        U, s, Vt = svds(Y.astype(float), k=k)

    S_sqrt = np.diag(np.sqrt(s))

    # 确保维度正确
    A = U @ S_sqrt
    B = Vt.T @ S_sqrt  # 注意：Vt.T的形状为(n, k)

    # 交替优化
    for i in range(max_iter):
        # 更新A
        BtB = B.T @ B
        reg_matrix = BtB + lambda_ * np.eye(k)
        YB = Y @ B
        A_new = np.linalg.solve(reg_matrix, YB.T).T

        # 更新B
        AtA = A_new.T @ A_new
        reg_matrix = AtA + lambda_ * np.eye(k)
        YTA = Y.T @ A_new
        B_new = np.linalg.solve(reg_matrix, YTA.T).T

        # 收敛判断
        if np.linalg.norm(A - A_new) < tol:
            break
        A, B = A_new, B_new

    return A, B


# ======================== 使用示例 ========================
if __name__ == "__main__":
    # 生成模拟数据
    np.random.seed(42)
    #m, n, k = 100, 50, 30
    #Y = np.random.randn(m, k) @ np.random.randn(k, n)  # 低秩矩阵
    Y = np.loadtxt(r"association1.txt", dtype=float)
    # 添加噪声

    print(Y.shape)

    # 执行分解
    A, B = tikhonov_mf(Y, k=60, lambda_=0.5)
    print(A.shape)
    print(B.shape)

    # 评估重建误差
    reconstruction_error = np.linalg.norm(Y - A @ B.T)
    reg_term = 0.5 * (np.linalg.norm(A) ** 2 + np.linalg.norm(B) ** 2)
    print(f"总目标函数值: {reconstruction_error ** 2 + reg_term:.2f}")
    Y_R = A @ B.T
    #print(Y_R)
    print(Y.shape, Y_R.shape)
    #print(np.sum(Y_R > 0.5))
    #Y_R1 = Y_R > 0.5
    Y_R1 = Y_R
    np.savetxt('association-R1.txt', Y_R1, fmt='%6f', delimiter='\t')