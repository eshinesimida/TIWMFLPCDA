import numpy as np
CC=np.loadtxt(r"circRNA_SMF-D1.txt", dtype = float)
DD = np.loadtxt(r"disease_SMF-D1.txt", dtype = float)
Y = np.loadtxt(r"association-R1.txt", dtype=float)
print(Y.shape, np.sum(Y==1))
circRNA_disease_k = np.loadtxt(r"known-D1.txt", dtype = int)
circRNA_disease_uk = np.loadtxt(r"unknown-D1.txt",dtype =int)

def structured_mf(Y, CC, DD, k=50, alpha=0.1, beta1=0.1, beta2=0.1,
                  lr=0.001, max_iter=10000, tol=1e-6, verbose=True):
    """
    多正则化矩阵分解函数

    参数:
    Y : (m,n)     目标矩阵
    CC : (m,m)    circRNA相似矩阵
    DD : (n,n)    疾病相似矩阵
    Wc : (m,m)    circRNA权重矩阵
    Wd : (n,n)    疾病权重矩阵
    k : int       潜在因子维度
    alpha : float Tikhonov正则化系数
    beta1 : float circRNA结构正则化系数
    beta2 : float 疾病结构正则化系数
    """
    m, n = Y.shape
    np.random.seed(42)

    # 初始化潜在矩阵 (Kaiming初始化)
    A = np.random.randn(m, k) * np.sqrt(2. / k)
    B = np.random.randn(n, k) * np.sqrt(2. / k)

    # 预计算加权相似矩阵
    Wc_CC = CC
    Wd_DD = DD

    # 优化循环
    for epoch in range(max_iter):
        # ======== 前向计算 ========
        Y_pred = A @ B.T
        AA_T = A @ A.T
        BB_T = B @ B.T

        # ======== 梯度计算 ========
        # 1. 重建误差梯度
        grad_A_recon = -2 * (Y - Y_pred) @ B
        grad_B_recon = -2 * (Y - Y_pred).T @ A

        # 2. Tikhonov正则化梯度
        grad_A_tikh = 2 * alpha * A
        grad_B_tikh = 2 * alpha * B

        # 3. 结构正则化梯度
        grad_A_struct = 4 * beta1 * (AA_T - Wc_CC) @ A
        grad_B_struct = 4 * beta2 * (BB_T - Wd_DD) @ B

        # ======== 合并梯度 ========
        total_grad_A = grad_A_recon + grad_A_tikh + grad_A_struct
        total_grad_B = grad_B_recon + grad_B_tikh + grad_B_struct

        # ======== 参数更新 ========
        A -= lr * total_grad_A
        B -= lr * total_grad_B

        # ======== 收敛监测 ========
        if epoch % 100 == 0:
            # 计算各项损失
            recon_loss = np.linalg.norm(Y - Y_pred, 'fro') ** 2
            tikh_loss = alpha * (np.linalg.norm(A) ** 2 + np.linalg.norm(B) ** 2)
            struct_loss = beta1 * np.linalg.norm(AA_T - Wc_CC) ** 2 + beta2 * np.linalg.norm(BB_T - Wd_DD) ** 2
            total_loss = recon_loss + tikh_loss + struct_loss

            # 梯度范数
            grad_norm = np.sqrt(np.sum(total_grad_A ** 2) + np.sum(total_grad_B ** 2))

            if verbose:
                print(f"Iter {epoch:4d} | Loss: {total_loss:.2e} | Grad: {grad_norm:.2e}")

            if grad_norm < tol:
                if verbose:
                    print(f"收敛于第 {epoch} 次迭代")
                break

    return A, B


# ======================== 使用示例 ========================
if __name__ == "__main__":
    # 生成模拟数据

    #Y = np.random.randn(m, n)
    Y = np.loadtxt(r"association-R1.txt", dtype=float)
    k =  50
    # 构建相似矩阵和权重矩阵
    CC = np.loadtxt(r"circRNA_SMF-D1.txt", dtype=float)
    DD = np.loadtxt(r"disease_SMF-D1.txt", dtype=float)
    #CC = np.corrcoef(np.random.randn(m, 50))  # 随机circRNA相似性
    #DD = np.corrcoef(np.random.randn(n, 30))  # 随机疾病相似性
    #Wc = np.eye(m) + 0.1 * np.random.randn(m, m)  # 对角优势权重矩阵
    #Wd = np.eye(n) + 0.1 * np.random.randn(n, n)

    # 运行分解
    A, B = structured_mf(Y, CC, DD,
                         k=k, alpha=0.1, beta1=0.5, beta2=0.5,
                         lr=0.001, max_iter=2000)

    # 验证维度
    print(f"A矩阵维度: {A.shape}")  # 应输出 (100,50)
    print(f"B矩阵维度: {B.shape}")  # 应输出 (80,50)
    Y_S = A@ B.T
    print(np.sum(Y_S > 0.4))
    print( Y_S.shape)
    #Y_S1 = Y_S > 0.4
    Y_S1 = Y_S
    CC1 = A@A.T
    DD1 = B@B.T
    print(CC1.shape,DD1.shape)
    np.savetxt('circRNA_CC-D1.txt', CC1, fmt='%6f', delimiter='\t')
    np.savetxt('disease_DD-D1.txt', DD1, fmt='%6f', delimiter='\t')
    np.savetxt('association-R2.txt', Y_S1, fmt='%6f', delimiter='\t')