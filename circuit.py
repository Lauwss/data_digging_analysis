import numpy as np

# 系数矩阵 A
A = np.array([[1/2+1/8, -1/8, 0],
              [-1/8, 1/8+1/40+1/10, -1/10],
              [0, -0, 1]])

# 常数矩阵 B
B = np.array([-3, 0, 0])

# 解方程
solution = np.linalg.solve(A, B)

# 输出解
print("方程组的解是：x = {}, y = {}, z = {}".format(solution[0], solution[1], solution[2]))
