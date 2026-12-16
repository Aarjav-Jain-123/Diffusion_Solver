import numpy as np
import matplotlib.pyplot as plt


# ---------------- Inputs ----------------

temp_A = 373       # K, left boundary
temp_B = 473       # K, right boundary
length = 0.02      # m
n = 5              # number of nodes
k = 0.5            # W/m.K
s = 1e6            # W/m^3, heat generation

dx = length / n
x = (np.arange(n) + 0.5) * dx      # cell-centre positions (FIXED)
q = np.ones(n) * s                 # could be q = f(x) for non-uniform generation


# ---------------- Assemble system ----------------

A = np.zeros((n, n))
B = q * dx**2 / k

for i in range(n):
    A[i, i] = 2
    if i > 0:
        A[i, i - 1] = -1
    if i < n - 1:
        A[i, i + 1] = -1


# Boundary cells: Dirichlet BC is half a cell away -> coefficient 3, source 2*T_boundary

A[0, 0] = 3
A[-1, -1] = 3
B[0] += 2 * temp_A
B[-1] += 2 * temp_B

print(A)


# ---------------- Solve ----------------

T = np.linalg.solve(A, B)


# ---------------- Analytical solution (FIXED) ----------------

real_temp = temp_A + (temp_B - temp_A) * x / length + q * x * (length - x) / (2 * k)
print("A =\n", A)
print("B =", B)
print("Numerical : ", T)
print("Analytical : ", real_temp)


#----------------Error-------------------

T_C = T - 273   # Changing the units in Degree Celsius
exact_C = real_temp - 273    # Changing the units in Degree Celsius
percentage_error = (T_C - exact_C) / exact_C * 100
percentage_error = np.round(percentage_error, decimals=2)
print("Percentage Numerical Error : ",percentage_error)   


# ---------------- Plot ----------------

x_fine = np.linspace(0, length, 200)
T_exact_fine = temp_A + (temp_B - temp_A) * x_fine / length + s * x_fine * (length - x_fine) / (2 * k)
plt.figure(figsize=(8, 5))
plt.plot(x_fine, T_exact_fine, 'r-', label="Analytical")
plt.plot(x, T, 'bo--', label="Numerical (FVM)")
plt.xlabel("Position (m)")
plt.ylabel("Temperature (K)")
plt.title("Temperature Distribution")
plt.legend()
plt.grid(True)
plt.show()