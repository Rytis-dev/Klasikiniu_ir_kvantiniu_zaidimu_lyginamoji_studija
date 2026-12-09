import numpy as np


A = np.array([[3, 0],
              [5, 1]], dtype=float)
B = np.array([[3, 5],
              [0, 1]], dtype=float)


D = np.array([[0, 1],
              [-1, 0]], dtype=complex)
DD = np.kron(D, D)


def J(gamma):
    x = gamma / 2
    return np.cos(x) * np.eye(4) + 1j * np.sin(x) * DD


def U(theta, phi):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(1j * phi) * c, s],
                     [-s, np.exp(-1j * phi) * c]])


def payoffs(gamma, UA, UB):
    Jg = J(gamma)
    psi0 = np.array([1, 0, 0, 0], dtype=complex)           # |00>
    psi_f = Jg.conj().T @ np.kron(UA, UB) @ Jg @ psi0
    p = np.abs(psi_f) ** 2
    p = p.reshape(2, 2)
    return np.sum(A * p), np.sum(B * p)


def make_grid(n):
    thetas = np.linspace(0, np.pi, n)
    phis = np.linspace(0, np.pi / 2, n)
    return [(t, p) for t in thetas for p in phis]


def find_candidates(gamma, strategies, eps=1e-9):

    n = len(strategies)
    ops = [U(t, p) for (t, p) in strategies]

    uA_mat = np.zeros((n, n))
    uB_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            uA_mat[i, j], uB_mat[i, j] = payoffs(gamma, ops[i], ops[j])

    best_A = uA_mat.max(axis=0)          # ilgis n (pagal j)

    best_B = uB_mat.max(axis=1)          # ilgis n (pagal i)

    candidates = {}
    for i in range(n):
        for j in range(n):
            gain_A = best_A[j] - uA_mat[i, j]
            gain_B = best_B[i] - uB_mat[i, j]
            rho = max(gain_A, gain_B)
            if rho <= eps:
                key = tuple(np.round(np.concatenate([ops[i].ravel(), ops[j].ravel()]), 6))
                if key not in candidates:
                    candidates[key] = (strategies[i], strategies[j],
                                       uA_mat[i, j], uB_mat[i, j], rho)
    return list(candidates.values())

def save_to_txt(rows, filename):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("gamma  | A: theta  phi   | B: theta  phi   | uA     uB    | rho\n")
        f.write("---------------------------------------------------------------\n")
        for r in rows:
            gamma, thA, phA, thB, phB, uA, uB, rho, n_grid = r
            f.write(f"{gamma:.4f} | A: {thA:.3f}  {phA:.3f} | B: {thB:.3f}  {phB:.3f} "
                    f"| {uA:.3f}  {uB:.3f} | {rho:.1e}\n")
        f.write("---------------------------------------------------------------\n")
        f.write(f"Strategijų tinklelis: {int(rows[0][8])}x{int(rows[0][8])} kiekvienam žaidėjui\n")
            
def run_k1(n_gamma=21, n_grid=11, eps=1e-9, out_txt="k1_rezultatai.txt"):
    gammas = np.linspace(0, np.pi / 2, n_gamma)
    strategies = make_grid(n_grid)

    C = np.eye(2, dtype=complex)
    for g in (0.0, 0.7, np.pi / 2):
        assert np.allclose(payoffs(g, C, C), (3, 3))
        assert np.allclose(payoffs(g, C, D), (0, 5))
        assert np.allclose(payoffs(g, D, C), (5, 0))
        assert np.allclose(payoffs(g, D, D), (1, 1))
    print("Klasikinių veiksmų patikra praėjo.\n")

    rows = []
    for g in gammas:
        cands = find_candidates(g, strategies, eps)
        #print(f"gamma = {g:.4f}  ->  kandidatų: {len(cands)}")
        for (sA, sB, uA, uB, rho) in cands:
           # print(f"    A: θ={sA[0]:.3f} φ={sA[1]:.3f} | B: θ={sB[0]:.3f} φ={sB[1]:.3f}"
           #      f" | uA={uA:.3f} uB={uB:.3f}")
            rows.append([g, sA[0], sA[1], sB[0], sB[1], uA, uB, rho, n_grid])

    save_to_txt(rows, out_txt)
    print(f"\nRezultatai išsaugoti: {out_txt}")
    return np.array(rows)


def plot_k1(rows, out_png="k1_grafikas.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.scatter(rows[:, 0], rows[:, 5], label="uA", marker="o")
    plt.scatter(rows[:, 0], rows[:, 6], label="uB", marker="x")
    plt.xlabel("γ")
    plt.ylabel("laimėjimas kandidate")
    plt.title("Kalinio dilema, apribota strategijų aibė, tinklelis 11×11")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Grafikas išsaugotas: {out_png}")


if __name__ == "__main__":
    rez = run_k1(n_gamma=21, n_grid=11)
    plot_k1(rez)
