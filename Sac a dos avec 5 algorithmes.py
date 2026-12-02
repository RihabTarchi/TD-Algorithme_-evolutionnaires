import math
import random
import statistics
import time

# --------------------------------------------------------------------------
# Donnees (EXEMPLE)
# --------------------------------------------------------------------------
POIDS = [12, 7, 11, 8, 9, 6, 5, 14, 3, 10, 4, 13]     
UTILITES = [24, 13, 23, 15, 16, 11, 9, 28, 5, 19, 8, 25]  
CAPACITE = 45                                           
N = len(POIDS)
PENALITE = 5         
CPT = {"eval": 0}


# --------------------------------------------------------------------------
# Outils communs
# --------------------------------------------------------------------------
def poids_total(x):
    return sum(p for xi, p in zip(x, POIDS) if xi)


def utilite_totale(x):
    return sum(u for xi, u in zip(x, UTILITES) if xi)


def faisable(x):
    return poids_total(x) <= CAPACITE


def fitness(x):
    """A MAXIMISER. Solution faisable : utilite. Sinon : utilite - penalite * exces (>= 0)."""
    CPT["eval"] += 1
    exces = poids_total(x) - CAPACITE
    z = utilite_totale(x)
    return z if exces <= 0 else max(0, z - PENALITE * exces)


def solution_aleatoire():
    return [random.randint(0, 1) for _ in range(N)]


def roulette(elements, poids):
    r = random.random() * sum(poids)
    cumul = 0.0
    for e, p in zip(elements, poids):
        cumul += p
        if r <= cumul:
            return e
    return elements[-1]


def meilleure_faisable(candidats):
    """Parmi des solutions, retourne la meilleure FAISABLE (None si aucune)."""
    ok = [x for x in candidats if faisable(x)]
    return max(ok, key=utilite_totale) if ok else None


# ==========================================================================
# 1) ALGORITHME GENETIQUE 
# ==========================================================================
def algorithme_genetique(taille_pop=40, generations=100, pc=0.8, pm=0.02, nb_elites=2):
    pop = [solution_aleatoire() for _ in range(taille_pop)]
    meilleur = None
    for _ in range(generations):
        fits = [fitness(x) for x in pop]
        cand = meilleure_faisable(pop + ([meilleur] if meilleur else []))
        if cand:
            meilleur = cand[:]
        ordre = sorted(range(taille_pop), key=lambda i: fits[i], reverse=True)
        nouvelle = [pop[i][:] for i in ordre[:nb_elites]]                
        poids_sel = [f + 1e-6 for f in fits]
        while len(nouvelle) < taille_pop:
            p1, p2 = roulette(pop, poids_sel)[:], roulette(pop, poids_sel)[:]
            if random.random() < pc:                                     
                pt = random.randint(1, N - 1)
                e1, e2 = p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
            else:
                e1, e2 = p1, p2
            for e in (e1, e2):
                for i in range(N):                                       
                    if random.random() < pm:
                        e[i] = 1 - e[i]
                if len(nouvelle) < taille_pop:
                    nouvelle.append(e)
        pop = nouvelle
    return meilleur, utilite_totale(meilleur)


# ==========================================================================
# 2) RECUIT SIMULE  
# ==========================================================================
def recuit_simule(T0=30.0, alpha=0.95, T_min=0.05, palier=30):
    courant = solution_aleatoire()
    f_c = fitness(courant)
    meilleur = courant[:] if faisable(courant) else None
    T = T0
    while T > T_min:
        for _ in range(palier):
            v = courant[:]
            i = random.randrange(N)
            v[i] = 1 - v[i]
            f_v = fitness(v)
            delta = f_v - f_c
            if delta >= 0 or random.random() < math.exp(delta / T):
                courant, f_c = v, f_v
                if faisable(courant) and (meilleur is None or
                                          utilite_totale(courant) > utilite_totale(meilleur)):
                    meilleur = courant[:]
        T *= alpha                                                   
    meilleur = meilleur or [0] * N
    return meilleur, utilite_totale(meilleur)


# ==========================================================================
# 3) RECHERCHE TABOU  
# ==========================================================================
def recherche_tabou(nb_iter=40, duree_tabou=8):
   
    courant = solution_aleatoire()
    meilleur = courant[:] if faisable(courant) else [0] * N
    z_best = utilite_totale(meilleur)
    tabou = {}                                                          
    for it in range(nb_iter):
        candidats = []
        mouvements = [(i,) for i in range(N)]
        mouvements += [(i, j) for i in range(N) for j in range(N) if courant[i] == 0 and courant[j] == 1]
        for mv in mouvements:
            v = courant[:]
            for i in mv:
                v[i] = 1 - v[i]
            f_v = fitness(v)
            aspire = faisable(v) and utilite_totale(v) > z_best
            if any(tabou.get(i, -1) > it for i in mv) and not aspire:    
                continue
            candidats.append((f_v, random.random(), mv, v))
        if not candidats:
            continue
        f_v, _, mv, v = max(candidats, key=lambda c: (c[0], c[1]))       
        for i in mv:
            tabou[i] = it + duree_tabou
        courant = v
        if faisable(courant) and utilite_totale(courant) > z_best:
            meilleur, z_best = courant[:], utilite_totale(courant)
    return meilleur, z_best


# ==========================================================================
# 4) COLONIES DE FOURMIS (ACO)
# ==========================================================================
def aco(nb_fourmis=20, nb_iter=40, alpha=1.0, beta=2.0, rho=0.3, Q=1.0):
    tau = [1.0] * N
    eta = [UTILITES[i] / POIDS[i] for i in range(N)]
    meilleur, z_best = [0] * N, 0
    for _ in range(nb_iter):
        solutions = []
        for _ in range(nb_fourmis):
            x, reste = [0] * N, CAPACITE
            while True:
                cand = [i for i in range(N) if not x[i] and POIDS[i] <= reste]
                if not cand:
                    break
                poids = [tau[i] ** alpha * eta[i] ** beta for i in cand]
                i = roulette(cand, poids)
                x[i] = 1
                reste -= POIDS[i]
            z = fitness(x)
            solutions.append((x, z))
            if z > z_best:
                meilleur, z_best = x[:], z
        tau = [max(0.01, t * (1 - rho)) for t in tau]                    
        for x, z in solutions:                                          
            for i in range(N):
                if x[i]:
                    tau[i] += Q * z / max(1, z_best)
    return meilleur, z_best


# ==========================================================================
# 5) ESSAIM DE PARTICULES BINAIRE (PSO discret de Kennedy & Eberhart)
# ==========================================================================
def pso(nb_part=30, nb_iter=80, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax=4.0):
    sigmoid = lambda v: 1.0 / (1.0 + math.exp(-v))
    X = [solution_aleatoire() for _ in range(nb_part)]
    V = [[random.uniform(-vmax, vmax) for _ in range(N)] for _ in range(nb_part)]
    P = [x[:] for x in X]
    fP = [fitness(x) for x in X]
    g = max(range(nb_part), key=lambda i: fP[i])
    G, fG = P[g][:], fP[g]
    meilleur = meilleure_faisable(P) or [0] * N
    for t in range(nb_iter):
        w = w_max - (w_max - w_min) * t / nb_iter                        
        for i in range(nb_part):
            for d in range(N):
                r1, r2 = random.random(), random.random()
                v = w * V[i][d] + c1 * r1 * (P[i][d] - X[i][d]) + c2 * r2 * (G[d] - X[i][d])
                V[i][d] = max(-vmax, min(vmax, v))
                X[i][d] = 1 if random.random() < sigmoid(V[i][d]) else 0
            f = fitness(X[i])
            if f > fP[i]:                                                
                P[i], fP[i] = X[i][:], f
                if f > fG:                                              
                    G, fG = X[i][:], f
            if faisable(X[i]) and utilite_totale(X[i]) > utilite_totale(meilleur):
                meilleur = X[i][:]
    return meilleur, utilite_totale(meilleur)


# --------------------------------------------------------------------------
# Optimum exact 
# --------------------------------------------------------------------------
def optimum_dp():
    dp = [[0] * (CAPACITE + 1) for _ in range(N + 1)]
    for i in range(1, N + 1):
        p, u = POIDS[i - 1], UTILITES[i - 1]
        for c in range(CAPACITE + 1):
            dp[i][c] = dp[i - 1][c]
            if c >= p and dp[i - 1][c - p] + u > dp[i][c]:
                dp[i][c] = dp[i - 1][c - p] + u
    x, c = [0] * N, CAPACITE
    for i in range(N, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            x[i - 1] = 1
            c -= POIDS[i - 1]
    return x, dp[N][CAPACITE]


def afficher(x):
    objets = [i + 1 for i in range(N) if x[i]]
    print("  Vecteur x :", x)
    print("  Objets retenus :", objets)
    print(f"  Poids total : {poids_total(x)} / {CAPACITE}   |   Utilite totale z = {utilite_totale(x)}")


ALGOS = [("Genetique", algorithme_genetique), ("Recuit simule", recuit_simule),
         ("Tabou", recherche_tabou), ("ACO", aco), ("PSO", pso)]

if __name__ == "__main__":
    print("Objets (i : poids, utilite, rapport u/p) :")
    for i in range(N):
        print(f"  {i+1:2d} : p = {POIDS[i]:2d}, u = {UTILITES[i]:2d}, u/p = {UTILITES[i]/POIDS[i]:.2f}")
    print(f"Capacite C = {CAPACITE} | espace de recherche : 2^{N} = {2**N} solutions\n")

    print("=== Optimum exact (programmation dynamique) ===")
    x_opt, z_opt = optimum_dp()
    afficher(x_opt)

    print("\n=== UNE execution de chaque algorithme (graine 42) ===")
    for nom, fct in ALGOS:
        random.seed(42)
        CPT["eval"] = 0
        x, z = fct()
        print(f"\n--- {nom} | evaluations = {CPT['eval']} ---")
        afficher(x)

    print("\n=== Comparaison sur 30 executions ===")
    print(f"{'Methode':<15}| moyenne | pire | optimum trouve | evaluations moy.")
    for nom, fct in ALGOS:
        res, evals = [], 0
        for s in range(30):
            random.seed(s)
            CPT["eval"] = 0
            x, z = fct()
            assert faisable(x), "solution non faisable !"
            res.append(z)
            evals += CPT["eval"]
        trouve = sum(1 for r in res if r == z_opt)
        print(f"{nom:<15}| {statistics.mean(res):7.2f} | {min(res):4d} | {trouve:2d}/30          | {evals // 30}")