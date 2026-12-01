import random
import math
import time
from math import comb

N = 5
K = 10
CPT = {"eval": 0}


# ---------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------
def violations(sol):
    CPT["eval"] += 1
    lignes, cols = [0] * N, [0] * N
    for c in sol:
        lignes[c // N] += 1
        cols[c % N] += 1
    return sum(x % 2 for x in lignes) + sum(x % 2 for x in cols)


def creer_solution():
    return random.sample(range(N * N), K)


def voisin(sol):
    """Voisinage : deplacer un jeton vers une case libre."""
    v = sol[:]
    libres = [c for c in range(N * N) if c not in v]
    v[random.randrange(K)] = random.choice(libres)
    return v


def roulette(elements, poids):
    total = sum(poids)
    r = random.random() * total
    cumul = 0.0
    for e, p in zip(elements, poids):
        cumul += p
        if r <= cumul:
            return e
    return elements[-1]


def afficher(sol):
    g = [["." for _ in range(N)] for _ in range(N)]
    for c in sol:
        g[c // N][c % N] = "o"
    return "\n".join(" ".join(l) for l in g)


# ===============================================================
# 1) ALGORITHME GENETIQUE   
# ===============================================================
def algorithme_genetique(taille_pop=60, pc=0.8, pm=0.3, nb_gen=500, k_tournoi=3, nb_elites=2):
    pop = [creer_solution() for _ in range(taille_pop)]
    for _ in range(nb_gen):
        viol = [violations(s) for s in pop]
        ib = min(range(taille_pop), key=lambda i: viol[i])
        if viol[ib] == 0:
            return pop[ib], 0
        ordre = sorted(range(taille_pop), key=lambda i: viol[i])
        nouvelle = [pop[i][:] for i in ordre[:nb_elites]]
        while len(nouvelle) < taille_pop:
            def tournoi():
                c = random.sample(range(taille_pop), k_tournoi)
                return pop[min(c, key=lambda i: viol[i])][:]
            p1, p2 = tournoi(), tournoi()
            if random.random() < pc:      
                def enfant(a, b):
                    com = set(a) & set(b)
                    rest = list((set(a) | set(b)) - com)
                    return list(com) + random.sample(rest, K - len(com))
                e1, e2 = enfant(p1, p2), enfant(p1, p2)
            else:
                e1, e2 = p1, p2
            for e in (e1, e2):
                if random.random() < pm:  
                    e[random.randrange(K)] = random.choice([c for c in range(N * N) if c not in e])
                if len(nouvelle) < taille_pop:
                    nouvelle.append(e)
        pop = nouvelle
    viol = [violations(s) for s in pop]
    ib = min(range(taille_pop), key=lambda i: viol[i])
    return pop[ib], viol[ib]


# ===============================================================
# 2) RECUIT SIMULE   
# ===============================================================
def recuit_simule(T0=3.0, alpha=0.95, T_min=0.01, palier=20):
    courant = creer_solution()
    e_c = violations(courant)
    meilleur, e_best = courant[:], e_c
    T = T0
    while T > T_min and e_best > 0:
        for _ in range(palier):
            v = voisin(courant)
            e_v = violations(v)
            dE = e_v - e_c
            if dE <= 0 or random.random() < math.exp(-dE / T):
                courant, e_c = v, e_v
                if e_c < e_best:
                    meilleur, e_best = courant[:], e_c
        T *= alpha
    return meilleur, e_best


# ===============================================================
# 3) RECHERCHE TABOU
# ===============================================================
def recherche_tabou(nb_iter=200, duree_tabou=5):
    courant = creer_solution()
    e_c = violations(courant)
    meilleur, e_best = courant[:], e_c
    tabou = {}                                    
    for it in range(nb_iter):
        if e_best == 0:
            break
        libres = [c for c in range(N * N) if c not in courant]
        candidats = []
        for i in range(K):
            for c in libres:
                v = courant[:]
                v[i] = c
                e_v = violations(v)
                if tabou.get(c, -1) > it and e_v >= e_best:        
                    continue
                candidats.append((e_v, random.random(), i, c, v))
        if not candidats:
            continue
        e_v, _, i, c, v = min(candidats)
        tabou[courant[i]] = it + duree_tabou
        courant, e_c = v, e_v
        if e_c < e_best:
            meilleur, e_best = courant[:], e_c
    return meilleur, e_best


# ===============================================================
# 4) COLONIES DE FOURMIS (ACO)
# ===============================================================
def aco(nb_fourmis=20, nb_iter=100, alpha=1.0, beta=2.0, rho=0.3, Q=1.0):
    tau = [1.0] * (N * N)
    meilleur, e_best = None, 10 ** 9
    for _ in range(nb_iter):
        solutions = []
        for _ in range(nb_fourmis):
            lignes, cols = [0] * N, [0] * N
            libres = list(range(N * N))
            sol = []
            for _ in range(K):
                poids = [tau[c] ** alpha * (1 + lignes[c // N] % 2 + cols[c % N] % 2) ** beta
                         for c in libres]
                c = roulette(libres, poids)
                libres.remove(c)
                sol.append(c)
                lignes[c // N] += 1
                cols[c % N] += 1
            e = violations(sol)
            solutions.append((sol, e))
            if e < e_best:
                meilleur, e_best = sol[:], e
        if e_best == 0:
            break
        tau = [max(0.01, t * (1 - rho)) for t in tau]              
        for sol, e in solutions:                                    
            for c in sol:
                tau[c] += Q / (1 + e)
    return meilleur, e_best


# ===============================================================
# 5) ESSAIM DE PARTICULES (PSO) - cles aleatoires
# ===============================================================
def pso(nb_part=40, nb_iter=200, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax=1.0):
    D = N * N
    decode = lambda x: sorted(range(D), key=lambda i: -x[i])[:K]
    X = [[random.uniform(0, 1) for _ in range(D)] for _ in range(nb_part)]
    V = [[random.uniform(-vmax, vmax) for _ in range(D)] for _ in range(nb_part)]
    P = [x[:] for x in X]
    eP = [violations(decode(x)) for x in X]
    g = min(range(nb_part), key=lambda i: eP[i])
    G, eG = P[g][:], eP[g]
    for t in range(nb_iter):
        if eG == 0:
            break
        w = w_max - (w_max - w_min) * t / nb_iter
        for i in range(nb_part):
            for d in range(D):
                r1, r2 = random.random(), random.random()
                v = w * V[i][d] + c1 * r1 * (P[i][d] - X[i][d]) + c2 * r2 * (G[d] - X[i][d])
                V[i][d] = max(-vmax, min(vmax, v))
                X[i][d] += V[i][d]
            e = violations(decode(X[i]))
            if e < eP[i]:
                P[i], eP[i] = X[i][:], e
                if e < eG:
                    G, eG = X[i][:], e
    return decode(G), eG


# ---------------------------------------------------------------
# Programme principal : comparaison sur plusieurs executions
# ---------------------------------------------------------------
if __name__ == "__main__":
    print(f"Espace de recherche : C({N*N},{K}) = {comb(N*N, K):,} configurations\n")
    ALGOS = [("Genetique", algorithme_genetique), ("Recuit simule", recuit_simule),
             ("Tabou", recherche_tabou), ("ACO", aco), ("PSO", pso)]

    for nom, fct in ALGOS:
        CPT["eval"] = 0
        sol, e = fct()
        print(f"=== {nom} : violations = {e} | evaluations = {CPT['eval']} ===")
        print(afficher(sol), "\n")

    NB_RUNS = 20
    print(f"{'Methode':<15}| reussite | evaluations moyennes | temps moyen")
    exemple = {}
    for nom, fct in [("Genetique", algorithme_genetique), ("Recuit simule", recuit_simule),
                     ("Tabou", recherche_tabou), ("ACO", aco), ("PSO", pso)]:
        ok, evals, temps = 0, 0, 0.0
        for _ in range(NB_RUNS):
            CPT["eval"] = 0
            t0 = time.time()
            sol, e = fct()
            temps += time.time() - t0
            evals += CPT["eval"]
            if e == 0:
                ok += 1
                exemple.setdefault(nom, sol)
        print(f"{nom:<15}| {ok:2d}/{NB_RUNS}    | {evals // NB_RUNS:>12}         | {temps / NB_RUNS:.3f}s")
    print("\nExemple de solution faisable (Recuit simule) :")
    print(afficher(exemple.get("Recuit simule", [])))