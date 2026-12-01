import itertools
import math
import random
import statistics

INF = float("inf")
D = [
    [0, 2, 2, 7, 15, 2, 5, 7, 6, 5],
    [2, 0, 10, 4, 7, 3, 7, 15, 8, 2],
    [2, 10, 0, 1, 4, 3, 3, 4, 2, 3],
    [7, 4, 1, 0, 2, 15, 7, 7, 5, 4],
    [7, 10, 4, 2, 0, 7, 3, 2, 2, 7],
    [2, 3, 3, 7, 7, 0, 1, 7, 2, 10],
    [5, 7, 3, 7, 3, 1, 0, 2, 1, INF],
    [7, 7, 4, 7, 2, 7, 2, 0, 1, 10],
    [6, 8, 2, 5, 2, 2, 1, 1, 0, 15],
    [5, 2, 3, 4, 7, 10, INF, 10, 15, 0],
]
N = len(D)
PENALITE = 1000
CPT = {"eval": 0}


# --------------------------------------------------------------------------
# Outils communs
# --------------------------------------------------------------------------
def dist(i, j):
    return PENALITE if D[i][j] == INF else D[i][j]


def cout(tour):
    """Longueur totale du cycle (retour a la premiere ville inclus)."""
    CPT["eval"] += 1
    return sum(dist(tour[k], tour[(k + 1) % N]) for k in range(N))


def normaliser(tour):
    """Fait demarrer le cycle a la ville 0 (meme cycle, meme cout)."""
    k = tour.index(0)
    return tour[k:] + tour[:k]


def tour_aleatoire():
    return random.sample(range(N), N)


def roulette(elements, poids):
    r = random.random() * sum(poids)
    cumul = 0.0
    for e, p in zip(elements, poids):
        cumul += p
        if r <= cumul:
            return e
    return elements[-1]


# ==========================================================================
# 1) ALGORITHME GENETIQUE (methode du cours)
#    selection : roulette, fitness = 1/cout   |   croisement a 2 points avec reparation
#    mutation : echange de deux villes        |   elitisme
# ==========================================================================
def croisement_2_points(p1, p2):

    a, b = sorted(random.sample(range(1, N), 2))

    def enfant(base, donneur):
        seg = donneur[a:b]
        e = [None] * N
        e[a:b] = seg
        for i in list(range(0, a)) + list(range(b, N)):
            if base[i] not in seg:
                e[i] = base[i]
        manquantes = [v for v in range(N) if v not in e]
        random.shuffle(manquantes)
        for i in range(N):
            if e[i] is None:
                e[i] = manquantes.pop()
        return e

    return enfant(p1, p2), enfant(p2, p1)


def algorithme_genetique(taille_pop=100, generations=150, pc=0.8, pm=0.2, nb_elites=2):
    pop = [tour_aleatoire() for _ in range(taille_pop)]
    meilleur, c_best = None, INF
    for _ in range(generations):
        couts = [cout(t) for t in pop]
        ib = min(range(taille_pop), key=lambda i: couts[i])
        if couts[ib] < c_best:
            meilleur, c_best = pop[ib][:], couts[ib]
        fits = [1.0 / c for c in couts]
        ordre = sorted(range(taille_pop), key=lambda i: couts[i])
        nouvelle = [pop[i][:] for i in ordre[:nb_elites]]              
        while len(nouvelle) < taille_pop:
            p1, p2 = roulette(pop, fits)[:], roulette(pop, fits)[:]
            e1, e2 = croisement_2_points(p1, p2) if random.random() < pc else (p1, p2)
            for e in (e1, e2):
                if random.random() < pm:                                
                    i, j = random.sample(range(N), 2)
                    e[i], e[j] = e[j], e[i]
                if len(nouvelle) < taille_pop:
                    nouvelle.append(e)
        pop = nouvelle
    return normaliser(meilleur), c_best


# ==========================================================================
# 2) RECUIT SIMULE 
# ==========================================================================
def recuit_simule(T0=20.0, alpha=0.95, T_min=0.05, palier=50):
    courant = tour_aleatoire()
    c_c = cout(courant)
    meilleur, c_best = courant[:], c_c
    T = T0
    while T > T_min:
        for _ in range(palier):
            i, j = sorted(random.sample(range(N), 2))
            v = courant[:i] + courant[i:j + 1][::-1] + courant[j + 1:]
            c_v = cout(v)
            delta = c_v - c_c
            if delta <= 0 or random.random() < math.exp(-delta / T):
                courant, c_c = v, c_v
                if c_c < c_best:
                    meilleur, c_best = courant[:], c_c
        T *= alpha                                                     
    return normaliser(meilleur), c_best


# ==========================================================================
# 3) RECHERCHE TABOU
# ==========================================================================
def recherche_tabou(nb_iter=100, duree_tabou=7):
    courant = tour_aleatoire()
    c_c = cout(courant)
    meilleur, c_best = courant[:], c_c
    tabou = {}
    for it in range(nb_iter):
        candidats = []
        for i in range(N - 1):
            for j in range(i + 1, N):
                v = courant[:]
                v[i], v[j] = v[j], v[i]
                c_v = cout(v)
                cle = frozenset((courant[i], courant[j]))
                if tabou.get(cle, -1) > it and c_v >= c_best:           
                    continue
                candidats.append((c_v, random.random(), cle, v))
        if not candidats:
            continue
        c_v, _, cle, v = min(candidats, key=lambda x: (x[0], x[1]))      
        tabou[cle] = it + duree_tabou
        courant, c_c = v, c_v
        if c_c < c_best:
            meilleur, c_best = courant[:], c_c
    return normaliser(meilleur), c_best


# ==========================================================================
# 4) COLONIES DE FOURMIS 
# ==========================================================================
def aco(nb_fourmis=20, nb_iter=100, alpha=1.0, beta=2.0, rho=0.5, Q=1.0):
    tau = [[0.1] * N for _ in range(N)]
    meilleur, c_best = None, INF
    for _ in range(nb_iter):
        tours = []
        for _ in range(nb_fourmis):
            depart = random.randrange(N)
            tour, restant = [depart], set(range(N)) - {depart}
            while restant:
                i = tour[-1]
                cand = list(restant)
                poids = [tau[i][j] ** alpha * (1.0 / dist(i, j)) ** beta for j in cand]
                j = roulette(cand, poids)
                tour.append(j)
                restant.remove(j)
            c = cout(tour)
            tours.append((tour, c))
            if c < c_best:
                meilleur, c_best = tour[:], c
        for i in range(N):                                              
            for j in range(N):
                tau[i][j] = max(1e-6, tau[i][j] * (1 - rho))
        for tour, c in tours:                                            
            for k in range(N):
                tau[tour[k]][tour[(k + 1) % N]] += Q / c
    return normaliser(meilleur), c_best


# ==========================================================================
# 5) ESSAIM DE PARTICULES (PSO) - codage par "cles aleatoires"
# ==========================================================================
def pso(nb_part=40, nb_iter=150, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax=0.5):
    decode = lambda x: sorted(range(N), key=lambda i: x[i])
    X = [[random.random() for _ in range(N)] for _ in range(nb_part)]
    V = [[random.uniform(-vmax, vmax) for _ in range(N)] for _ in range(nb_part)]
    P = [x[:] for x in X]
    cP = [cout(decode(x)) for x in X]
    g = min(range(nb_part), key=lambda i: cP[i])
    G, cG = P[g][:], cP[g]
    for t in range(nb_iter):
        w = w_max - (w_max - w_min) * t / nb_iter                       
        for i in range(nb_part):
            for d in range(N):
                r1, r2 = random.random(), random.random()
                v = w * V[i][d] + c1 * r1 * (P[i][d] - X[i][d]) + c2 * r2 * (G[d] - X[i][d])
                V[i][d] = max(-vmax, min(vmax, v))
                X[i][d] = max(0.0, min(1.0, X[i][d] + V[i][d]))
            c = cout(decode(X[i]))
            if c < cP[i]:                                                
                P[i], cP[i] = X[i][:], c
                if c < cG:                                              
                    G, cG = X[i][:], c
    return normaliser(decode(G)), cG


# --------------------------------------------------------------------------
# Verification 
# --------------------------------------------------------------------------
def optimum_force_brute():
    meilleur, c_min = None, INF
    for perm in itertools.permutations(range(1, N)):
        tour = (0,) + perm
        c = sum(dist(tour[k], tour[(k + 1) % N]) for k in range(N))
        if c < c_min:
            meilleur, c_min = list(tour), c
    return meilleur, c_min


def afficher(tour):
    etapes = [f"{tour[k]} -({dist(tour[k], tour[(k + 1) % N])})-> " for k in range(N)]
    print("  Parcours :", "".join(etapes) + str(tour[0]))
    print("  Cout total :", sum(dist(tour[k], tour[(k + 1) % N]) for k in range(N)))


ALGOS = [("Genetique", algorithme_genetique), ("Recuit simule", recuit_simule),
         ("Tabou", recherche_tabou), ("ACO", aco), ("PSO", pso)]

if __name__ == "__main__":
    print("=== Optimum exact (force brute, 9! = 362 880 cycles) ===")
    opt, c_opt = optimum_force_brute()
    afficher(opt)

    print("\n=== UNE execution de chaque algorithme (graine 42) ===")
    for nom, fct in ALGOS:
        random.seed(42)
        CPT["eval"] = 0
        tour, c = fct()
        print(f"\n--- {nom} | evaluations = {CPT['eval']} ---")
        afficher(tour)

    print("\n=== Comparaison sur 20 executions ===")
    print(f"{'Methode':<15}| moyenne | meilleur | pire | optimum trouve | evaluations moy.")
    for nom, fct in ALGOS:
        res, evals = [], 0
        for s in range(20):
            random.seed(s)
            CPT["eval"] = 0
            res.append(fct()[1])
            evals += CPT["eval"]
        trouve = sum(1 for r in res if r == c_opt)
        print(f"{nom:<15}| {statistics.mean(res):7.2f} | {min(res):8d} | {max(res):4d} | "
              f"{trouve:2d}/20          | {evals // 20}")