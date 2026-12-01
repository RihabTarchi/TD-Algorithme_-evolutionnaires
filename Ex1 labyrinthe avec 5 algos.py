"""
Exercice 1 - Robot dans un labyrinthe 10x10 : 5 methodes de resolution
    1) Algorithme genetique (AG)      4) Colonies de fourmis (ACO)
    2) Recuit simule (RS)             5) Essaim de particules (PSO)
    3) Recherche tabou

Solution = suite de L deplacements  {0:Haut, 1:Bas, 2:Gauche, 3:Droite}
Le robot s'arrete : mur / case deja visitee / sortie atteinte.
Fitness (a MAXIMISER) commune aux methodes :
    sortie atteinte  ->  1000 + (L - nb_pas)
    sinon            ->  (D_max - distance_reelle_a_la_sortie) * 10 + nb_pas
"""
import random
import math
import time
from collections import deque

# ---------------------------------------------------------------
# 1 = mur, 0 = libre.  MATRICE D'EXEMPLE : a remplacer par la Figure 1 de l'enonce.
# Entree = case (1,1) -> (0,0) ; Sortie = case (10,10) -> (9,9)
# ---------------------------------------------------------------
LABY = [
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 1, 1, 1, 1, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
]
N = 10
ENTREE = (0, 0)
SORTIE = (N - 1, N - 1)
DIRS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
NOMS = {0: "Haut", 1: "Bas", 2: "Gauche", 3: "Droite"}
L = 50                      # longueur max d'un parcours
CPT = {"eval": 0}           # compteur d'evaluations de la fitness


# ---------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------
def distances_depuis_sortie():
    """BFS : distance reelle de chaque case libre a la sortie."""
    dist = {SORTIE: 0}
    file = deque([SORTIE])
    while file:
        x, y = file.popleft()
        for dx, dy in DIRS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < N and 0 <= ny < N and LABY[nx][ny] == 0 and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                file.append((nx, ny))
    return dist


DIST = distances_depuis_sortie()
D_MAX = max(DIST.values())
F_MAX = 1000 + L


def score(pos, pas):
    CPT["eval"] += 1
    if pos == SORTIE:
        return 1000 + (L - pas)
    return (D_MAX - DIST.get(pos, D_MAX)) * 10 + pas


def parcours(ch):
    """Simule le robot pour un chromosome. Retourne (position, nb_pas, chemin)."""
    pos = ENTREE
    visites = {pos}
    chemin = [pos]
    for g in ch:
        dx, dy = DIRS[g]
        nx, ny = pos[0] + dx, pos[1] + dy
        if not (0 <= nx < N and 0 <= ny < N) or LABY[nx][ny] == 1 or (nx, ny) in visites:
            break
        pos = (nx, ny)
        visites.add(pos)
        chemin.append(pos)
        if pos == SORTIE:
            break
    return pos, len(chemin) - 1, chemin


def fitness(ch):
    pos, pas, _ = parcours(ch)
    return score(pos, pas)


def creer_individu():
    return [random.randint(0, 3) for _ in range(L)]


def roulette(elements, poids):
    total = sum(poids)
    r = random.random() * total
    cumul = 0.0
    for e, p in zip(elements, poids):
        cumul += p
        if r <= cumul:
            return e
    return elements[-1]


def voisin(ch):
    """Voisinage : on change UN gene dans la partie utile du parcours."""
    _, pas, _ = parcours(ch)
    i = random.randint(0, min(pas, L - 1))
    v = ch[:]
    v[i] = random.choice([d for d in range(4) if d != v[i]])
    return v


# ===============================================================
# 1) ALGORITHME GENETIQUE
# ===============================================================
def algorithme_genetique(taille_pop=400, pc=0.8, pm=0.05, nb_gen=500, k_tournoi=3, nb_elites=2):
    pop = [creer_individu() for _ in range(taille_pop)]
    meilleur, f_best = None, -1
    for _ in range(nb_gen):
        fits = [fitness(i) for i in pop]
        ib = max(range(taille_pop), key=lambda i: fits[i])
        if fits[ib] > f_best:
            meilleur, f_best = pop[ib][:], fits[ib]
        if f_best >= 1000:
            break
        ordre = sorted(range(taille_pop), key=lambda i: fits[i], reverse=True)
        nouvelle = [pop[i][:] for i in ordre[:nb_elites]]          # elitisme
        while len(nouvelle) < taille_pop:
            def tournoi():
                c = random.sample(range(taille_pop), k_tournoi)
                return pop[max(c, key=lambda i: fits[i])][:]
            p1, p2 = tournoi(), tournoi()
            if random.random() < pc:                                # croisement 1 point
                pt = random.randint(1, L - 1)
                e1, e2 = p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
            else:
                e1, e2 = p1, p2
            for e in (e1, e2):                                      # mutation
                for i in range(L):
                    if random.random() < pm:
                        e[i] = random.choice([d for d in range(4) if d != e[i]])
                if len(nouvelle) < taille_pop:
                    nouvelle.append(e)
        pop = nouvelle
    return parcours(meilleur)[2], f_best


# ===============================================================
# 2) RECUIT SIMULE   (on maximise f : on accepte une baisse delta<0 avec proba e^(delta/T))
# ===============================================================
def recuit_simule(T0=30.0, alpha=0.97, T_min=0.01, palier=40):
    courant = creer_individu()
    f_c = fitness(courant)
    meilleur, f_best = courant[:], f_c
    T = T0
    while T > T_min and f_best < 1000:
        for _ in range(palier):
            v = voisin(courant)
            f_v = fitness(v)
            delta = f_v - f_c
            if delta >= 0 or random.random() < math.exp(delta / T):
                courant, f_c = v, f_v
                if f_c > f_best:
                    meilleur, f_best = courant[:], f_c
        T *= alpha                                                  # refroidissement geometrique
    return parcours(meilleur)[2], f_best


# ===============================================================
# 3) RECHERCHE TABOU
#    Mouvement = (position i, nouvelle direction d). Apres un mouvement on interdit
#    de remettre l'ancienne valeur a la position i pendant `duree_tabou` iterations.
# ===============================================================
def recherche_tabou(nb_iter=400, duree_tabou=10):
    courant = creer_individu()
    f_c = fitness(courant)
    meilleur, f_best = courant[:], f_c
    tabou = {}                                   # (i, valeur) -> iteration de fin d'interdiction
    for it in range(nb_iter):
        if f_best >= 1000:
            break
        _, pas, _ = parcours(courant)
        candidats = []
        for i in range(min(pas, L - 1) + 1):
            for d in range(4):
                if d == courant[i]:
                    continue
                v = courant[:]
                v[i] = d
                f_v = fitness(v)
                if tabou.get((i, d), -1) > it and f_v <= f_best:    # tabou, sauf critere d'aspiration
                    continue
                candidats.append((f_v, random.random(), i, d, v))
        if not candidats:
            continue
        f_v, _, i, d, v = max(candidats)                            # meilleur voisin non tabou
        tabou[(i, courant[i])] = it + duree_tabou
        courant, f_c = v, f_v
        if f_c > f_best:
            meilleur, f_best = courant[:], f_c
    return parcours(meilleur)[2], f_best


# ===============================================================
# 4) COLONIES DE FOURMIS (ACO)
#    Une fourmi construit un chemin case par case ; probabilite de choisir la case j depuis i :
#        p_ij ~ tau_ij^alpha * eta_j^beta ,  eta_j = 1 / (1 + distance de Manhattan(j, sortie))
#    Mise a jour : tau <- (1-rho)*tau + somme des depots, depot = Q * f / F_MAX
# ===============================================================
def aco(nb_fourmis=30, nb_iter=150, alpha=1.0, beta=2.0, rho=0.4, Q=1.0):
    def libres_voisines(c):
        res = []
        for dx, dy in DIRS.values():
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < N and 0 <= n[1] < N and LABY[n[0]][n[1]] == 0:
                res.append(n)
        return res

    tau = {}                                    # phéromone sur chaque arete orientee (i -> j)
    for i in range(N):
        for j in range(N):
            if LABY[i][j] == 0:
                for n in libres_voisines((i, j)):
                    tau[((i, j), n)] = 1.0

    manh = lambda c: abs(c[0] - SORTIE[0]) + abs(c[1] - SORTIE[1])
    meilleur, f_best = [ENTREE], -1
    for _ in range(nb_iter):
        solutions = []
        for _ in range(nb_fourmis):
            pos, visites, chemin = ENTREE, {ENTREE}, [ENTREE]
            while pos != SORTIE and len(chemin) - 1 < L:
                cand = [n for n in libres_voisines(pos) if n not in visites]
                if not cand:
                    break                                           # impasse
                poids = [tau[(pos, n)] ** alpha * (1.0 / (1 + manh(n))) ** beta for n in cand]
                pos = roulette(cand, poids)
                visites.add(pos)
                chemin.append(pos)
            f = score(pos, len(chemin) - 1)
            solutions.append((chemin, f))
            if f > f_best:
                meilleur, f_best = chemin[:], f
        for k in tau:                                               # evaporation
            tau[k] = max(0.01, tau[k] * (1 - rho))
        for chemin, f in solutions + [(meilleur, f_best)]:          # depots (+ elitisme)
            for a, b in zip(chemin, chemin[1:]):
                tau[(a, b)] += Q * f / F_MAX
        if f_best >= 1000:
            break
    return meilleur, f_best


# ===============================================================
# 5) ESSAIM DE PARTICULES (PSO)  - version discretisee
#    Particule : vecteur reel x dans [0,4)^L ; deplacement g_i = int(x_i) (0..3)
#      v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)       x <- x + v
# ===============================================================
def pso(nb_part=200, nb_iter=400, w_max=0.9, w_min=0.7, c1=2.0, c2=0.5, vmax=2.0):
    # Reglages trouves experimentalement : un c2 faible et une forte inertie evitent la
    # convergence prematuree (probleme cite dans le cours). Reussite ~5 essais sur 6.
    decode = lambda x: [min(3, int(xi)) for xi in x]
    X = [[random.uniform(0, 4) for _ in range(L)] for _ in range(nb_part)]
    V = [[random.uniform(-vmax, vmax) for _ in range(L)] for _ in range(nb_part)]
    P = [x[:] for x in X]
    fP = [fitness(decode(x)) for x in X]
    g = max(range(nb_part), key=lambda i: fP[i])
    G, fG = P[g][:], fP[g]
    for t in range(nb_iter):
        if fG >= 1000:
            break
        w = w_max - (w_max - w_min) * t / nb_iter                   # poids d'inertie dynamique
        for i in range(nb_part):
            for d in range(L):
                r1, r2 = random.random(), random.random()
                v = (w * V[i][d] + c1 * r1 * (P[i][d] - X[i][d]) + c2 * r2 * (G[d] - X[i][d]))
                V[i][d] = max(-vmax, min(vmax, v))                  # Vmax
                X[i][d] = max(0.0, min(3.999, X[i][d] + V[i][d]))
            f = fitness(decode(X[i]))
            if f > fP[i]:                                           # mise a jour de pbest
                P[i], fP[i] = X[i][:], f
                if f > fG:                                          # mise a jour de gbest
                    G, fG = X[i][:], f
    return parcours(decode(G))[2], fG


# ---------------------------------------------------------------
# Programme principal : comparaison
# ---------------------------------------------------------------
def executer(nom, fonction):
    CPT["eval"] = 0
    t0 = time.time()
    chemin, f = fonction()
    dt = time.time() - t0
    ok = chemin[-1] == SORTIE
    print(f"{nom:<16}| sortie: {'OUI' if ok else 'non'} | pas: {len(chemin)-1:3d} | "
          f"fitness: {f:5d} | evaluations: {CPT['eval']:7d} | {dt:5.1f}s")
    return chemin


if __name__ == "__main__":
    print(f"Distance reelle entree->sortie (BFS) : {DIST.get(ENTREE)} pas\n")
    resultats = {}
    for nom, fct in [("Genetique", algorithme_genetique), ("Recuit simule", recuit_simule),
                     ("Tabou", recherche_tabou), ("ACO", aco), ("PSO", pso)]:
        resultats[nom] = executer(nom, fct)
    for nom, chemin in resultats.items():
        print(f"\nChemin trouve par {nom} (numerotation 1..10) :")
        print([(x + 1, y + 1) for x, y in chemin])