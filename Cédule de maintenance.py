import itertools
import random
import math
import statistics
import time

# --------------------------------------------------------------------------
# 1. Donnees du probleme
# --------------------------------------------------------------------------
CAPACITES = [20, 15, 35, 40, 15, 15, 10]
NB_INTERVALLES_REQUIS = [2, 2, 1, 1, 1, 1, 1]
DEMANDE = [80, 90, 65, 70]
CAPACITE_TOTALE = sum(CAPACITES)                     # 150 MW
NB_UNITES = len(CAPACITES)
NB_INTERVALLES = len(DEMANDE)

GENES_2_INTERVALLES = ["1100", "0110", "0011"]
GENES_1_INTERVALLE = ["1000", "0100", "0010", "0001"]
GENES_VALIDES = [GENES_2_INTERVALLES if n == 2 else GENES_1_INTERVALLE
                 for n in NB_INTERVALLES_REQUIS]
CPT = {"eval": 0}                                   


# --------------------------------------------------------------------------
# 2. Fonction objectif
# --------------------------------------------------------------------------
def reserves(chromosome):
    """Reserve par intervalle = capacite totale - puissance en maintenance - demande."""
    res = []
    for t in range(NB_INTERVALLES):
        perdue = sum(CAPACITES[u] for u in range(NB_UNITES) if chromosome[u][t] == "1")
        res.append(CAPACITE_TOTALE - perdue - DEMANDE[t])
    return res


def fitness(chromosome):
    """Performance = plus petite reserve ; 0 si une reserve est negative."""
    CPT["eval"] += 1
    return max(0, min(reserves(chromosome)))


def individu_aleatoire():
    return [random.choice(GENES_VALIDES[u]) for u in range(NB_UNITES)]


def roulette(elements, poids):
    r = random.random() * sum(poids)
    cumul = 0.0
    for e, p in zip(elements, poids):
        cumul += p
        if r <= cumul:
            return e
    return elements[-1]


# --------------------------------------------------------------------------
# 3. Operateurs (toujours sur des blocs de 4 bits -> cedule toujours valide)
# --------------------------------------------------------------------------
def selection_loterie(population, fitnesses):
    poids = [f + 1e-6 for f in fitnesses]
    return roulette(population, poids)


def croisement(parent1, parent2):
    point = random.randint(1, NB_UNITES - 1)
    return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]


def mutation_inversion(chromosome):
    c = chromosome[:]
    u = random.randrange(NB_UNITES)
    c[u] = c[u][::-1]
    return c


def mutation_remplacement(chromosome):
    c = chromosome[:]
    u = random.randrange(NB_UNITES)
    c[u] = random.choice([g for g in GENES_VALIDES[u] if g != c[u]])
    return c


def mutation_echange(chromosome):
    c = chromosome[:]
    i, j = random.sample(random.choice([[0, 1], [2, 3, 4, 5, 6]]), 2)
    c[i], c[j] = c[j], c[i]
    return c


MUTATIONS = {"inversion": mutation_inversion, "remplacement": mutation_remplacement,
             "echange": mutation_echange}


# ==========================================================================
# 1) ALGORITHME GENETIQUE
# ==========================================================================
def algorithme_genetique(mutation=mutation_remplacement, taille_pop=50, generations=100,
                         p_croisement=0.8, p_mutation=0.2, elitisme=True):
    population = [individu_aleatoire() for _ in range(taille_pop)]
    meilleur = max(population, key=fitness)
    for _ in range(generations):
        fits = [fitness(ind) for ind in population]
        courant = population[fits.index(max(fits))]
        if fitness(courant) > fitness(meilleur):
            meilleur = courant[:]
        nouvelle = [meilleur[:]] if elitisme else []
        while len(nouvelle) < taille_pop:
            p1 = selection_loterie(population, fits)
            p2 = selection_loterie(population, fits)
            e1, e2 = croisement(p1, p2) if random.random() < p_croisement else (p1[:], p2[:])
            if random.random() < p_mutation:
                e1 = mutation(e1)
            if random.random() < p_mutation:
                e2 = mutation(e2)
            nouvelle.extend([e1, e2])
        population = nouvelle[:taille_pop]
    return meilleur, fitness(meilleur)


# ==========================================================================
# 2) RECUIT SIMULE  (on maximise f : une baisse delta<0 est acceptee avec proba e^(delta/T))
# ==========================================================================
def recuit_simule(T0=10.0, alpha=0.9, T_min=0.05, palier=10):
    courant = individu_aleatoire()
    f_c = fitness(courant)
    meilleur, f_best = courant[:], f_c
    T = T0
    while T > T_min:
        for _ in range(palier):
            v = mutation_remplacement(courant)                     
            f_v = fitness(v)
            delta = f_v - f_c
            if delta >= 0 or random.random() < math.exp(delta / T):
                courant, f_c = v, f_v
                if f_c > f_best:
                    meilleur, f_best = courant[:], f_c
        T *= alpha                                                  
    return meilleur, f_best


# ==========================================================================
# 3) RECHERCHE TABOU
# ==========================================================================
def recherche_tabou(nb_iter=30, duree_tabou=3):
    courant = individu_aleatoire()
    f_c = fitness(courant)
    meilleur, f_best = courant[:], f_c
    tabou = {}
    for it in range(nb_iter):
        candidats = []
        for u in range(NB_UNITES):
            for g in GENES_VALIDES[u]:
                if g == courant[u]:
                    continue
                v = courant[:]
                v[u] = g
                f_v = fitness(v)
                if tabou.get((u, g), -1) > it and f_v <= f_best:     
                    continue
                candidats.append((f_v, random.random(), u, g, v))
        if not candidats:
            continue
        f_v, _, u, g, v = max(candidats)                           
        tabou[(u, courant[u])] = it + duree_tabou
        courant, f_c = v, f_v
        if f_c > f_best:
            meilleur, f_best = courant[:], f_c
    return meilleur, f_best


# ==========================================================================
# 4) COLONIES DE FOURMIS (ACO)
# ==========================================================================
def aco(nb_fourmis=20, nb_iter=30, alpha=1.0, beta=2.0, rho=0.3, Q=1.0):
    tau = [{g: 1.0 for g in GENES_VALIDES[u]} for u in range(NB_UNITES)]
    meilleur, f_best = None, -1
    for _ in range(nb_iter):
        solutions = []
        for _ in range(nb_fourmis):
            perdue = [0] * NB_INTERVALLES
            chromosome = []
            for u in range(NB_UNITES):
                cand = GENES_VALIDES[u]
                poids = []
                for g in cand:
                    res = min(CAPACITE_TOTALE - perdue[t] - (CAPACITES[u] if g[t] == "1" else 0)
                              - DEMANDE[t] for t in range(NB_INTERVALLES))
                    poids.append(tau[u][g] ** alpha * max(1.0, res) ** beta)
                g = roulette(cand, poids)
                chromosome.append(g)
                for t in range(NB_INTERVALLES):
                    if g[t] == "1":
                        perdue[t] += CAPACITES[u]
            f = fitness(chromosome)
            solutions.append((chromosome, f))
            if f > f_best:
                meilleur, f_best = chromosome[:], f
        for u in range(NB_UNITES):                                  
            for g in tau[u]:
                tau[u][g] = max(0.01, tau[u][g] * (1 - rho))
        for chromosome, f in solutions:                            
            for u, g in enumerate(chromosome):
                tau[u][g] += Q * f / max(1, f_best)
    return meilleur, f_best


# ==========================================================================
# 5) ESSAIM DE PARTICULES (PSO) - version discretisee 
# ==========================================================================
def pso(nb_part=30, nb_iter=50, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax=1.0):
    nb_g = [len(GENES_VALIDES[u]) for u in range(NB_UNITES)]
    decode = lambda x: [GENES_VALIDES[u][min(nb_g[u] - 1, int(x[u]))] for u in range(NB_UNITES)]
    X = [[random.uniform(0, nb_g[u]) for u in range(NB_UNITES)] for _ in range(nb_part)]
    V = [[random.uniform(-vmax, vmax) for _ in range(NB_UNITES)] for _ in range(nb_part)]
    P = [x[:] for x in X]
    fP = [fitness(decode(x)) for x in X]
    g = max(range(nb_part), key=lambda i: fP[i])
    G, fG = P[g][:], fP[g]
    for t in range(nb_iter):
        w = w_max - (w_max - w_min) * t / nb_iter                    
        for i in range(nb_part):
            for u in range(NB_UNITES):
                r1, r2 = random.random(), random.random()
                v = w * V[i][u] + c1 * r1 * (P[i][u] - X[i][u]) + c2 * r2 * (G[u] - X[i][u])
                V[i][u] = max(-vmax, min(vmax, v))
                X[i][u] = max(0.0, min(nb_g[u] - 0.001, X[i][u] + V[i][u]))
            f = fitness(decode(X[i]))
            if f > fP[i]:                                          
                P[i], fP[i] = X[i][:], f
                if f > fG:                                           
                    G, fG = X[i][:], f
    return decode(G), fG


# --------------------------------------------------------------------------
# Verification (force brute) et affichage
# --------------------------------------------------------------------------
def optimum_force_brute():
    meilleur, f_max = None, -1
    for combinaison in itertools.product(*GENES_VALIDES):
        c = list(combinaison)
        f = fitness(c)
        if f > f_max:
            meilleur, f_max = c, f
    return meilleur, f_max


def afficher(chromosome):
    print("  Chromosome :", " ".join(chromosome))
    for u, g in enumerate(chromosome, start=1):
        ints = [str(t + 1) for t in range(NB_INTERVALLES) if g[t] == "1"]
        print(f"    Unite {u} ({CAPACITES[u-1]} MW) : maintenance aux intervalles {', '.join(ints)}")
    print("  Reserves par intervalle :", reserves(chromosome))
    print("  Fitness (plus petite reserve) :", fitness(chromosome))


ALGOS = [("Genetique", algorithme_genetique), ("Recuit simule", recuit_simule),
         ("Tabou", recherche_tabou), ("ACO", aco), ("PSO", pso)]

if __name__ == "__main__":
    exemple = ["0110", "0011", "0001", "1000", "0100", "0010", "1000"]
    print("=== Exemple du cours (fitness attendue = 20) ===")
    afficher(exemple)

    opt, f_opt = optimum_force_brute()
    print(f"\n=== Optimum exact (force brute, {math.prod(len(g) for g in GENES_VALIDES)} cedules) ===")
    afficher(opt)

    print("\n=== UNE execution de chaque algorithme (graine 42) ===")
    for nom, fct in ALGOS:
        random.seed(42)
        CPT["eval"] = 0
        best, f = fct()
        print(f"\n--- {nom} | evaluations = {CPT['eval']} ---")
        afficher(best)

    print("\n=== Comparaison sur 30 executions ===")
    print(f"{'Methode':<15}| moyenne | min | optimum trouve | evaluations moy.")
    for nom, fct in ALGOS:
        res, evals = [], 0
        for s in range(30):
            random.seed(s)
            CPT["eval"] = 0
            res.append(fct()[1])
            evals += CPT["eval"]
        trouve = sum(1 for r in res if r == f_opt)
        print(f"{nom:<15}| {statistics.mean(res):7.2f} | {min(res):3d} | {trouve:2d}/30          | {evals // 30}")

    print("\n=== Les 3 mutations de l'AG (30 executions chacune) ===")
    for nom, mut in MUTATIONS.items():
        res = []
        for s in range(30):
            random.seed(s)
            res.append(algorithme_genetique(mutation=mut)[1])
        trouve = sum(1 for r in res if r == f_opt)
        print(f"  {nom:13s} moyenne = {statistics.mean(res):5.2f} | min = {min(res)} | optimum trouve {trouve}/30")
