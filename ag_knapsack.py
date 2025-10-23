import numpy as np
import matplotlib.pyplot as plt
import random
from knapsack import knapsack 

DIM = 20
POP_SIZE = 50
GENERATIONS = 500
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02
ELITE_SIZE = 2

def inicializa_populacao():
    return np.random.randint(0, 2, (POP_SIZE, DIM))

def fitness(pop):
    return np.array([knapsack(ind, DIM)[0] for ind in pop])

def selecao_torneio(pop, fits, k=3):
    selecionados = np.random.choice(len(pop), k, replace=False)
    melhor = selecionados[np.argmax(fits[selecionados])]
    return pop[melhor]

def crossover_um_ponto(p1, p2):
    ponto = np.random.randint(1, DIM - 1)
    f1 = np.concatenate((p1[:ponto], p2[ponto:]))
    f2 = np.concatenate((p2[:ponto], p1[ponto:]))
    return f1, f2

def crossover_dois_pontos(p1, p2):
    p1_, p2_ = sorted(random.sample(range(1, DIM - 1), 2))
    f1 = np.concatenate((p1[:p1_], p2[p1_:p2_], p1[p2_:]))
    f2 = np.concatenate((p2[:p1_], p1[p1_:p2_], p2[p2_:]))
    return f1, f2

def crossover_uniforme(p1, p2):
    mask = np.random.rand(DIM) < 0.5
    f1 = np.where(mask, p1, p2)
    f2 = np.where(mask, p2, p1)
    return f1, f2

def mutacao(ind):
    for i in range(DIM):
        if random.random() < MUTATION_RATE:
            ind[i] = 1 - ind[i]
    return ind

def algoritmo_genetico(crossover_tipo):
    pop = inicializa_populacao()
    historico_best = []

    for gen in range(GENERATIONS):
        fits = fitness(pop)
        nova_pop = []

        # elitismo
        elite_idx = np.argsort(fits)[-ELITE_SIZE:]
        elite = pop[elite_idx]
        nova_pop.extend(elite)

        # reprodução
        while len(nova_pop) < POP_SIZE:
            p1 = selecao_torneio(pop, fits)
            p2 = selecao_torneio(pop, fits)
            if random.random() < CROSSOVER_RATE:
                if crossover_tipo == 'um_ponto':
                    f1, f2 = crossover_um_ponto(p1, p2)
                elif crossover_tipo == 'dois_pontos':
                    f1, f2 = crossover_dois_pontos(p1, p2)
                else:
                    f1, f2 = crossover_uniforme(p1, p2)
            else:
                f1, f2 = p1.copy(), p2.copy()

            nova_pop.append(mutacao(f1))
            if len(nova_pop) < POP_SIZE:
                nova_pop.append(mutacao(f2))

        pop = np.array(nova_pop)
        melhor_fit = np.max(fits)
        historico_best.append(melhor_fit)

    return historico_best, np.max(fits)

tipos = ['um_ponto', 'dois_pontos', 'uniforme']
resultados = {}
convergencias = {}

for tipo in tipos:
    print(f"Executando AG com crossover: {tipo}")
    finais = []
    convs = []
    for i in range(30):
        conv, final = algoritmo_genetico(tipo)
        finais.append(final)
        convs.append(conv)
    resultados[tipo] = finais
    convergencias[tipo] = np.mean(convs, axis=0)

plt.figure(figsize=(10,6))
for tipo in tipos:
    plt.plot(convergencias[tipo], label=f'Crossover {tipo}')
plt.title('Convergência do AG (Knapsack 20D)')
plt.xlabel('Gerações')
plt.ylabel('Melhor Fitness')
plt.legend()
plt.tight_layout()
plt.savefig('convergencia.png')
plt.show()

plt.figure(figsize=(8,6))
plt.boxplot([resultados[t] for t in tipos], labels=tipos)
plt.title('Boxplot das Configurações de Crossover')
plt.ylabel('Fitness Final')
plt.tight_layout()
plt.savefig('boxplot.png')
plt.show()

for tipo in tipos:
    media = np.mean(resultados[tipo])
    desvio = np.std(resultados[tipo])
    print(f"{tipo}: média={media:.2f}, desvio={desvio:.2f}, melhor={np.max(resultados[tipo])}")
