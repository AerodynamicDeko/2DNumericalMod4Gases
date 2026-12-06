# 2DNumericalMod4Gases — CFD de tubeiras supersônicas

[English](README.md)

Trabalho de Graduação em Engenharia Aeronáutica, Universidade do Vale do Paraíba (UNIVAP), 2026.

**Desenvolvimento e Verificação de um Solver de Volumes Finitos para Escoamentos Supersônicos Bidimensionais em Tubeiras Divergentes.**

## Escopo científico

Solver das equações conservativas de Euler 2D plana em volumes finitos centrados nas células, sobre malhas triangulares não estruturadas. Emprega gradientes por mínimos quadrados ponderados, MUSCL, limitador de Venkatakrishnan, fluxo HLLC com alternativa HLL-Davis e SSP-RK2. Os casos estacionários utilizam pseudotempo local; Sod utiliza tempo físico global.

O divergente inspirado no NACA RM E54H25 possui garganta de 153,670 mm, saída de 199,644 mm, semiângulo de 5°55′ e comprimento aproximado de 221,810 mm. A razão de áreas planar H/H* é aproximadamente 1,299, distinta da razão axisimétrica quadrática.

## Organização

| Diretório | Conteúdo |
|---|---|
| [solver](solver/) | Testes A, B, C e reinício do caso com choque interno |
| [verification/sod](verification/sod/) | Solver transiente, solução exata de Riemann, geometria Gmsh e malha ASCII original |
| [verification/moc](verification/moc/) | Rede clássica de características e verificador por retrotraçado |
| [verification/quasi1d](verification/quasi1d/) | Solução isentrópica e quadratura transversal |

## Instalação

Recomenda-se Python 3.10 ou superior.

    python -m pip install -r requirements.txt

### Tubo de Sod

    cd verification/sod
    python Solver_Euler2D_Sod_HLLC_MUSCL_RK2.py

Malha original com 3.381 nós e 6.400 triângulos. Descontinuidade inicial em x=0,5; gamma=1,4; tempo físico final 0,2. A interface inicial não é parede. Consulte as [instruções originais](verification/sod/README.txt).

### Experimentos de tubeira

| Script | Objetivo |
|---|---|
| Solver_NACA_TESTE_A.py | MUSCL completo, CFL 0,02 |
| Solver_NACA_TESTE_B.py | MUSCL completo, CFL 0,005 |
| Solver_NACA_TESTE_C.py | CFL 0,005 e congelamento do limitador |
| Solver_NACA_Choque_RESTART_280k_ATE_680k.py | Choque por contrapressão; continuação de 280 mil até 680 mil iterações |

Execute na pasta solver, após fornecer a nuvem Excel original e o CSV de restart compatível definidos em cada script. Não substitua a malha em reinícios célula a célula. A posição de referência x_s/L=0,60 determina a contrapressão e serve de comparação, sem prescrever a posição interna do choque durante a evolução. A imposição inicial de pressão no contorno difere do tratamento característico usual de saída subsônica.

### Verificação MOC e quase-1D

Disponibilize o CSV de campo CFD e, para quase-1D, o CSV de linha central no diretório do verificador correspondente, ou configure seus caminhos. Execute o arquivo Python desejado. Preserve a geometria planar e as condições de estagnação nas comparações. Os dois métodos MOC são abordagens distintas.

## Resultados relatados no TCC

| Indicador | Resultado |
|---|---:|
| Erros das propriedades médias na saída vs quase-1D | < 0,72% |
| Erro absoluto médio relativo de Mach vs MOC | 0,511% |
| RMSE relativo de Mach vs MOC | 0,633% |
| Erro angular médio absoluto | 0,148° |
| Percentil 95 do erro absoluto relativo de Mach | 1,262% |

Fonte: TCC RevG, novembro de 2026. Resultados relatados na pesquisa, não novos testes automatizados.

O refinamento não demonstrou convergência estacionária rigorosa nem independência de malha. O modelo invíscido planar não contempla termos axisimétricos, tensões viscosas ou condução térmica. A comparação NACA é contextual, não validação experimental de geometria idêntica.

## Reprodutibilidade

A geometria e a malha de Sod estão incluídas. As nuvens Excel da tubeira, CSVs de restart e campos finais, gráficos completos e manuscrito ainda não estão disponíveis no repositório. As versões das dependências não estão fixadas e não se afirma reprodutibilidade integral.

## Referências e licença

Consulte as referências no [README em inglês](README.md). Licença original [CC BY-NC 4.0](License).
