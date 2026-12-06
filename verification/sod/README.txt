TUBO DE CHOQUE DE SOD — VERIFICACAO TRANSIENTE DO SOLVER EULER 2D
=====================================================================
Arquivos do pacote:
  Sod_2D_Gmsh.geo                      Geometria parametrica no Gmsh
  Sod_2D.msh                            Malha triangular MSH 2.2 ASCII, pronta para uso
  Solver_Euler2D_Sod_HLLC_MUSCL_RK2.py  Solver transiente, exato, pos-processamento
  resultados_Sod_2D/                   Resultados do teste de referencia

GEOMETRIA: 0 <= x <= 1; -0.05 <= y <= 0.05.
Interface inicial em x=0.5. As duas regioes sao um unico dominio fluido:
  NAO impor parede em x=0.5.

MALHA: 160 divisoes em x, 20 divisoes em y, 6400 triangulos,
3381 nos. A malha .msh incluida e uma malha estruturada triangular
compativel com o .geo; pode-se substitui-la pelo arquivo gerado no Gmsh.

ESTADOS INICIAIS (normalizados):
  x < 0.5: rho=1.0, u=v=0.0, p=1.0
  x > 0.5: rho=0.125, u=v=0.0, p=0.1
  gamma=1.4; tempo final 0.2.

CONTORNOS: quatro bordas, todas paredes inviscidas/impermeaveis.
Nenhuma contrapressao e aplicada; nenhuma condicao de entrada supersônica.
A simulacao termina antes das ondas atingirem as extremidades longitudinais.

INSTALACAO:
  python -m pip install numpy scipy matplotlib numba

EXECUCAO:
  Abrir terminal na pasta em que estao os arquivos.
  python Solver_Euler2D_Sod_HLLC_MUSCL_RK2.py

  Para testar primeira ordem:
  python Solver_Euler2D_Sod_HLLC_MUSCL_RK2.py --order first --output resultados_Sod_1ordem

  Para opcionalmente habilitar HLL-Davis em faces com salto p>1.8:
  python Solver_Euler2D_Sod_HLLC_MUSCL_RK2.py --shock-fix 1.8

GMSH:
  1. Abrir Sod_2D_Gmsh.geo no Gmsh.
  2. O script .geo executa Mesh 2 e salva Sod_2D.msh.
  3. Em exportacao manual: usar Gmsh MSH 2.2 ASCII e triangulos lineares.
  4. Para refinar, dobrar NX_HALF=80 para 160 e NY=20 para 40;
     manter a mesma geometria e as mesmas condicoes iniciais.

METODO:
  Volumes finitos cell-centered sobre triangulos; fluxos HLLC;
  fallback HLL-Davis se estados intermediarios forem inadmissiveis;
  LSQ com estencil por vertices; MUSCL/Venkatakrishnan;
  SSP-RK2 (Heun), com passo GLOBAL dt = min_i(CFL*A_i/soma_faces lambda_n*|S|).
  Condicoes nas paredes: fluxo de massa/energia zero e fluxo de
  momento pressao*n. Nao e pseudotempo estacionario.
  Sem clipping de densidade ou pressao apos o passo: aceita/rejeita o
  passo pelo criterio de admissibilidade.

REFERENCIA EXATA EM t=0.2:
  p_star = 0.303130178051
  u_star = 0.927452620049
  rho_star_esquerda = 0.426319428178
  rho_star_direita = 0.265573711705
  cabeca_rare   x=0.263356808676
  cauda_rare    x=0.485945437488
  contato       x=0.685490524010
  choque        x=0.850431146406

OBSERVACOES CIENTIFICAS:
  O problema de Sod verifica capacidade de capturar ondas de Riemann.
  Nao valida sozinho o solver de tubeira NACA (fisica/geometria diferentes).
  Comparacao L1 neste script usa referencia pontual no centroide de cada
  celula, nao a media integral exata da solucao em cada triangulo.
  O escoamento exato tem v=0, portanto L1 relativo por amplitude para
  componente transversal e indefinido; examinar L1 absoluto e v RMS.
  Oscilacoes transversais pequenas podem resultar da discretizacao 2D;
  sua magnitude nao deve ser ignorada em uma verificacao rigorosa.

REFERENCIAS:
  Sod, G. A. (1978). A survey of several finite difference methods for
  systems of nonlinear hyperbolic conservation laws. JCP 27(1), 1-31.
  DOI: 10.1016/0021-9991(78)90023-2
  Toro, E. F. (2019). The HLLC Riemann solver. Shock Waves 29, 1065-1082.
  DOI: 10.1007/s00193-019-00912-4
  Gottlieb, S., Shu, C.-W. & Tadmor, E. (2001). Strong Stability-Preserving
  High-Order Time Discretization Methods. SIAM Review 43(1), 89-112.
  DOI: 10.1137/S003614450036757X
  Gmsh official documentation: https://gmsh.info/doc/texinfo/
