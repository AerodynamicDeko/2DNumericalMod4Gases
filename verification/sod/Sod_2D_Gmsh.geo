// TUBO DE SOD 2D — malha triangular conforme; unidades normalizadas.
// As superfícies esquerda/direita constituem um unico dominio fluido.
// A linha x=0.5 representa apenas a posicao inicial do diafragma:
// NAO eh um contorno impermeavel na simulacao.
SetFactory("Built-in");
L = 1.0;
H = 0.10;
Xdia = 0.5;
NX_HALF = 80; // divisoes por metade: 160 totais
NY = 20;      // divisoes transversais
lc = 1;
Point(1) = {0, -H/2, 0, lc};
Point(2) = {Xdia, -H/2, 0, lc};
Point(3) = {L, -H/2, 0, lc};
Point(4) = {L, H/2, 0, lc};
Point(5) = {Xdia, H/2, 0, lc};
Point(6) = {0, H/2, 0, lc};
Line(1) = {1,2};
Line(2) = {2,3};
Line(3) = {3,4};
Line(4) = {4,5};
Line(5) = {5,6};
Line(6) = {6,1};
Line(7) = {2,5};  // diafragma inicialmente; interface interna
Curve Loop(1) = {1,7,5,6};
Curve Loop(2) = {2,3,4,-7};
Plane Surface(1) = {1};
Plane Surface(2) = {2};
Transfinite Curve {1,2,4,5} = NX_HALF + 1;
Transfinite Curve {3,6,7} = NY + 1;
Transfinite Surface {1} = {1,2,5,6} Alternate;
Transfinite Surface {2} = {2,3,4,5} Alternate;
// SEM Recombine: elementos triangulares P1.
Physical Curve("EXTREMO_ESQUERDO",11) = {6};
Physical Curve("EXTREMO_DIREITO",12) = {3};
Physical Curve("PAREDE_INFERIOR",13) = {1,2};
Physical Curve("PAREDE_SUPERIOR",14) = {4,5};
Physical Curve("INTERFACE_INICIAL",15) = {7};
Physical Surface("FLUIDO",100) = {1,2};
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
Mesh 2;
Save "Sod_2D.msh";
