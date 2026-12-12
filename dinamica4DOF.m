
function nu_dot = dinamica4DOF(nu, tau, d, par)
% MODELO DINAMICO BLUEROV2 - 4 DOF
%
% nu  = [u; v; w; r]
% tau = [X; Y; Z; N]
% d   = [dX; dY; dZ; dN]
%
% par = parametros del modelo

% 1. Extraer estados
u = nu(1);
v = nu(2);
w = nu(3);
r = nu(4);

% 2. Extraer parametros
m   = par(1);
Xa  = par(2);
Ya  = par(3);
Za  = par(4);
Iz  = par(5);
Na  = par(6);

Xu  = par(7);
Yv  = par(8);
Zw  = par(9);
Nr  = par(10);

Xuu = par(11);
Yvv = par(12);
Zww = par(13);
Nrr = par(14);

WB  = par(15);

% Matriz de masa
m11 = m + Xa;
m22 = m + Ya;

M4 = diag([m11, m22, m+Za, Iz+Na]);

% Matriz de Coriolis
C4 = [0, 0, 0, -m22*v;
    0, 0, 0,  m11*u;
    0, 0, 0,  0;
    m22*v, -m11*u, 0, 0];

% 5. Amortiguamiento no lineal
D4 = diag([Xu+Xuu*abs(u), ...
    Yv+Yvv*abs(v), ...
    Zw+Zww*abs(w), ...
    Nr+Nrr*abs(r)]);

% 6. Fuerzas de restauracion
g4 = [0; 0; -WB; 0];

% 7. Ecuacion dinamica
nu_dot = M4 \ (tau + d - C4*nu - D4*nu - g4);

end
