
function [tau,s,e] = controladorSMC4DOF( ...
    eta,nu,eta_d,eta_d_dot,eta_d_ddot,par)
% CONTROL POR MODOS DESLIZANTES
% BlueROV2 - 4 DOF
% Coordenadas NED

%% 1. Dimensiones

eta = reshape(eta,4,1);
nu = reshape(nu,4,1);
eta_d = reshape(eta_d,4,1);
eta_d_dot = reshape(eta_d_dot,4,1);
eta_d_ddot = reshape(eta_d_ddot,4,1);
par = reshape(par,15,1);

%% 2. Ganancias iniciales del SMC

lambda = [0.8; 0.8; 0.8; 1.0];
k      = [1.0; 1.0; 1.0; 1.0];
rho    = [0.35; 0.35; 0.35; 0.5];
phi    = [0.05; 0.05; 0.05; 0.05];

%% 3. Orientacion y velocidad angular

psi = eta(4);
r = nu(4);

c = cos(psi);
b = sin(psi);

%% 4. Matriz cinematica

J = [c, -b, 0, 0;
    b,  c, 0, 0;
    0,  0, 1, 0;
    0,  0, 0, 1];

%% 5. Derivada de J

J_dot = r * [-b, -c, 0, 0;
    c, -b, 0, 0;
    0,  0, 0, 0;
    0,  0, 0, 0];

%% 6. Error de seguimiento

e = eta - eta_d;

% Error angular en [-pi,pi]
e(4) = atan2(sin(e(4)),cos(e(4)));

e_dot = J*nu - eta_d_dot;

%% 7. Superficie deslizante

s = e_dot + lambda.*e;

%% 8. Funcion de saturacion

sat_s = max(-1,min(1,s./phi));

%% 9. Aceleracion de control

a_c = eta_d_ddot ...
    - lambda.*e_dot ...
    - k.*s ...
    - rho.*sat_s;

%% 10. Matriz de masa

M4 = diag([par(1)+par(2), ...
    par(1)+par(3), ...
    par(1)+par(4), ...
    par(5)+par(6)]);

%% 11. Dinamica nominal sin control

f0 = dinamica4DOF(nu, ...
    zeros(4,1), ...
    zeros(4,1),par);

%% 12. Ley de control SMC

tau = M4*(J'*(a_c-J_dot*nu)-f0);

end