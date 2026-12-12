function X_next = modeloEstado4DOF(X,tau,d,par,Ts)
% Modelo discreto del BlueROV2
% 4 DOF - 8 estados
% Integracion Runge-Kutta de cuarto orden

X = reshape(X,8,1);

k1 = estadoContinuo(X,tau,d,par);

k2 = estadoContinuo(X+Ts*k1/2,tau,d,par);

k3 = estadoContinuo(X+Ts*k2/2,tau,d,par);

k4 = estadoContinuo(X+Ts*k3,tau,d,par);

X_next = X + Ts*(k1+2*k2+2*k3+k4)/6;

end

%% MODELO CONTINUO

function X_dot = estadoContinuo(X,tau,d,par)

eta = X(1:4);
nu  = X(5:8);

psi = eta(4);

J = [cos(psi), -sin(psi), 0, 0;
    sin(psi),  cos(psi), 0, 0;
    0,         0,       1, 0;
    0,         0,       0, 1];

% Cinematica
eta_dot = J*nu;

% Dinamica
nu_dot = dinamica4DOF(nu,tau,d,par);

% Vector de ocho estados
X_dot = [eta_dot; nu_dot];

end