
function [Xhat,P] = ekfAumentado4DOF( ...
    Xprev,Pprev,tau_prev,Y,par,Ts,Q,R)
% EKF AUMENTADO - BLUEROV2 4DOF
% 8 estados fisicos + 4 perturbaciones

%% 1. Dimensiones

Xprev = reshape(Xprev,12,1);
Y = reshape(Y,4,1);
tau_prev = reshape(tau_prev,4,1);

H = [eye(4), zeros(4,8)];

%% 2. Prediccion

Xpred = modeloAumentado( ...
    Xprev,tau_prev,par,Ts);

%% 3. Jacobiana numerica

A = zeros(12,12);

for i = 1:12

    delta = 1e-6*(1+abs(Xprev(i)));

    dx = zeros(12,1);
    dx(i) = delta;

    Xplus = modeloAumentado( ...
        Xprev+dx,tau_prev,par,Ts);

    Xminus = modeloAumentado( ...
        Xprev-dx,tau_prev,par,Ts);

    A(:,i) = (Xplus-Xminus)/(2*delta);

end

%% 4. Prediccion de covarianza

Ppred = A*Pprev*A' + Q;

%% 5. Innovacion

innovacion = Y-H*Xpred;

innovacion(4) = atan2( ...
    sin(innovacion(4)), ...
    cos(innovacion(4)));

%% 6. Ganancia de Kalman

S = H*Ppred*H' + R;

K = (Ppred*H')/S;

%% 7. Correccion del estado

Xhat = Xpred + K*innovacion;

%% 8. Covarianza - forma de Joseph

L = eye(12)-K*H;

P = L*Ppred*L' + K*R*K';

P = (P+P')/2;

end

%% MODELO AUMENTADO

function Xa_next = modeloAumentado(Xa,tau,par,Ts)

% Estados fisicos
X = Xa(1:8);

% Perturbaciones estimadas
d_hat = Xa(9:12);

% Evolucion del modelo fisico
X_next = modeloEstado4DOF( ...
    X,tau,d_hat,par,Ts);

% Perturbaciones aproximadamente constantes
Xa_next = [X_next; d_hat];

end
