
function [Xhat,P] = ekf4DOF( ...
    Xprev,Pprev,tau_prev,Y,par,Ts,Q,R)
% FILTRO DE KALMAN EXTENDIDO
% BlueROV2 - 4 DOF - 8 estados

%% 1. Dimensiones

Xprev = reshape(Xprev,8,1);
Y = reshape(Y,4,1);
tau_prev = reshape(tau_prev,4,1);

H = [eye(4), zeros(4)];

%% 2. Prediccion del estado

% El EKF no conoce la perturbacion real
d_nom = zeros(4,1);

Xpred = modeloEstado4DOF( ...
    Xprev,tau_prev,d_nom,par,Ts);

%% 3. Jacobiana del modelo discreto

A = zeros(8,8);

for i = 1:8

    delta = 1e-6*(1+abs(Xprev(i)));

    dx = zeros(8,1);
    dx(i) = delta;

    Xplus = modeloEstado4DOF( ...
        Xprev+dx,tau_prev,d_nom,par,Ts);

    Xminus = modeloEstado4DOF( ...
        Xprev-dx,tau_prev,d_nom,par,Ts);

    A(:,i) = (Xplus-Xminus)/(2*delta);

end

%% 4. Prediccion de covarianza

Ppred = A*Pprev*A' + Q;

%% 5. Innovacion

innovacion = Y-H*Xpred;

% Correccion de la diferencia angular
innovacion(4) = atan2( ...
    sin(innovacion(4)), ...
    cos(innovacion(4)));

%% 6. Ganancia de Kalman

S = H*Ppred*H' + R;

K = (Ppred*H')/S;

%% 7. Correccion del estado

Xhat = Xpred + K*innovacion;

%% 8. Actualizacion de covarianza
% Forma de Joseph

I8 = eye(8);

L = I8-K*H;

P = L*Ppred*L' + K*R*K';

% Mantener simetria numerica
P = (P+P')/2;

end
