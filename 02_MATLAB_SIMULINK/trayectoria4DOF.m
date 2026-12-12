
function [eta_d, eta_d_dot, eta_d_ddot] = trayectoria4DOF(t)
% TRAYECTORIA BLUEROV2 - 4 DOF
% Sistema de coordenadas NED
% Descenso + circunferencia + ascenso

%% Parametros de trayectoria

H = 2;       % Desplazamiento vertical [m]
R = 1.5;     % Radio [m]

T1 = 15;     % Tiempo de descenso [s]
T2 = 45;     % Tiempo de circunferencia [s]
T3 = 15;     % Tiempo de ascenso [s]

%% Inicializar salidas

eta_d      = zeros(4,1);
eta_d_dot  = zeros(4,1);
eta_d_ddot = zeros(4,1);

%% ETAPA 1: DESCENSO

if t <= T1

    [q, qd, qdd] = perfil(t,T1);

    eta_d      = [0; 0; H*q; 0];
    eta_d_dot  = [0; 0; H*qd; 0];
    eta_d_ddot = [0; 0; H*qdd; 0];

    %% ETAPA 2: CIRCUNFERENCIA

elseif t <= T1+T2

    [q, qd, qdd] = perfil(t-T1,T2);

    a   = 2*pi*q;
    ad  = 2*pi*qd;
    add = 2*pi*qdd;

    % Posicion y orientacion
    eta_d = [R*sin(a);
        R*(1-cos(a));
        H;
        a];

    % Velocidad de referencia
    eta_d_dot = [R*cos(a)*ad;
        R*sin(a)*ad;
        0;
        ad];

    % Aceleracion de referencia
    eta_d_ddot = ...
        [R*cos(a)*add-R*sin(a)*ad^2;
        R*sin(a)*add+R*cos(a)*ad^2;
        0;
        add];

    %% ETAPA 3: ASCENSO

elseif t <= T1+T2+T3

    [q, qd, qdd] = perfil(t-T1-T2,T3);

    eta_d      = [0; 0; H*(1-q); 2*pi];
    eta_d_dot  = [0; 0; -H*qd; 0];
    eta_d_ddot = [0; 0; -H*qdd; 0];

    %% ETAPA 4: POSICION FINAL

else

    eta_d = [0; 0; 0; 2*pi];

end

end

%% PERFIL SUAVE DE QUINTO ORDEN

function [q, qd, qdd] = perfil(t,T)

s = min(max(t/T,0),1);

q = 10*s^3 - 15*s^4 + 6*s^5;

qd = (30*s^2 - 60*s^3 + 30*s^4)/T;

qdd = (60*s - 180*s^2 + 120*s^3)/T^2;

end