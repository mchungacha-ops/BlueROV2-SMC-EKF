
%% PARAMETROS DEL BLUEROV2 - MODELO 4 DOF
% Proyecto: SMC + EKF
% Coordenadas: NED
% DOF: Surge, Sway, Heave, Yaw

clc;

%% 1. PARAMETROS FISICOS

m  = 11.5;       % Masa del ROV [kg]
Iz = 0.16;       % Inercia en yaw [kg*m^2]

W = 112.8;       % Peso [N]
B_buoy = 114.8;  % Flotabilidad [N]

g = 9.82;        % Gravedad [m/s^2]

%% 2. MASAS AÑADIDAS

Xudot = 5.5;
Yvdot = 12.7;
Zwdot = 14.57;
Nrdot = 0.12;

%% 3. MATRIZ DE MASA 4 DOF

M11 = m + Xudot;
M22 = m + Yvdot;
M33 = m + Zwdot;
M44 = Iz + Nrdot;

M4 = diag([M11 M22 M33 M44]);

%% 4. AMORTIGUAMIENTO LINEAL

Xu = 4.03;
Yv = 6.22;
Zw = 5.18;
Nr = 0.07;

%% 5. AMORTIGUAMIENTO CUADRATICO

Xuu = 18.18;
Yvv = 21.66;
Zww = 36.99;
Nrr = 1.55;

%% 6. FUERZAS DE RESTAURACION

% Convencion NED: eje z positivo hacia abajo

g4 = [0; 0; -(W-B_buoy); 0];

%% 7. CONDICIONES INICIALES

eta0 = zeros(4,1);
nu0  = zeros(4,1);

tau0 = zeros(4,1);
d0   = zeros(4,1);

%% 8. MOSTRAR RESULTADOS

disp('MATRIZ DE MASA M4:');
disp(M4);

disp('VECTOR DE RESTAURACION g4:');
disp(g4);

disp('PARAMETROS CARGADOS CORRECTAMENTE');

%% PARAMETROS PARA SIMULINK

par4 = [m Xudot Yvdot Zwdot Iz Nrdot ...
    Xu Yv Zw Nr Xuu Yvv Zww Nrr ...
    (W-B_buoy)]';

nu0 = zeros(4,1);

% Condiciones iniciales de la cinemática
eta0 = zeros(4,1);


%% MATRIZ DE PROPULSION - 6 PROPULSORES

T4 = [ 0.707,  0.707, -0.707, -0.707, 0, 0;
    -0.707,  0.707, -0.707,  0.707, 0, 0;
    0,      0,      0,      0,     1, 1;
    -0.167,  0.167,  0.175, -0.175, 0, 0];

% Pseudoinversa de Moore-Penrose
T4_pinv = pinv(T4);

% Comprobacion de rango
disp('Rango de la matriz de propulsion:');
disp(rank(T4));

disp('Matriz de propulsion cargada');