
%% PRUEBA DEL EKF - BLUEROV2 4DOF

close all;

%% 1. Cargar parametros existentes

Parametros_BlueROV2_4DOF;

rng(10);

Ts = 0.02;
t = 0:Ts:75;
N = length(t);

%% 2. Ruido de medicion

sigma_med = [0.03;
             0.03;
             0.01;
             pi/180];

R_EKF = diag(sigma_med.^2);

%% 3. Ruido de proceso por paso

sigma_proc = [0.0005;
              0.0005;
              0.0005;
              0.0005;
              0.003;
              0.003;
              0.003;
              0.003];

Q_EKF = diag(sigma_proc.^2);

%% 4. Covarianza inicial

P0 = diag([0.2; 0.2; 0.2; 0.2; ...
           0.1; 0.1; 0.1; 0.1].^2);

P = P0;

%% 5. Almacenamiento

Xreal = zeros(8,N);
Xest = zeros(8,N);
Ymed = zeros(4,N);

%% 6. Condiciones iniciales

Xreal(:,1) = zeros(8,1);

% El estimador comienza con errores
Xest(:,1) = [0.10;
            -0.10;
             0.15;
             0.10;
             0;
             0;
             0;
             0];

%% 7. Perturbaciones externas

d_ensayo = [2; -1.5; 3; 0.03];


%% CONFIGURACION DEL EKF AUMENTADO

Xaug = zeros(12,N);

% Mismos errores iniciales del EKF original
Xaug(1:8,1) = Xest(:,1);

% Perturbaciones inicialmente desconocidas
Xaug(9:12,1) = zeros(4,1);

% Covarianza inicial aumentada
Paug = blkdiag(P0, ...
    diag([3; 3; 4; 0.1].^2));

% Covarianza de perturbaciones por paso
Qd = diag([0.01; 0.01; 0.01; 0.0005].^2);

% Covarianza total del proceso
Qaug = blkdiag(Q_EKF,Qd);

%% 8. Primera medicion

Ymed(:,1) = Xreal(1:4,1) ...
            + sigma_med.*randn(4,1);

Ymed(4,1) = atan2( ...
    sin(Ymed(4,1)),cos(Ymed(4,1)));

%% 9. Simulacion

for k = 2:N

    % Trayectoria de referencia
    [ed,edd,eddd] = trayectoria4DOF(t(k-1));

    % Estados reales para probar el SMC
    eta = Xreal(1:4,k-1);
    nu = Xreal(5:8,k-1);

    % Controlador SMC
    tau = controladorSMC4DOF( ...
        eta,nu,ed,edd,eddd,par4);

    % Asignacion ideal de propulsores
    F = T4_pinv*tau;
    tau_aplicada = T4*F;

    % Evolucion del sistema real
    Xreal(:,k) = modeloEstado4DOF( ...
        Xreal(:,k-1),tau_aplicada, ...
        d_ensayo,par4,Ts);

    % Mediciones con ruido
    Ymed(:,k) = Xreal(1:4,k) ...
                + sigma_med.*randn(4,1);

    % Medicion angular entre -pi y pi
    Ymed(4,k) = atan2( ...
        sin(Ymed(4,k)),cos(Ymed(4,k)));

    % Estimacion EKF
    [Xest(:,k),P] = ekf4DOF( ...
        Xest(:,k-1),P,tau_aplicada, ...
        Ymed(:,k),par4,Ts,Q_EKF,R_EKF);

    % Estimacion mediante EKF aumentado
    [Xaug(:,k),Paug] = ekfAumentado4DOF( ...
        Xaug(:,k-1),Paug,tau_aplicada, ...
        Ymed(:,k),par4,Ts,Qaug,R_EKF);


end

%% 10. Error de estimacion

error_EKF = Xreal-Xest;

error_EKF(4,:) = atan2( ...
    sin(error_EKF(4,:)), ...
    cos(error_EKF(4,:)));

%% 11. Calculo del RMSE despues de 5 s

idx = t>=5;

RMSE = sqrt(mean(error_EKF(:,idx).^2,2));

nombres = {'x';'y';'z';'psi'; ...
           'u';'v';'w';'r'};

disp('RMSE DEL EKF:');

disp(table(nombres,RMSE));

%% 12. Grafica de posiciones

figure('Color','w');

for i = 1:4

    subplot(2,2,i);

    plot(t,Xreal(i,:),'b','LineWidth',1.5);
    hold on;

    med = Ymed(i,:);

    % Mostrar yaw medido de forma continua
    if i == 4
        med = Xreal(i,:) + atan2( ...
            sin(med-Xreal(i,:)), ...
            cos(med-Xreal(i,:)));
    end

    plot(t,med,'Color',[0.75 0.75 0.75]);

    plot(t,Xest(i,:),'r--','LineWidth',1.2);

    grid on;
    xlabel('Tiempo [s]');
    title(nombres{i});

    legend('Real','Medido','Estimado');

end

sgtitle('EKF - Estimacion de posiciones');

%% 13. Grafica de velocidades

figure('Color','w');

for i = 5:8

    subplot(2,2,i-4);

    plot(t,Xreal(i,:),'b','LineWidth',1.5);
    hold on;

    plot(t,Xest(i,:),'r--','LineWidth',1.2);

    grid on;
    xlabel('Tiempo [s]');
    title(nombres{i});

    legend('Real','Estimado');

end

sgtitle('EKF - Estimacion de velocidades');

%% 14. Error de estimacion

figure('Color','w');

subplot(2,1,1);

plot(t,error_EKF(1:4,:)','LineWidth',1.1);

grid on;
xlabel('Tiempo [s]');
legend('e_x','e_y','e_z','e_psi');
title('Errores de estimacion de posicion');

subplot(2,1,2);

plot(t,error_EKF(5:8,:)','LineWidth',1.1);

grid on;
xlabel('Tiempo [s]');
legend('e_u','e_v','e_w','e_r');
title('Errores de estimacion de velocidad');

sgtitle('Desempeno del filtro EKF');


%% COMPARACION DE LOS DOS EKF

error_aug = Xreal-Xaug(1:8,:);

% Error angular
error_aug(4,:) = atan2( ...
    sin(error_aug(4,:)), ...
    cos(error_aug(4,:)));

% Evaluacion despues de 5 segundos
idx = t>=5;

RMSE_original = RMSE;

RMSE_aumentado = sqrt( ...
    mean(error_aug(:,idx).^2,2));

Mejora_porcentaje = 100*( ...
    RMSE_original-RMSE_aumentado) ...
    ./RMSE_original;

disp('COMPARACION DE FILTROS EKF:');

disp(table(nombres, ...
    RMSE_original, ...
    RMSE_aumentado, ...
    Mejora_porcentaje));

%% GRAFICA DE PERTURBACIONES ESTIMADAS

figure('Color','w');

titulos = {'Perturbacion X [N]', ...
    'Perturbacion Y [N]', ...
    'Perturbacion Z [N]', ...
    'Momento Yaw [N m]'};

for i = 1:4

    subplot(2,2,i);

    plot(t,d_ensayo(i)*ones(size(t)), ...
        'b','LineWidth',1.5);

    hold on;

    plot(t,Xaug(i+8,:),'r--', ...
        'LineWidth',1.2);

    grid on;

    xlabel('Tiempo [s]');
    title(titulos{i});

    legend('Real','Estimada');

end

sgtitle('EKF - Estimacion de perturbaciones');

%% COMPARACION DE ERRORES RMSE

figure('Color','w');

subplot(2,1,1);

bar([RMSE_original(1:4), ...
    RMSE_aumentado(1:4)]);

xticklabels({'x','y','z','psi'});

legend('EKF original','EKF aumentado');
title('RMSE de posiciones y orientacion');
grid on;

subplot(2,1,2);

bar([RMSE_original(5:8), ...
    RMSE_aumentado(5:8)]);

xticklabels({'u','v','w','r'});

legend('EKF original','EKF aumentado');
title('RMSE de velocidades');
grid on;
