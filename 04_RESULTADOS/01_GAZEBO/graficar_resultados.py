#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRAFICADOR DE RESULTADOS DEL BLUEROV2 (GAZEBO + EKF)

Lee un CSV de simulación y genera:
- 14 gráficas PNG.
- metricas_comparativas.csv.
- picos_propulsores.csv.

Uso:
    python graficar_resultados.py
    python graficar_resultados.py "ruta/al/archivo.csv"

Por defecto, el CSV se busca en la misma carpeta que este script.
Los resultados también se guardan en esa carpeta.
"""

# =============================================================================
# 1. LIBRERÍAS Y CONFIGURACIÓN
# =============================================================================

from pathlib import Path
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Guarda las figuras sin abrir ventanas.
import matplotlib.pyplot as plt

CARPETA = Path(__file__).resolve().parent
CSV_PREDETERMINADO = CARPETA / "control_20261211_200017.csv"

TIEMPO_INICIAL = 0
TIEMPO_FINAL = 75
MARCAS_FASE = (15, 60)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 220,
})


# =============================================================================
# 2. FUNCIONES AUXILIARES
# =============================================================================

def envolver_angulo(angulo):
    """Limita el ángulo al intervalo [-pi, pi]."""
    return (angulo + np.pi) % (2 * np.pi) - np.pi


def calcular_rmse(error):
    """Calcula el RMSE por columna: raíz del promedio del error al cuadrado."""
    return np.sqrt(np.mean(error ** 2, axis=0))


def cargar_csv(ruta):
    """Lee el CSV y verifica que estén presentes las columnas necesarias."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el CSV:\n{ruta}\n"
            "Coloca el archivo junto al script o indica su ruta al ejecutarlo."
        )

    datos = pd.read_csv(ruta)
    if datos.empty:
        raise ValueError("El archivo CSV está vacío.")

    columnas = (
        ["t"]
        + [f"{p}_{k}" for p in ("ref", "real", "hat")
           for k in ("x", "y", "z", "psi")]
        + [f"{p}_{k}" for p in ("real", "hat")
           for k in ("u", "v", "w", "r")]
        + [f"F{i}" for i in range(1, 7)]
        + ["dX_hat", "dY_hat", "dZ_hat", "dN_hat"]
    )
    faltantes = [c for c in columnas if c not in datos.columns]
    if faltantes:
        raise ValueError("Faltan columnas en el CSV: " + ", ".join(faltantes))

    return datos


def guardar_figura(figura, nombre):
    """Guarda una figura PNG con formato uniforme y cierra la ventana."""
    figura.tight_layout()
    figura.savefig(CARPETA / nombre, bbox_inches="tight",
                   facecolor="white", dpi=220)
    plt.close(figura)
    print(f"  [OK] {nombre}")


def crear_grafica_temporal(titulo, etiqueta_y):
    """Prepara el formato común de las gráficas cuyo eje X es el tiempo."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set(title=titulo,
           xlabel="Tiempo de simulación [s]",
           ylabel=etiqueta_y,
           xlim=(TIEMPO_INICIAL, TIEMPO_FINAL))
    ax.grid(True, alpha=0.25)

    # Líneas verticales de referencia para distinguir las fases de simulación.
    for instante in MARCAS_FASE:
        ax.axvline(instante, linestyle=":", color="0.5", linewidth=0.8)

    return fig, ax


# =============================================================================
# 3. LECTURA Y PREPARACIÓN DE LOS DATOS
# =============================================================================

def generar_resultados(ruta_csv):
    print("\n" + "=" * 65)
    print("PROCESAMIENTO DE RESULTADOS DEL BLUEROV2")
    print("=" * 65)

    datos = cargar_csv(ruta_csv)
    print(f"CSV leído: {ruta_csv.name}")

    t = datos["t"].to_numpy(dtype=float)

    # Variables de posición y orientación: x, y, z y yaw (psi).
    pose = ["x", "y", "z", "psi"]

    # Velocidades lineales u, v, w y velocidad angular r.
    velocidades = ["u", "v", "w", "r"]

    # Señales deseadas, reales y estimadas.
    ref = datos[[f"ref_{k}" for k in pose]].to_numpy(dtype=float)
    real = datos[[f"real_{k}" for k in pose]].to_numpy(dtype=float)
    hat = datos[[f"hat_{k}" for k in pose]].to_numpy(dtype=float)

    vel_real = datos[[f"real_{k}" for k in velocidades]].to_numpy(dtype=float)
    vel_hat = datos[[f"hat_{k}" for k in velocidades]].to_numpy(dtype=float)

    # Fuerzas comandadas a los seis propulsores.
    fuerzas = datos[[f"F{i}" for i in range(1, 7)]].to_numpy(dtype=float)

    # Error de seguimiento: estado real menos referencia deseada.
    e = real - ref
    e[:, 3] = envolver_angulo(e[:, 3])

    # Error de estimación del EKF: estado real menos estado estimado.
    ee = real - hat
    ee[:, 3] = envolver_angulo(ee[:, 3])

    # Error de estimación de velocidades.
    ev = vel_real - vel_hat

    rmse_xyz = np.sqrt(np.mean(np.sum(e[:, :3] ** 2, axis=1)))
    print(f"Muestras: {len(datos)} | Tiempo final: {t[-1]:.3f} s")
    print(f"RMSE espacial XYZ: {rmse_xyz:.8f} m\n")

    # =========================================================================
    # 4. GRÁFICAS: TRAYECTORIA Y SEGUIMIENTO
    # =========================================================================

    # -------------------------------------------------------------------------
    # IMAGEN 01: Trayectoria 3D.
    # Compara la trayectoria deseada con la ejecutada y marca inicio y final.
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(8, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(*ref[:, :3].T, "--", lw=2, label="Deseada")
    ax.plot(*real[:, :3].T, lw=1.8, label="Ejecutada")
    ax.scatter(*real[0, :3], marker="o", s=26, label="Inicio")
    ax.scatter(*real[-1, :3], marker="x", s=45, label="Final")
    ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="Profundidad z [m]",
           title="Trayectoria tridimensional en Gazebo")
    ax.invert_zaxis()  # Profundidad positiva hacia abajo.
    ax.set_box_aspect((3, 3, 2))
    ax.view_init(elev=24, azim=-59)
    ax.legend(loc="upper left")
    fig.subplots_adjust(left=0.04, right=0.82, bottom=0.06, top=0.91)
    fig.savefig(CARPETA / "01_trayectoria_3D.png",
                facecolor="white", dpi=220)
    plt.close(fig)
    print("  [OK] 01_trayectoria_3D.png")

    # -------------------------------------------------------------------------
    # IMAGEN 02: Trayectoria horizontal XY.
    # Proyección en el plano horizontal; permite comparar el recorrido circular.
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(ref[:, 0], ref[:, 1], "--", lw=2, label="Deseada")
    ax.plot(real[:, 0], real[:, 1], lw=1.8, label="Ejecutada")
    ax.set(title="Trayectoria horizontal del BlueROV2",
           xlabel="x [m]", ylabel="y [m]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend()
    guardar_figura(fig, "02_trayectoria_XY.png")

    # -------------------------------------------------------------------------
    # IMAGEN 03: Seguimiento de posición X, Y y Z.
    # Compara las posiciones reales con las referencias deseadas a lo largo
    # del tiempo. Las líneas discontinuas son las referencias.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal("Seguimiento de posición", "Posición [m]")
    for i, k in enumerate(pose[:3]):
        linea, = ax.plot(t, real[:, i], label=f"{k} ejecutada")
        ax.plot(t, ref[:, i], "--", color=linea.get_color(),
                alpha=0.8, label=f"{k} deseada")
    ax.legend(ncol=3)
    guardar_figura(fig, "03_seguimiento_posicion.png")

    # -------------------------------------------------------------------------
    # IMAGEN 04: Seguimiento de orientación yaw.
    # Compara el ángulo yaw real con el ángulo yaw deseado.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal("Seguimiento de orientación yaw", "Yaw [rad]")
    ax.plot(t, ref[:, 3], "--", label="Deseado")
    ax.plot(t, real[:, 3], label="Ejecutado")
    ax.legend()
    guardar_figura(fig, "04_seguimiento_yaw.png")

    # =========================================================================
    # 5. GRÁFICAS: ERRORES DE SEGUIMIENTO
    # =========================================================================

    # -------------------------------------------------------------------------
    # IMAGEN 05: Error real de seguimiento XYZ.
    # e_x = x_real - x_deseada; e_y = y_real - y_deseada;
    # e_z = z_real - z_deseada. Un error cercano a cero indica mejor seguimiento.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "Error real de seguimiento de posición", "Error [m]")
    for i, k in enumerate(pose[:3]):
        ax.plot(t, e[:, i], label=f"e{k}")
    ax.legend(ncol=3)
    guardar_figura(fig, "05_error_seguimiento_xyz.png")

    # -------------------------------------------------------------------------
    # IMAGEN 06: Error real de seguimiento de yaw.
    # Diferencia angular entre yaw real y deseado, envuelta entre -pi y pi.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "Error real de seguimiento de yaw", "Error angular [rad]")
    ax.plot(t, e[:, 3], label="Error yaw")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.legend()
    guardar_figura(fig, "06_error_seguimiento_yaw.png")

    # =========================================================================
    # 6. GRÁFICAS: ERRORES DE ESTIMACIÓN DEL EKF AUMENTADO
    # =========================================================================

    # -------------------------------------------------------------------------
    # IMAGEN 07: Error de estimación EKF en posición XYZ.
    # Compara posición real y estimada en los ejes x, y y z.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "EKF aumentado: error de estimación de posición", "Error [m]")
    for i, k in enumerate(pose[:3]):
        ax.plot(t, ee[:, i], label=f"e{k} del EKF", lw=1)
    ax.legend(ncol=3)
    guardar_figura(fig, "07_error_EKF_posicion.png")

    # -------------------------------------------------------------------------
    # IMAGEN 08: Error de estimación EKF en yaw.
    # Diferencia entre el yaw real y el yaw estimado por el observador.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "EKF aumentado: error de estimación de yaw", "Error [rad]")
    ax.plot(t, ee[:, 3], label="Yaw real - estimado", lw=1)
    ax.legend()
    guardar_figura(fig, "08_error_EKF_yaw.png")

    # -------------------------------------------------------------------------
    # IMAGEN 09: Error de estimación de velocidades lineales.
    # Presenta los errores de u, v y w (velocidades lineales).
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "EKF aumentado: error de velocidades lineales", "Error [m/s]")
    for i, k in enumerate(velocidades[:3]):
        ax.plot(t, ev[:, i], label=f"e{k}", lw=1)
    ax.legend(ncol=3)
    guardar_figura(fig, "09_error_EKF_velocidades.png")

    # -------------------------------------------------------------------------
    # IMAGEN 10: Error de estimación de velocidad angular r.
    # Compara la velocidad angular real y la estimada por el EKF.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "EKF aumentado: error de velocidad angular", "Error [rad/s]")
    ax.plot(t, ev[:, 3], label="r real - estimada", lw=1)
    ax.legend()
    guardar_figura(fig, "10_error_EKF_r.png")

    # =========================================================================
    # 7. GRÁFICAS: ACCIONES DE CONTROL Y PERTURBACIONES ESTIMADAS
    # =========================================================================

    # -------------------------------------------------------------------------
    # IMAGEN 11: Fuerzas comandadas a los seis propulsores.
    # Muestra las señales F1, F2, F3, F4, F5 y F6 registradas en el CSV.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "Comandos de fuerza de los seis propulsores",
        "Fuerza comandada [N]")
    for i in range(6):
        ax.plot(t, fuerzas[:, i], label=f"F{i + 1}", lw=1)
    ax.legend(ncol=3)
    guardar_figura(fig, "11_fuerzas_propulsores.png")

    # -------------------------------------------------------------------------
    # IMAGEN 12: Fuerzas de perturbación estimadas por el EKF.
    # Grafica dX_hat, dY_hat y dZ_hat, correspondientes a las perturbaciones
    # de fuerza estimadas en los ejes X, Y y Z.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "EKF aumentado: fuerzas de perturbación estimadas",
        "Fuerza estimada [N]")
    for columna in ("dX_hat", "dY_hat", "dZ_hat"):
        ax.plot(t, datos[columna], label=columna.replace("_hat", ""), lw=1)
    ax.legend()
    guardar_figura(fig, "12_perturbaciones_fuerza_estimadas.png")

    # -------------------------------------------------------------------------
    # IMAGEN 13: Momento de perturbación estimado.
    # Grafica dN_hat, el momento de perturbación estimado (N·m).
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "EKF aumentado: momento de perturbación estimado",
        "Momento estimado [N·m]")
    ax.plot(t, datos["dN_hat"], label="dN estimado", lw=1)
    ax.legend()
    guardar_figura(fig, "13_perturbacion_momento_estimado.png")

    # -------------------------------------------------------------------------
    # IMAGEN 14: Error espacial de seguimiento.
    # Norma euclidiana: sqrt(e_x^2 + e_y^2 + e_z^2).
    # Resume en una sola curva la distancia entre posición real y deseada.
    # -------------------------------------------------------------------------
    fig, ax = crear_grafica_temporal(
        "Error espacial de seguimiento", "Norma del error XYZ [m]")
    error_espacial = np.linalg.norm(e[:, :3], axis=1)
    ax.plot(t, error_espacial, label="Error espacial")
    ax.legend()
    guardar_figura(fig, "14_error_espacial.png")

    # =========================================================================
    # 8. EXPORTACIÓN DE TABLAS CSV
    # =========================================================================

    # -------------------------------------------------------------------------
    # 8.1. Métricas comparativas Simulink - Gazebo.
    # Los RMSE de Simulink son valores de referencia introducidos manualmente.
    # Los RMSE de Gazebo y máximos absolutos se calculan con los datos del CSV.
    # Si cambian los resultados de Simulink, actualizar las listas siguientes.
    # -------------------------------------------------------------------------
    comparaciones = [
        ("Seguimiento", pose, ["m", "m", "m", "rad"], e,
         [0.0177, 0.0123, 0.0180, 0.0107]),
        ("EKF posición/orientación", pose, ["m", "m", "m", "rad"], ee,
         [0.0068, 0.0063, 0.0038, 0.0057]),
        ("EKF velocidades", velocidades, ["m/s", "m/s", "m/s", "rad/s"], ev,
         [0.0098, 0.0087, 0.0063, 0.0137]),
    ]

    filas = []
    for nombre, variables, unidades, error, rmse_simulink in comparaciones:
        rmse_gazebo = calcular_rmse(error)
        max_abs = np.max(np.abs(error), axis=0)

        for i, variable in enumerate(variables):
            filas.append([
                nombre, variable, unidades[i],
                rmse_simulink[i], rmse_gazebo[i], max_abs[i]
            ])

    tabla_metricas = pd.DataFrame(
        filas,
        columns=[
            "indicador", "variable", "unidad",
            "rmse_simulink_reportado", "rmse_gazebo", "max_abs_gazebo"
        ],
    )
    tabla_metricas.to_csv(CARPETA / "metricas_comparativas.csv", index=False)
    print("  [OK] metricas_comparativas.csv")

    # -------------------------------------------------------------------------
    # 8.2. Picos de fuerza de los propulsores.
    # Calcula el máximo valor absoluto de cada fuerza F1 ... F6.
    # -------------------------------------------------------------------------
    tabla_picos = pd.DataFrame({
        "propulsor": [f"F{i}" for i in range(1, 7)],
        "pico_comando_N": np.max(np.abs(fuerzas), axis=0),
    })
    tabla_picos.to_csv(CARPETA / "picos_propulsores.csv", index=False)
    print("  [OK] picos_propulsores.csv")

    print("\n" + "=" * 65)
    print("PROCESAMIENTO FINALIZADO")
    print("Se generaron 14 gráficas PNG y 2 tablas CSV.")
    print(f"Ubicación: {CARPETA}")
    print("=" * 65 + "\n")


# =============================================================================
# 9. INICIO DEL PROGRAMA
# =============================================================================

if __name__ == "__main__":
    # Permite usar un CSV alternativo desde la terminal.
    # Si no se indica una ruta, se utiliza el CSV predeterminado.
    archivo = Path(sys.argv[1]) if len(sys.argv) > 1 else CSV_PREDETERMINADO
    generar_resultados(archivo)