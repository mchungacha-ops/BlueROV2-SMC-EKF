"""SMC + EKF aumentado 4DOF. Adaptacion de los archivos MATLAB del proyecto.
Ejecutar dentro de C:\\Gazebo_ROV con pixi run python control_bluerov2_v3.py.
Solo simulacion. No controla hardware real. No utiliza ROS 2 en este modo.
"""
import os
# Evitar la sobrecarga de muchos hilos BLAS para matrices de 12x12.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import math
import time
import threading
from collections import deque
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET
import numpy as np

M = np.array([17., 24.2, 26.07, .28])
DL = np.array([4.03, 6.22, 5.18, .07])
DQ = np.array([18.18, 21.66, 36.99, 1.55])
G = np.array([0., 0., 2., 0.])
LAM = np.array([.8,.8,.8,1.])
K = np.ones(4)
RHO = np.array([.35,.35,.35,.5])
PHI = .05
SIGMA = np.array([.03,.03,.01,np.pi/180])
R = np.diag(SIGMA**2)
Q = np.diag(np.array([.0005]*4+[.003]*4+[.01]*3+[.0005])**2)
P0 = np.diag(np.array([.2]*4+[.1]*4+[3,3,4,.1])**2)
X0 = np.array([.1,-.1,.15,.1]+[0.]*8)
H = np.eye(4,12)
FLU_FRD = np.diag([1.,-1.,-1.])

def wrap(a): return np.arctan2(np.sin(a),np.cos(a))

def J(psi):
    c,s=np.cos(psi),np.sin(psi)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])

def dynamics(nu,tau,d):
    u,v,w,r=nu
    # dinamica4DOF.m: C(nu) @ nu (igual al bloque planta para estos estados)
    cv=np.array([-M[1]*v*r,M[0]*u*r,0,(M[1]-M[0])*u*v])
    return (tau+d-cv-(DL+DQ*np.abs(nu))*nu-G)/M

def model(x,tau,dt):
    d=x[8:]
    def f(z): return np.r_[J(z[3])@z[4:8],dynamics(z[4:8],tau,d)]
    z=x[:8]; a=f(z); b=f(z+dt*a/2); c=f(z+dt*b/2); e=f(z+dt*c)
    return np.r_[z+dt*(a+2*b+2*c+e)/6,d]

def predict(x,p,tau,dt):
    xp=model(x,tau,dt)
    a=np.empty((12,12))
    for i in range(12):
        h=1e-6*(1+abs(x[i])); dx=np.zeros(12); dx[i]=h
        a[:,i]=(model(x+dx,tau,dt)-model(x-dx,tau,dt))/(2*h)
    pp=a@p@a.T+Q*(dt/.02) # adaptar covarianza por paso a odometria de Gazebo
    return xp, (pp+pp.T)/2

def ekf(x,p,tau,y,dt):
    # Ante mensajes omitidos, propagar el estado y P en pasos pequenos
    # con la ultima fuerza aplicada; corregir solo con la medicion real nueva.
    steps=max(1,math.ceil(dt/.050000001))
    for _ in range(steps):
        x,p=predict(x,p,tau,dt/steps)
    xp,pp=x,p
    inn=y-H@xp; inn[3]=wrap(inn[3])
    gain=np.linalg.solve(H@pp@H.T+R,H@pp).T
    x=xp+gain@inn
    l=np.eye(12)-gain@H; p=l@pp@l.T+gain@R@gain.T
    return x,(p+p.T)/2

def profile(t,T):
    s=np.clip(t/T,0,1)
    return 10*s**3-15*s**4+6*s**5,(30*s*s-60*s**3+30*s**4)/T,(60*s-180*s*s+120*s**3)/T**2

def trajectory(t):
    if t<=15:
        q,v,a=profile(t,15); return np.array([0,0,2*q,0]),np.array([0,0,2*v,0]),np.array([0,0,2*a,0])
    if t<=60:
        q,v,a=np.array(profile(t-15,45))*2*np.pi; s,c=np.sin(q),np.cos(q); rad=1.5
        return np.array([rad*s,rad*(1-c),2,q]),np.array([rad*c*v,rad*s*v,0,v]),np.array([rad*(c*a-s*v*v),rad*(s*a+c*v*v),0,a])
    q,v,a=profile(t-60,15)
    return np.array([0,0,2*(1-q),2*np.pi]),np.array([0,0,-2*v,0]),np.array([0,0,-2*a,0])

def smc(x,t):
    eta,nu=x[:4],x[4:8]; ed,vd,ad=trajectory(t)
    j=J(eta[3]); c,b=np.cos(eta[3]),np.sin(eta[3]); jd=nu[3]*np.array([[-b,-c,0,0],[c,-b,0,0],[0,0,0,0],[0,0,0,0]])
    e=eta-ed; e[3]=wrap(e[3]); ev=j@nu-vd; s=ev+LAM*e
    ac=ad-LAM*ev-K*s-RHO*np.clip(s/PHI,-1,1)
    tau=M*(j.T@(ac-jd@nu)-dynamics(nu,np.zeros(4),np.zeros(4)))
    return tau,s,ed

def rot(roll,pitch,yaw):
    a,b,c=np.cos([roll,pitch,yaw]); d,e,f=np.sin([roll,pitch,yaw])
    return np.array([[c,-f,0],[f,c,0],[0,0,1]])@np.array([[b,0,e],[0,1,0],[-e,0,b]])@np.array([[1,0,0],[0,a,-d],[0,d,a]])

def allocation(path):
    root=ET.parse(path).getroot(); cols=[]
    for i in range(1,7):
        joint=root.find(f"joint[@name='thruster{i}']")
        if joint is None: raise ValueError(f'No existe thruster{i} en URDF')
        orig=joint.find('origin'); pos=np.fromstring(orig.get('xyz','0 0 0'),sep=' '); angles=np.fromstring(orig.get('rpy','0 0 0'),sep=' ')
        axis=np.fromstring(joint.find('axis').get('xyz'),sep=' '); axis=axis/np.linalg.norm(axis)
        force=FLU_FRD@rot(*angles)@axis; pos=FLU_FRD@pos
        cols.append(np.r_[force,np.cross(pos,force)[2]])
    t=np.array(cols).T
    if np.linalg.matrix_rank(t)!=4: raise ValueError('Matriz de asignacion sin rango 4')
    return t

def allocate(t,tau,limit):
    f=np.linalg.pinv(t)@tau
    scale=max(1.,np.max(np.abs(f))/limit)
    return f/scale

def yaw_rp(q):
    x,y,z,w=q.x,q.y,q.z,q.w
    return (math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)),math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),math.asin(float(np.clip(2*(w*y-z*x),-1,1))))

ODOM_PERIOD = .05  # 20 Hz: configuracion original del SDF
MAX_GAP = 1.5     # salto de tiempo simulado maximo recuperable
WATCHDOG = 2.0    # segundos de pared sin mensajes nuevos

def choose_clock(samples):
    # Cada registro contiene numero de mensaje, tiempo simulado y llegada monotona.
    a=np.asarray(samples,dtype=float)
    if len(a)<10: raise RuntimeError(f'Odometria demasiado lenta: {len(a)} muestras en calibracion.')
    ds=np.diff(a[:,1]); dw=np.diff(a[:,2]); n=a[-1,0]-a[0,0]
    span=a[-1,1]-a[0,1]; expected=n*ODOM_PERIOD
    positive=ds[ds>1e-7]
    print(f'Calibracion: {len(a)} mensajes, reloj sim {span:.3f}s, llegada {a[-1,2]-a[0,2]:.3f}s; mediana de saltos positivos {np.median(positive) if len(positive) else 0:.6f}s',flush=True)
    if np.any(ds < -1e-7): raise RuntimeError('El reloj retrocedio durante la calibracion.')
    if len(positive)>.8*len(ds) and .035<=np.median(positive)<=.085 and abs(span-expected)<=max(.2,.12*expected):
        return 'stamp'
    # Si llegan muestras a 20Hz pero los sellos temporales no tienen resolucion
    # subsegundo util, contar mensajes; no inventar muestras cuando realmente faltan.
    if (n>=25 and span>=1. and abs(span-expected)<=1.1
            and np.median(dw)<.25 and np.max(dw)<.65
            and (np.mean(ds<.01)>.6)):
        return 'count'
    raise RuntimeError('Frecuencia o reloj de odometria anormal. No se inicia el control. Guarda la salida de calibracion.')

def main(args):
    from gz.transport13 import Node
    from gz.msgs10.odometry_pb2 import Odometry
    from gz.msgs10.double_pb2 import Double
    # Marcador visual opcional: si la GUI no ofrece Marker, el control SMC sigue igual.
    try:
        from gz.msgs10.marker_pb2 import Marker
        from gz.msgs10.empty_pb2 import Empty
        marker_enabled = True
        trail_marker = Marker()
        trail_marker.ns = 'BlueROV2_SMC_trajectory'
        trail_marker.id = 1
        trail_marker.type = 3       # LINE_STRIP (Gazebo Marker enum)
        trail_marker.action = 0     # ADD_MODIFY
        trail_marker.pose.orientation.w = 1.0
        trail_marker.scale.x = 0.035
        trail_marker.material.diffuse.r = 0.0
        trail_marker.material.diffuse.g = 0.95
        trail_marker.material.diffuse.b = 1.0
        trail_marker.material.diffuse.a = 1.0
        trail_marker.material.emissive.r = 0.0
        trail_marker.material.emissive.g = 0.45
        trail_marker.material.emissive.b = 0.65
        trail_marker.material.emissive.a = 1.0
        trail_points = []
        print('Trayectoria visual: LINE_STRIP habilitado; se usara el servicio /marker.', flush=True)
    except Exception as marker_error:
        marker_enabled = False
        trail_marker = None
        trail_points = []
        print(f'Aviso: marcador visual no disponible ({marker_error}). El control sigue normal.', flush=True)
    tmat=allocation(Path('bluerov2_windows.urdf'))
    print('Matriz de asignacion Gazebo (FRD):\n',np.round(tmat,4),flush=True)
    node=Node(); lock=threading.Lock(); state=[None]; seq=[0]; history=deque(maxlen=250)
    def send_trail_marker():
        # MarkerManager de Gazebo ofrece /marker como SERVICIO, no como topico.
        ok, _reply = node.request('/marker', trail_marker, Marker, Empty, 500)
        if not ok:
            raise RuntimeError('El servicio /marker no acepto el marcador (timeout o servicio no disponible).')
    def callback(msg):
        p=msg.pose.position; q=msg.pose.orientation; l=msg.twist.linear; a=msg.twist.angular
        yaw,roll,pitch=yaw_rp(q); stamp=msg.header.stamp
        raw=stamp.sec+stamp.nsec*1e-9; wall=time.monotonic()
        with lock:
            seq[0]+=1
            state[0]=(raw,np.array([p.x,p.y,p.z]),yaw,roll,pitch,np.array([l.x,-l.y,-l.z,-a.z]),seq[0],wall)
            history.append((seq[0],raw,wall))
    if not node.subscribe(Odometry,'/model/bluerov2/odometry',callback): raise RuntimeError('No se pudo suscribir a odometria')
    pubs=[node.advertise(f'/bluerov2/thruster{i}/cmd',Double) for i in range(1,7)]
    def send(f):
        ok=True
        for pub,val in zip(pubs,f):
            m=Double(); m.data=float(val); ok=bool(pub.publish(m)) and ok
        return ok
    def read():
        with lock: return state[0]
    def zero():
        for _ in range(4):
            send(np.zeros(6)); time.sleep(.05)
    start=time.monotonic(); data=None
    print('Esperando odometria: Gazebo debe estar en PLAY.',flush=True)
    while time.monotonic()-start<10:
        data=read()
        if data is not None: break
        time.sleep(.03)
    if data is None: raise RuntimeError('No llego odometria en 10 s. Comprueba PLAY y terminal del servidor.')
    # Calibrar sin aplicar fuerzas. Distinguir saltos del sello de perdida real.
    zero()
    print('Calibrando reloj de odometria...',flush=True)
    time.sleep(3.5)
    with lock: samples=list(history); data=state[0]
    try: clock=choose_clock(samples)
    except RuntimeError:
        zero()
        getattr(node, 'unsubscribe', lambda topic: None)('/model/bluerov2/odometry')
        raise
    t0,pos0,yaw0,_,_,_,seq0,wall0=data
    print('Reloj seleccionado:', 'marcas de Gazebo' if clock=='stamp' else 'conteo de mensajes a 20 Hz (reloj estimado)',flush=True)
    c,b=np.cos(yaw0),np.sin(yaw0); world_to_local=np.array([[c,b,0],[b,-c,0],[0,0,-1]])
    if marker_enabled:
        try:
            first = trail_marker.point.add()
            first.x, first.y, first.z = float(pos0[0]), float(pos0[1]), float(pos0[2])
            send_trail_marker()
            trail_points.append(pos0.copy())
            print('Marcador inicial enviado a Gazebo.', flush=True)
        except Exception as marker_error:
            marker_enabled = False
            print(f'Aviso: no se pudo iniciar la trayectoria visual ({marker_error}).', flush=True)
    x=X0.copy(); p=P0.copy(); tau_prev=np.zeros(4); last=t0; last_seq=seq0; last_rx_wall=wall0; yaw_un=0.; yaw_last=yaw0
    rng=np.random.default_rng(10); out=Path('Resultados_Gazebo'); out.mkdir(exist_ok=True)
    csvpath=out/('control_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.csv')
    labels=['x','y','z','psi']; nlabels=['u','v','w','r']
    header=['t']+[f'{prefix}_{k}' for prefix in ('ref','real','med','hat','error','s') for k in labels]+[f'{prefix}_{k}' for prefix in ('real','hat') for k in nlabels]+['dX_hat','dY_hat','dZ_hat','dN_hat']+[f'F{i}' for i in range(1,7)]+['roll','pitch','dt','stamp_gazebo','seq_odom','clock_mode']
    print('Registro:',csvpath,flush=True)
    print('Origen local:',pos0,'yaw:',yaw0,flush=True)
    print('Control iniciado. Duracion 75 s de simulacion. Ctrl+C detiene.',flush=True)
    last_wall=time.monotonic(); next_print=0; errors=[]; ee=[]; forces=[]; gaps=0; max_dt=0.
    try:
        with csvpath.open('w',newline='',encoding='utf-8') as fp:
            writer=csv.writer(fp); writer.writerow(header)
            while True:
                data=read(); raw,pos,yaw,roll,pitch,nu,n,rxwall=data
                if n==last_seq:
                    if time.monotonic()-last_wall>WATCHDOG: raise RuntimeError('Odometria detenida; se envian fuerzas cero.')
                    time.sleep(.004); continue
                stamp=raw if clock=='stamp' else t0+(n-seq0)*ODOM_PERIOD
                dt=stamp-last
                if dt< -1e-6: raise RuntimeError('Reloj reiniciado; volver a iniciar controlador.')
                if dt<.015:
                    if time.monotonic()-last_wall>WATCHDOG: raise RuntimeError('Reloj de odometria detenido.')
                    time.sleep(.004); continue
                if clock=='count' and (abs(raw-stamp)>1.15 or rxwall-last_rx_wall>.65):
                    raise RuntimeError('Reloj estimado no concuerda con Gazebo o se perdieron mensajes.')
                if dt>MAX_GAP or time.monotonic()-rxwall>WATCHDOG or rxwall-last_rx_wall>WATCHDOG:
                    raise RuntimeError(f'Perdida prolongada de odometria: dt={dt:.3f} s; modo {clock}')
                max_dt=max(max_dt,dt)
                if dt>.075:
                    gaps+=1
                    if gaps<=5 or gaps%20==0:
                        print(f'Aviso: salto odometria {dt:.3f} s; prediccion subdividida (total {gaps})',flush=True)
                last_wall=time.monotonic(); last_rx_wall=rxwall; last_seq=n
                last=stamp; elapsed=stamp-t0
                yaw_un-=float(wrap(yaw-yaw_last)); yaw_last=yaw
                eta=np.r_[world_to_local@(pos-pos0),yaw_un]
                # Acumular puntos en coordenadas del mundo y dibujar una linea cian persistente.
                if marker_enabled and (not trail_points or np.linalg.norm(pos-trail_points[-1]) >= 0.025):
                    try:
                        pt = trail_marker.point.add()
                        pt.x, pt.y, pt.z = float(pos[0]), float(pos[1]), float(pos[2])
                        send_trail_marker()
                        trail_points.append(pos.copy())
                    except Exception as marker_error:
                        marker_enabled = False
                        print(f'Aviso: se desactivo el marcador visual ({marker_error}).', flush=True)
                if not np.all(np.isfinite(np.r_[eta,nu])): raise RuntimeError('Odometria no finita')
                if max(abs(roll),abs(pitch))>np.deg2rad(35) or np.linalg.norm(eta[:3])>8:
                    raise RuntimeError('Salida de limites de simulacion 4DOF (inclinacion o distancia).')
                y=eta+rng.normal(0,SIGMA); y[3]=wrap(y[3])
                x,p=ekf(x,p,tau_prev,y,dt)
                tau,s,ref=smc(x,elapsed)
                if not np.all(np.isfinite(tau)): raise RuntimeError('Control no finito')
                f=allocate(tmat,tau,args.limit)
                if not send(f): raise RuntimeError('Fallo publicando fuerzas')
                tau_prev=tmat@f
                err=eta-ref; err[3]=wrap(err[3]); est=eta-x[:4]; est[3]=wrap(est[3])
                writer.writerow([*np.r_[elapsed,ref,eta,y,x[:4],err,s,nu,x[4:8],x[8:],f,roll,pitch,dt,raw,n],clock]); fp.flush()
                errors.append(err); ee.append(est); forces.append(f)
                if elapsed>=next_print:
                    print(f't={elapsed:5.1f}s | z={eta[2]:+.2f} m | ref={ref[2]:+.2f} | error XYZ={np.linalg.norm(err[:3]):.3f} m | Fmax={max(abs(f)):.2f} N',flush=True); next_print=elapsed+5
                if elapsed>=75: break
    except KeyboardInterrupt: print('Detenido por usuario.',flush=True)
    finally:
        zero()
        getattr(node, 'unsubscribe', lambda topic: None)('/model/bluerov2/odometry')
        time.sleep(.1)
        print(f'Saltos >75 ms: {gaps}; intervalo maximo procesado: {max_dt:.3f} s',flush=True)
        if errors:
            print('RMSE seguimiento x,y,z,psi:',np.sqrt(np.mean(np.array(errors)**2,axis=0)))
            print('RMSE estimacion x,y,z,psi:',np.sqrt(np.mean(np.array(ee)**2,axis=0)))
            print('Pico por propulsor [N]:',np.max(np.abs(forces),axis=0))
        print('CSV guardado:',csvpath,'; fuerzas cero enviadas.',flush=True)

def self_test():
    rng=np.random.default_rng(10); true=np.zeros(12); true[8:]=[2,-1.5,3,.03]
    x=X0.copy(); p=P0.copy(); tau=np.zeros(4); errors=[]
    for i in range(1,3751):
        true=model(true,tau,.02); y=true[:4]+rng.normal(0,SIGMA); y[3]=wrap(y[3]); x,p=ekf(x,p,tau,y,.02); tau,s,ref=smc(x,i*.02)
        e=true[:4]-ref; e[3]=wrap(e[3]); errors.append(e)
    rmse=np.sqrt(np.mean(np.array(errors)**2,axis=0)); assert np.all(np.isfinite(rmse)) and max(rmse)<.1
    print('Prueba numerica nominal (NO Gazebo): RMSE',rmse)
    # Validar prediccion con el salto observado y otros mayores.
    for dt in (.05,.35,1.,1.5):
        xp,pp=ekf(X0.copy(),P0.copy(),np.array([0,0,2,0]),np.zeros(4),dt)
        assert np.all(np.isfinite(xp)) and np.all(np.isfinite(pp))
        assert np.linalg.eigvalsh(pp).min()>-1e-10
    print('Pruebas EKF con intervalos 0.05, 0.35, 1.0 y 1.5 s: OK')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--limit',type=float,default=15.,help='limite simetrico de fuerza por propulsor [N], maximo 40'); args=parser.parse_args()
    if not 0<args.limit<=40: parser.error('--limit debe ser mayor que 0 y menor o igual que 40')
    if args.self_test: self_test()
    else: main(args)
