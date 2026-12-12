from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

root = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv)>1 else root/'control_20261211_200017.csv'
d = pd.read_csv(source)
t = d.t.to_numpy()
wrap = lambda a: (a+np.pi)%(2*np.pi)-np.pi
keys = ['x','y','z','psi']; vk = ['u','v','w','r']
ref = d[['ref_'+k for k in keys]].to_numpy(); real=d[['real_'+k for k in keys]].to_numpy(); hat=d[['hat_'+k for k in keys]].to_numpy()
e=real-ref; e[:,3]=wrap(e[:,3]); ee=real-hat; ee[:,3]=wrap(ee[:,3]); ev=d[['real_'+k for k in vk]].to_numpy()-d[['hat_'+k for k in vk]].to_numpy()
f=d[[f'F{i}' for i in range(1,7)]].to_numpy()
rmse=lambda a: np.sqrt(np.mean(a*a,axis=0))
plt.rcParams.update({'font.size':11,'axes.titlesize':14,'axes.labelsize':12,'legend.fontsize':10,'figure.dpi':120,'savefig.dpi':220})
def finish(fig, name):
    fig.tight_layout(); fig.savefig(root/(name+'.png'),bbox_inches='tight',facecolor='white'); plt.close(fig)
def make(title,ylabel):
    fig,ax=plt.subplots(figsize=(9,4.6)); ax.set(title=title,xlabel='Tiempo de simulación [s]',ylabel=ylabel,xlim=(0,75)); ax.grid(True,alpha=.25); ax.axvline(15,linestyle=':',color='0.5',linewidth=.8); ax.axvline(60,linestyle=':',color='0.5',linewidth=.8); return fig,ax
fig=plt.figure(figsize=(8,6.4)); ax=fig.add_subplot(111,projection='3d'); ax.plot(*ref[:,:3].T,'--',lw=2,label='Deseada'); ax.plot(*real[:,:3].T,lw=1.8,label='Ejecutada'); ax.scatter(*real[0,:3],marker='o',s=26,label='Inicio'); ax.scatter(*real[-1,:3],marker='x',s=45,label='Final'); ax.set(xlabel='x [m]',ylabel='y [m]',zlabel='Profundidad z [m]',title='Trayectoria tridimensional en Gazebo'); ax.invert_zaxis(); ax.set_box_aspect((3,3,2)); ax.view_init(elev=24,azim=-59); ax.legend(loc='upper left'); fig.subplots_adjust(left=.04,right=.82,bottom=.06,top=.91); fig.savefig(root/'01_trayectoria_3D.png',facecolor='white',dpi=220); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,6)); ax.plot(ref[:,0],ref[:,1],'--',lw=2,label='Deseada'); ax.plot(real[:,0],real[:,1],lw=1.8,label='Ejecutada'); ax.set(title='Trayectoria horizontal del BlueROV2',xlabel='x [m]',ylabel='y [m]'); ax.set_aspect('equal'); ax.grid(alpha=.25); ax.legend(); finish(fig,'02_trayectoria_XY')
fig,ax=make('Seguimiento de posición','Posición [m]')
for i,k in enumerate(keys[:3]):
    ln,=ax.plot(t,real[:,i],label=f'{k} ejecutada'); ax.plot(t,ref[:,i],'--',color=ln.get_color(),alpha=.8,label=f'{k} deseada')
ax.legend(ncol=3); finish(fig,'03_seguimiento_posicion')
fig,ax=make('Seguimiento de orientación yaw','Yaw [rad]'); ax.plot(t,ref[:,3],'--',label='Deseado'); ax.plot(t,real[:,3],label='Ejecutado'); ax.legend(); finish(fig,'04_seguimiento_yaw')
fig,ax=make('Error real de seguimiento de posición','Error [m]');
for i,k in enumerate(keys[:3]): ax.plot(t,e[:,i],label=f'e{k}')
ax.legend(ncol=3); finish(fig,'05_error_seguimiento_xyz')
fig,ax=make('Error real de seguimiento de yaw','Error angular [rad]'); ax.plot(t,e[:,3],label='Error yaw'); ax.axhline(0,color='0.5',lw=.8); ax.legend(); finish(fig,'06_error_seguimiento_yaw')
fig,ax=make('EKF aumentado: error de estimación de posición','Error [m]');
for i,k in enumerate(keys[:3]): ax.plot(t,ee[:,i],label=f'e{k} del EKF',lw=1)
ax.legend(ncol=3); finish(fig,'07_error_EKF_posicion')
fig,ax=make('EKF aumentado: error de estimación de yaw','Error [rad]'); ax.plot(t,ee[:,3],label='Yaw real − estimado',lw=1); ax.legend(); finish(fig,'08_error_EKF_yaw')
fig,ax=make('EKF aumentado: error de velocidades lineales','Error [m/s]');
for i,k in enumerate(vk[:3]): ax.plot(t,ev[:,i],label=f'e{k}',lw=1)
ax.legend(ncol=3); finish(fig,'09_error_EKF_velocidades')
fig,ax=make('EKF aumentado: error de velocidad angular','Error [rad/s]'); ax.plot(t,ev[:,3],lw=1,label='r real − estimada'); ax.legend(); finish(fig,'10_error_EKF_r')
fig,ax=make('Comandos de fuerza de los seis propulsores','Fuerza comandada [N]');
for i in range(6): ax.plot(t,f[:,i],label=f'F{i+1}',lw=1)
ax.legend(ncol=3); finish(fig,'11_fuerzas_propulsores')
fig,ax=make('EKF aumentado: fuerzas de perturbación estimadas','Fuerza estimada [N]');
for k in ['dX_hat','dY_hat','dZ_hat']: ax.plot(t,d[k],label=k.replace('_hat',''),lw=1)
ax.legend(ncol=3); finish(fig,'12_perturbaciones_fuerza_estimadas')
fig,ax=make('EKF aumentado: momento de perturbación estimado','Momento estimado [N·m]'); ax.plot(t,d.dN_hat,label='dN estimado',lw=1); ax.legend(); finish(fig,'13_perturbacion_momento_estimado')
fig,ax=make('Error espacial de seguimiento','Norma del error XYZ [m]'); ax.plot(t,np.linalg.norm(e[:,:3],axis=1),label='Error espacial'); ax.legend(); finish(fig,'14_error_espacial')
rows=[]
for label,ks,units,arr,sim in [('Seguimiento',keys,['m']*3+['rad'],e,[.0177,.0123,.0180,.0107]),('EKF posición/orientación',keys,['m']*3+['rad'],ee,[.0068,.0063,.0038,.0057]),('EKF velocidades',vk,['m/s']*3+['rad/s'],ev,[.0098,.0087,.0063,.0137])]:
    for i,k in enumerate(ks): rows.append([label,k,units[i],sim[i],rmse(arr)[i],np.max(np.abs(arr[:,i]))])
pd.DataFrame(rows,columns=['indicador','variable','unidad','rmse_simulink_reportado','rmse_gazebo','max_abs_gazebo']).to_csv(root/'metricas_comparativas.csv',index=False)
pd.DataFrame({'propulsor':[f'F{i}' for i in range(1,7)],'pico_comando_N':np.max(abs(f),axis=0)}).to_csv(root/'picos_propulsores.csv',index=False)
print(f'Muestras: {len(d)}, ultimo tiempo: {t[-1]}, RMSE XYZ: {np.sqrt(np.mean(np.sum(e[:,:3]**2,axis=1))):.8f} m')
