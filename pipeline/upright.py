import numpy as np,sys; from orient import longaxis; from scipy.spatial.transform import Rotation as Rn
for k in sys.argv[1:]:
    d=np.load(f'out/ori/{k}.npz'); v=d['v'].astype(float); c=v.mean(0); u=longaxis(v); z=np.array([0,0,1.]); ax=np.cross(u,z); s=np.linalg.norm(ax); R=Rn.from_rotvec(ax/s*np.arcsin(s)).as_matrix(); np.savez(f'out/ori/up_{k}.npz',v=((v-c)@R.T).astype(np.float32),f=d['f'])
