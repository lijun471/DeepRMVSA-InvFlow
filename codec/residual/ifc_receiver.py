from pathlib import Path
import json,struct,zlib,numpy as np
def features(h=128,w=128,k=6,layout='ifc'):
 x,y=np.meshgrid(np.linspace(-1,1,w),np.linspace(-1,1,h))
 order='C' if layout=='ifc' else 'F';x=x.ravel(order=order);y=y.ravel(order=order)
 freq=np.pi*2.**np.arange(k)
 ff=lambda t:[np.sin(freq[:,None]*t),np.cos(freq[:,None]*t)]
 return np.vstack([x,y]+ff(x)+ff(y)) if layout=='ifc' else np.vstack([x]+ff(x)+[y]+ff(y))

def unpack(bs):
 if isinstance(bs,(str,Path)):bs=Path(bs).read_bytes()
 assert bs[:4]==b'IFC1';n=struct.unpack('<I',bs[4:8])[0];hd=json.loads(bs[8:8+n]);raw=zlib.decompress(bs[8+n:]) if hd['compression']=='zlib' else bs[8+n:];offset=0;side={};weights={}
 for s in hd['side']:
  count=int(np.prod(s['shape']));v=np.frombuffer(raw,dtype='<f4',count=count,offset=offset).copy();offset+=4*count;side[s['name']]=v.reshape(s['shape']) if len(s['shape'])!=1 else v[:,None]
 for t in hd['tensors']:
  cnt=int(np.prod(t['shape'])) if t['shape'] else 1;buf=raw[offset:offset+t['nbytes']];offset+=t['nbytes'];q=np.frombuffer(buf,dtype='<u2' if hd['qbits']==16 else 'u1')
  if hd['qbits']==4:q=np.column_stack([q>>4,q&15]).ravel()[:cnt]
  a=(t['vmin']+q.astype(np.float64)/(2**hd['qbits']-1)*(t['vmax']-t['vmin'])).astype(np.float32);sh=t['shape'];weights[t['name']]=a.reshape(sh) if len(sh)>1 else a.reshape(-1,1)
 assert offset==len(raw);return weights,side,hd

def forward(w,co):
 H1=np.tanh(w['W1']@co+w['b1']);H2=np.tanh(w['W2']@H1+w['b2']);z=w['W3']@H2+w['b3'];e=np.exp(z-z.max(0,keepdims=True));a=e/e.sum(0,keepdims=True);g=1/(1+np.exp(-(w['Wg2']@np.tanh(w['Wg1']@co+w['bg1'])+w['bg2'])));return a+w['c_par']*g*a*a
def receive(path):
 w,s,h=unpack(path);w={k:v.astype(np.float64) for k,v in w.items()};s={k:v.astype(np.float64) for k,v in s.items()};p=h['p']
 Q=(np.eye(p)+np.tril(w['L_par'],-1))@s['Q0']@(np.diag(np.exp(w['r_log'][:,0]))+np.triu(w['R_par'],1))
 I=np.linalg.inv(Q);M=np.maximum(s['Up']@(s['sD']*(np.sqrt(p)*I[:p-1]))+s['my'],0)
 A=forward(w,features(h['H'],h['W'],h['K']));X=M@A
 assert np.isfinite(X).all() and np.isfinite(A).all() and np.isfinite(M).all()
 return X,A,M,h
