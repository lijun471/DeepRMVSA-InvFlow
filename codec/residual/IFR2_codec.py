from pathlib import Path
import json,struct,zlib,time,hashlib
import numpy as np
from ifc_receiver import receive

def encode(y,base_x,base_blob,path):
 t=time.perf_counter();h,w,l=y.shape;n=h*w
 assert (h,w,l)==(128,128,202)
 residual=y.reshape(-1,l).T.astype(np.float64)-base_x
 values,vectors=np.linalg.eigh(residual@residual.T/n)
 basis=vectors[:,np.argsort(values)[-4:]].astype(np.float32)
 coeff=basis.astype(np.float64).T@residual
 scale=np.maximum(np.max(np.abs(coeff),axis=1),1e-12)
 scaled=(coeff/scale[:,None]+1)*7.5
 clips=int(np.count_nonzero((scaled<0)|(scaled>15)));assert clips==0
 quant=np.floor(scaled+.5).astype(np.uint8);flat=quant.ravel(order='F')
 payload=zlib.compress(((flat[::2]<<4)|flat[1::2]).tobytes(),6)
 header=dict(version=2,H=h,W=w,N=n,L=l,rank=4,qbits=4,scale=scale.tolist(),base_length=len(base_blob),basis_bytes=basis.nbytes,block_size=16384,compression='zlib6',layout='rank_by_pixel_F_high_nibble_first',prediction='IFC1 plus received residual PCA basis',input='normalized real202 bands',basis_dtype='float32_le')
 hb=json.dumps(header,separators=(',',':')).encode('utf-8')
 blob=b'IFR2'+struct.pack('<I',len(hb))+hb+base_blob+basis.astype('<f4').tobytes(order='F')+struct.pack('<I',len(payload))+payload
 temp=path.with_suffix('.tmp');temp.write_bytes(blob);temp.replace(path)
 enc=time.perf_counter()-t
 native=np.clip(base_x+basis.astype(np.float64)@((quant.astype(np.float64)/15*2-1)*scale[:,None]),0,1)
 return dict(n_clips=clips,actual_bytes=len(blob),base_bytes=len(base_blob),basis_bytes=basis.nbytes,header_bytes=8+len(hb),residual_payload_bytes=4+len(payload),bpppb=8*len(blob)/y.size,incremental_encode_s=enc,sha256=hashlib.sha256(blob).hexdigest()),native

def decode(path):
 b=Path(path).read_bytes();assert b[:4]==b'IFR2'
 hlen=struct.unpack_from('<I',b,4)[0];h=json.loads(b[8:8+hlen]);offset=8+hlen
 assert (h['version'],h['H'],h['W'],h['L'],h['rank'],h['qbits'],h['N'])==(2,128,128,202,4,4,16384)
 assert h['basis_bytes']==202*4*4 and h['compression']=='zlib6'
 x=receive(b[offset:offset+h['base_length']])[0];offset+=h['base_length']
 basis=np.frombuffer(b,dtype='<f4',count=202*4,offset=offset).reshape(202,4,order='F').astype(np.float64);offset+=h['basis_bytes']
 size=struct.unpack_from('<I',b,offset)[0];offset+=4;assert offset+size==len(b)
 inflated=zlib.decompress(b[offset:]);assert len(inflated)==h['rank']*h['N']//2
 ints=np.frombuffer(inflated,dtype='u1');q=np.empty(ints.size*2,dtype='u1');q[::2]=ints>>4;q[1::2]=ints&15
 q=q.reshape(4,16384,order='F');scale=np.asarray(h['scale'],dtype=np.float64)
 assert np.isfinite(basis).all() and np.isfinite(scale).all() and (scale>0).all()
 output=np.clip(x+basis@((q.astype(np.float64)/15*2-1)*scale[:,None]),0,1)
 assert np.isfinite(output).all();return output
