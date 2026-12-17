from groups import *
from scipy.optimize import linear_sum_assignment
C.remove(368);B.append(-368)
baselines=[(A,[280,430]),(B,[108,183,258,408,483]),(C,[11,86,161,311,386]),(D,[64,139,289,364])]
def getlines(r,b):
 t=np.stack([gray(i) for i in r])
 return [np.pad(t,((0,0),(40,40),(0,0)))[:,y:y+52].astype('f') for y in b]
def score(r,b,n=10,gap=2):
 # fit each edge patch pair using best match to internal samples 
 samples=np.concatenate([x for rr,bb in baselines for x,y in zip(getlines(rr,bb),bb) if y>40 and y<440])
 samples=samples[:,:,1:-1]
 def patch(a):
  return a.transpose(2,0,1,3).reshape(-1,52,n)
 p=np.lib.stride_tricks.sliding_window_view(samples,n*2+gap,axis=2)
 left=patch(p[:,:,:,:n]);right=patch(p[:,:,:,-n:])
 mats=[]
 for l,y in zip(getlines(r,b),b):
  def calc(q,t,rev=False):
   weights=np.linspace(.24,1,n)**.6
   weights[-1]=.68
   if rev:weights=weights[::-1]
   v=weights[None,:]*np.ones((52,1))
   if y==11:v[:30]=0
   if y==483:v[-26:]=0
   def fm(s):
    return (s*v).reshape(len(s),-1).astype('f')
   a=fm(q);t=fm(t)
   return np.sum(a*a,axis=1)[:,None]+np.sum(t*t,axis=1)-2*a@t.T
  x=calc(l[:,:,-n:],left)
  z=calc(l[:,:,:n],right,True)
  m=np.array([(z+u).min(1) for u in x])
  mats.append(m)
 return np.array(mats)
def paths(r,m):
 m=m.copy()
 np.fill_diagonal(m,1e6)
 a,d=linear_sum_assignment(m)
 ret=[]
 done=set()
 for k in a:
  if k in done:continue
  p=[]
  while k not in done:
   done.add(k);p.append(k);k=d[k]
  k=np.argmax([m[t,d[t]] for t in p])+1
  p=p[k:]+p[:k]
  print(' '.join(f'{r[t]}({m[t,d[t]]:.0f})' for t in p))
  ret.append([r[t] for t in p])
 return sorted(ret,key=len,reverse=True)
if __name__=='__main__':
 rows=[];scores=[]
 for r,b in baselines:
  mats=score(r,b)
  scores.append(mats)
  print('----')
  rows.append(sum(paths(r,mats.sum(0)),[]))
 pickle.dump(scores,open('scores','wb'))
 show(rows,scale=.91)
