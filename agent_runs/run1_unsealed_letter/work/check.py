from lib import *
for i in range(1,425):
 if i not in ink and profile(i):print('extra',i,profile(i))
def key(i):
 p=profile(i)
 return p[0][1] if p[0][0]>3 or len(p)==1 else p[1][1]
s=sorted(orient,key=key)
for i in s:print(i,' '.join(f'{a}-{b}' for a,b in profile(i)))
sheet([s[j:j+34] for j in range(0,len(s),34)],'o.png')
