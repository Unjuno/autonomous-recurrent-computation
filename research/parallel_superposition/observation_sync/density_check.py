from density import *
import lzma,hashlib
def verify(pack):
    with open('density_summary.csv','w') as f:
        c=csv.writer(f);c.writerow('phase k bits mode passed total early future hidden sec'.split())
        for name in ['explore','confirm']:
            g={}
            for a in csv.DictReader(open(name+'.csv')):
                s,k,d,m=list(a.values())[:4]
                key='_'.join(['',s,k,d,m])
                z=np.load(key+'.npz')
                if pack:
                    pack.write(z['w'].tobytes()+z['h'].tobytes())
                x,y,_,_=data(int(s))
                D=np.dtype('float'+d).type
                b=x[1024:].astype(D);w=z['w'].astype(D)
                P=[]
                for i in range(32):
                    u=b@w.T
                    b=u+.5*u**2
                    l=u<-.5;h=u>.5
                    b[l]=.625/(1+.8*(-.5-u[l]))-1
                    b[h]=1-.375/(1+4*(u[h]-.5))
                    P.append((b[:,12]-b[:,13])/np.sqrt(D(2)))
                e=(np.array(P,float).T-y[1024:])**2
                for j,col in [(slice(16),'early'),(slice(16,32),'future'),(order[int(k):],'hidden')]:
                    if a[col]:assert abs(e[:,j].mean()/y[:1024,j].var()-float(a[col]))<1e-10
                g.setdefault((k,d,m),[]).append([float(a[i] or 'nan') for i in ['pass','early','future','hidden','seconds']])
            for key,v in g.items():
                p,*other=np.array(v).T
                c.writerow([name,*key,int(p.sum()),len(p),*['%.5g [%.5g;%.5g]'%(np.median(t),min(t),max(t)) for t in other]])
if __name__=='__main__':
    if 'unpack' in sys.argv:
        b=lzma.decompress(base64.b64decode(''.join(p.read_text() for p in sorted(Path('.').glob('density.part*')))))
        i=0
        for name in ['explore','confirm']:
            for a in csv.DictReader(open(name+'.csv')):
                k='_'.join(['',*list(a.values())[:4]])
                v=np.frombuffer(b,'<f8',996,i);i+=996*8
                np.savez(k+'.npz',w=v[:196].reshape(14,14),h=v[196:])
        assert i==len(b)
        verify(None)
    else:
        b=io.BytesIO();verify(b)
        Path('pack').write_bytes(base64.b64encode(lzma.compress(b.getvalue())))
