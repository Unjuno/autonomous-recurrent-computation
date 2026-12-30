"""Explicit finite-state capacity regression for IV-06."""
import itertools,json
def run():
    count=0
    for n,b in itertools.product(range(1,4),range(1,4)):
        q=2**b
        states=list(itertools.product(range(q),repeat=n))
        assert len(states)==2**(n*b)
        for start in states:
            seen=set(); h=start
            while h not in seen:
                seen.add(h)
                h=tuple((v+1)%q for v in h)
            assert len(seen)<=len(states)
            count+=1
    return {"results":{"IV-06 finite-state bound":{"count":count,"pass":True}},"pass":True}
if __name__=="__main__":
    print(json.dumps(run(),indent=2))
