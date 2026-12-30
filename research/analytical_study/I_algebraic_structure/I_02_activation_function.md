# ARC-AN-I-02: Activation analysis
Status: PASS, analytic self-review only. Source: ../../../docs/architecture.md (current main read; baseline 71e5a83). Predecessor I-01 commit c53f53deaa82f6e707d5b3af4067a19f3587b616. All quantities dimensionless. z,u,v,p,q real scalars; y=phi(z); A=3/5-4z/5, B=4z-1; R>=0 input bound; m_R minimum derivative on [-R,R]; L Lipschitz constant; epsilon positive distance to saturation endpoint.
phi(z)=-1+(5/8)/A for z<-1/2; z+z^2/2 for |z|<=1/2; 1-(3/8)/B otherwise.

## T1 Smoothness
First derivatives respectively (1/2)/A^2, 1+z, (3/2)/B^2. At joins values -3/8,5/8 and derivatives 1/2,3/2 match. Second derivatives respectively (4/5)/A^3, 1, -12/B^3 away from joins. One-sided second derivatives at -1/2 are 4/5 and 1, at +1/2 are 1 and -12. Thus C1 but not C2 at either join. Strictly convex on (-infinity,1/2), strictly concave on (1/2,infinity), because first derivative strictly increases then decreases.

## T2 Optimal Lipschitz constants
0<phi'<=3/2 with equality at +1/2. Mean value theorem gives global Lipschitz 3/2, optimal by derivative at join. Away from joins |phi''|<=12; split intervals at joins, use continuity of phi' and sum mean-value bounds. Thus phi' is globally 12-Lipschitz, optimal by right-hand derivative limit at +1/2. C1,1 regularity does not imply C2.

## T3 Bounded-domain inverse sensitivity
For 0<=R<=1/2, m_R=1-R. Otherwise m_R=min{(1/2)/(3/5+4R/5)^2,(3/2)/(4R-1)^2}. This follows from monotonic increase of phi' up to +1/2 and decrease thereafter. Mean value theorem yields m_R |u-v|<=|phi(u)-phi(v)|<=(3/2)|u-v| for u,v in [-R,R]. For R>0 inverse Lipschitz constant on image interval is exactly 1/m_R by derivative limit at minimizing endpoint. R=0 is a singleton and the bound remains valid but is not optimal. At R=2, m_R=3/98 and inverse constant=98/3. No positive global lower bound since derivatives tend to zero in both tails.

## T4 Saturation and asymmetry
As z->+infinity, z(1-phi(z))->3/32 and z^2 phi'(z)->3/32. As z->-infinity, |z|(1+phi(z))->25/32 and z^2 phi'(z)->25/32. Directly divide the rational denominators by |z| (or z^2 for derivative). Hence algebraic rather than exponential saturation, with negative-to-positive asymptotic coefficients ratio 25/3. For epsilon=1-y on positive tail, phi'= (32/3) epsilon^2; for epsilon=1+y on negative tail, phi'=(32/25) epsilon^2. Substitute B=(3/8)/epsilon or A=(5/8)/epsilon into derivatives. Inverse derivative diverges quadratically in reciprocal endpoint distance. This is a conditioning result, not empirical memory lifetime.

## T5 Exact arithmetic identities
For |z|<=1/2, direct expansion gives phi(z)-phi(-z)=2z and phi(z)+phi(-z)=z^2 (already in architecture and expressivity theory, not new). For |p+q|,|p-q|<=1/2, apply the square identity to p+q and p-q, subtract and divide by four: pq=[phi(p+q)+phi(-p-q)-phi(p-q)-phi(-p+q)]/4. This is a scalar algebraic identity, not a proof of a complete ARC circuit with fixed readout. For a general central quadratic psi(z)=a z+b z^2 with real a,b, the same sum/difference give 2az and 2bz^2, so both channels require a,b nonzero; exact original normalization requires a=1,b=1/2 by coefficient comparison.

## Ablation
H: exact quadratic central region facilitates arithmetic; tail asymmetry and saturation influence gradient conditioning. T: compare original, tanh, symmetric rational saturation (separate variant), and C2-smoothed joins, matching slope at origin and documenting range, maximum slope, and central identity error. Compare arithmetic and memory tasks, preactivation histograms, gradient quantiles, five seeds as pilot. D: exact identities are proven only in central interval; empirical superiority uncertain. C: optimizer or weight scale explains differences. U: finite precision, activation occupancy, initialization, seed, training schedule. No architecture change justified. Do not claim algebraic tails alone guarantee longer memory.
## ERROR CHECK
Rational derivatives and joins checked, tail constants derived directly, dimensions consistent. Existing central identities acknowledged. No numerical experiment or independent review. Next I-03 shared matrix constraints.
