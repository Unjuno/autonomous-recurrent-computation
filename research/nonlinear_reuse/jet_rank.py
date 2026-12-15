#!/usr/bin/env python3
"""Exact finite-field certificates for ARC first/second input jets.

This is a diagnostic of the weight-to-jet map, not a training architecture.
The architecture has fixed input placement and fixed output coordinates 12,13.
Output is multiplied by sqrt(2) solely to keep the certificate rational.
All arrays used for field arithmetic are int64 and reduced after every product.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import time
import numpy as np


def is_prime(p: int) -> bool:
    return p >= 2 and all(p % k for k in range(2, int(p ** .5) + 1))


def jets_and_jacobian(W, p, horizon=3, outputs=(12, 13), input_indices=None):
    """Analytic Hessian recursion and exact W partial derivatives modulo p.

    A[i,a] = d h_i/d x_a. B[i,(a,b)] = d²h_i/(dx_a dx_b), a<=b.
    Hessians, not monomial coefficients: diagonal Taylor coefficient is B/2,
    off-diagonal coefficient is B. This invertible scaling preserves rank.
    Parameter index k*N+l denotes W[k,l].
    """
    W = np.asarray(W, dtype=np.int64) % p
    N = len(W)
    if input_indices is None:
        input_indices = [i for i in range(N) if i not in outputs]
    d = len(input_indices)
    a, b = np.triu_indices(d)
    q, P = len(a), N * N
    A = np.zeros((N, d), dtype=np.int64)
    A[input_indices, np.arange(d)] = 1
    B = np.zeros((N, q), dtype=np.int64)
    dA = np.zeros((N, d, P), dtype=np.int64)
    dB = np.zeros((N, q, P), dtype=np.int64)
    J1, J2, values1, values2 = [], [], [], []
    for _ in range(horizon):
        Z = W @ A % p
        dZ = (W @ dA.reshape(N, -1) % p).reshape(N, d, P)
        # Direct derivative of multiplication W*A in row-major W order.
        for k in range(N):
            dZ[k, :, k*N:(k+1)*N] += A.T
        dZ %= p
        Bnew = (W @ B % p + Z[:, a] * Z[:, b]) % p
        dBnew = (W @ dB.reshape(N, -1) % p).reshape(N, q, P)
        for k in range(N):
            dBnew[k, :, k*N:(k+1)*N] += B.T
        dBnew %= p
        dBnew += dZ[:, a, :] * Z[:, b, None]
        dBnew %= p
        dBnew += Z[:, a, None] * dZ[:, b, :]
        dBnew %= p
        A, B, dA, dB = Z, Bnew, dZ, dBnew
        plus, minus = outputs
        J1.append((dA[plus] - dA[minus]) % p)
        J2.append((dB[plus] - dB[minus]) % p)
        values1.append((A[plus] - A[minus]) % p)
        values2.append((B[plus] - B[minus]) % p)
    return np.array(J1), np.array(J2), np.array(values1), np.array(values2)


def echelon_certificate(matrix, p):
    """Row Gaussian elimination, with a nonzero original square minor witness."""
    A = np.asarray(matrix, dtype=np.int64).copy() % p
    m, n = A.shape
    labels = np.arange(m)
    pivot_cols, pivots = [], []
    r = 0
    for col in range(n):
        candidates = np.flatnonzero(A[r:, col])
        if not len(candidates):
            continue
        row = r + int(candidates[0])
        if row != r:
            A[[r, row]] = A[[row, r]]
            labels[[r, row]] = labels[[row, r]]
        pivot = int(A[r, col])
        inv = pow(pivot, -1, p)
        pivots.append(pivot)
        pivot_cols.append(col)
        if r + 1 < m:
            factors = A[r+1:, col] * inv % p
            A[r+1:, col:] = (A[r+1:, col:] - factors[:, None] * A[r, col:][None, :]) % p
        r += 1
        if r == m:
            break
    rows, cols = labels[:r].copy(), np.array(pivot_cols, dtype=np.int64)
    minor = np.asarray(matrix, dtype=np.int64)[np.ix_(rows, cols)] % p
    determinant = determinant_mod(minor, p)
    if determinant == 0:
        raise AssertionError("selected witness minor has zero determinant")
    return r, rows, cols, determinant


def determinant_mod(matrix, p):
    """Independent column elimination of a square matrix, modulo p."""
    A = np.asarray(matrix, dtype=np.int64).copy() % p
    n = len(A)
    if A.shape != (n, n):
        raise ValueError("determinant needs square matrix")
    det = 1
    for row in range(n):
        piv = np.flatnonzero(A[row, row:])
        if not len(piv):
            return 0
        col = row + int(piv[0])
        if col != row:
            A[:, [row, col]] = A[:, [col, row]]
            det = -det
        v = int(A[row, row])
        det = det * v % p
        if row + 1 < n:
            factors = A[row, row+1:] * pow(v, -1, p) % p
            A[row:, row+1:] = (A[row:, row+1:] - A[row:, row, None] * factors[None, :]) % p
    return int(det % p)


def ring_directional_check(W, V, p, horizon=3, outputs=(12, 13), input_indices=None):
    """Independent truncated-polynomial / dual-number implementation.

    Represents c(x) + epsilon*e(x), epsilon²=0, discarding input degree >2.
    Multiplication uses an explicit monomial-pair table instead of a Hessian
    formula. V is the coefficient of epsilon in W+epsilon*V.
    """
    W, V = np.asarray(W, dtype=np.int64) % p, np.asarray(V, dtype=np.int64) % p
    N = len(W)
    if input_indices is None:
        input_indices = [i for i in range(N) if i not in outputs]
    d = len(input_indices)
    pairs = list(zip(*np.triu_indices(d)))
    # No constant exists because h0 is linear and phi(0)=0.
    monomials = [(j,) for j in range(d)] + list(pairs)
    lookup = {term: j for j, term in enumerate(monomials)}
    mul_terms = []
    for i, first in enumerate(monomials):
        for j, second in enumerate(monomials):
            term = tuple(sorted(first + second))
            if len(term) <= 2:
                mul_terms.append((i, j, lookup[term]))

    def multiply(U, V_):
        R = np.zeros_like(U)
        for i, j, k in mul_terms:
            R[:, k] = (R[:, k] + U[:, i] * V_[:, j]) % p
        return R

    size = len(monomials)
    C = np.zeros((N, size), dtype=np.int64)
    C[input_indices, np.arange(d)] = 1
    D = np.zeros_like(C)
    outputs0, outputs1 = [], []
    half = pow(2, -1, p)
    for _ in range(horizon):
        Z = W @ C % p
        DZ = (W @ D % p + V @ C % p) % p
        C = (Z + half * multiply(Z, Z)) % p
        D = (DZ + multiply(Z, DZ)) % p
        plus, minus = outputs
        outputs0.append((C[plus] - C[minus]) % p)
        outputs1.append((D[plus] - D[minus]) % p)
    return np.array(outputs0), np.array(outputs1)


def verify_independent(W, p, J1, J2, A, B, directions=4, seed=701):
    rng = np.random.default_rng(seed)
    N, T, d = len(W), len(J1), J1.shape[1]
    ai, bi = np.triu_indices(d)
    scale = np.where(ai == bi, pow(2, -1, p), 1).astype(np.int64)
    all_values = np.concatenate([A, B * scale[None, :] % p], axis=1)
    J = np.concatenate([J1, J2 * scale[None, :, None] % p], axis=1)
    saved = []
    for j in range(directions):
        V = rng.integers(0, p, size=(N, N), dtype=np.int64)
        values, tangents = ring_directional_check(W, V, p, T)
        expected = J @ V.reshape(-1) % p
        if not np.array_equal(values, all_values):
            raise AssertionError("independent polynomial values disagree")
        if not np.array_equal(tangents, expected):
            raise AssertionError("independent dual-number derivatives disagree")
        saved.append(V)
    return np.array(saved)


def execute(widths, seeds, primes, horizon, outdir, directions, weight_bound=3, append=False):
    outdir.mkdir(parents=True, exist_ok=True)
    rows, archive = [], {}
    if append:
        with (outdir/"jet_rank.csv").open(newline="") as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            row.setdefault("weight_bound",3)
        with np.load(outdir/"jet_rank_certificate.npz",allow_pickle=False) as previous:
            archive={(key.replace("_s","_b3_s",1) if key.startswith("N") and "_b" not in key else key):previous[key]
                     for key in previous.files}
    for N in widths:
        if N < 14:
            raise ValueError("ARC certificate widths must be at least 14")
        for seed in seeds:
            rng = np.random.default_rng(seed)
            # Small rational witness weights; zeros are allowed in a witness.
            W_integer = rng.integers(-weight_bound, weight_bound+1, size=(N, N), dtype=np.int64)
            for p in primes:
                if not is_prime(p) or p <= 2:
                    raise ValueError("an odd prime is required")
                # Every int64 sum in this file is safe for the declared range.
                if p > 100000 or N*N * (p-1)**2 >= np.iinfo(np.int64).max // 8:
                    raise ValueError("field product exceeds conservative int64 bound")
                key = f"N{N}_b{weight_bound}_s{seed}_p{p}"
                rows = [row for row in rows if not (
                    int(row["N"]) == N and int(row["seed"]) == seed and
                    int(row["prime"]) == p and int(row["weight_bound"]) == weight_bound)]
                start = time.perf_counter()
                J1, J2, A, B = jets_and_jacobian(W_integer, p, horizon)
                checked_V = verify_independent(W_integer, p, J1, J2, A, B,
                                                directions=directions, seed=seed+1)
                archive[key+"_W_integer"] = W_integer
                archive[key+"_J_linear"] = J1
                archive[key+"_J_hessian"] = J2
                archive[key+"_linear_values"] = A
                archive[key+"_hessian_values"] = B
                archive[key+"_independent_directions"] = checked_V
                archive[key+"_input_indices"] = np.array([i for i in range(N) if i not in (12,13)])
                for T in range(1, horizon+1):
                    L = J1[:T].reshape(-1, N*N)
                    Q = J2[:T].reshape(-1, N*N)
                    for name, M in (("linear", L), ("quadratic", Q),
                                    ("linear_quadratic", np.concatenate([L, Q], axis=0))):
                        rank, witness_rows, witness_cols, det = echelon_certificate(M, p)
                        rkey = key+f"_T{T}_{name}"
                        archive[rkey+"_minor_rows"] = witness_rows
                        archive[rkey+"_minor_cols"] = witness_cols
                        archive[rkey+"_minor_determinant"] = np.array(det)
                        record = {
                            "N":N,"d":N-2,"T":T,"P":N*N,"seed":seed,"prime":p,
                            "jet":name,"rows":M.shape[0],"cols":M.shape[1],
                            "rank_mod_p":rank,"trivial_dimension_bound":min(M.shape),
                            "full_parameter_rank":int(rank == N*N),
                            "witness_minor_determinant_mod_p":det,
                            "independent_ring_checks":directions,
                            "elapsed_seconds_from_width_prime_start":time.perf_counter()-start,
                            "weight_bound":weight_bound,
                        }
                        rows.append(record)
                        print(json.dumps(record), flush=True)
    archive["metadata_json"] = np.array(json.dumps({
        "definition":"Hessians at x=0; unscaled r=e12-e13; all times 1..T",
        "parameter_order":"W row-major",
        "quadratic_order":"numpy.triu_indices(d), Hessian rather than coefficient",
        "linear_quadratic_row_order":"all linear times, then all Hessian times",
        "weight_generator":"numpy.default_rng(seed).integers(-weight_bound,weight_bound+1,(N,N),dtype=int64)",
        "rank_method":"row elimination modulo odd prime; original square minor saved",
        "minor_check":"separate column elimination",
        "derivative_check":"truncated polynomial ring with dual-number weights",
        "numpy":np.__version__,
    }, ensure_ascii=False))
    csv_path = outdir / "jet_rank.csv"
    with csv_path.open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(outdir/"jet_rank_certificate.npz", **archive)
    return rows


def verify_archive(path, full_basis_width_limit=0):
    archive = np.load(path, allow_pickle=False)
    cases = sorted(key[:-len("_W_integer")] for key in archive.files if key.endswith("_W_integer"))
    total = 0
    for key in cases:
        p = int(key.split("_p")[-1])
        W = archive[key+"_W_integer"]
        L, Q = archive[key+"_J_linear"], archive[key+"_J_hessian"]
        # Completely regenerate the stored differential arrays.
        L2,Q2,A2,B2 = jets_and_jacobian(W,p,len(L))
        assert np.array_equal(L,L2) and np.array_equal(Q,Q2)
        assert np.array_equal(A2,archive[key+"_linear_values"])
        assert np.array_equal(B2,archive[key+"_hessian_values"])
        verify_independent(W,p,L,Q,A2,B2,directions=2,seed=971)
        if len(W) <= full_basis_width_limit:
            d=L.shape[1]
            ai,bi=np.triu_indices(d)
            scale=np.where(ai==bi,pow(2,-1,p),1).astype(np.int64)
            expected=np.concatenate([L,Q*scale[None,:,None]%p],axis=1)
            for parameter in range(len(W)**2):
                V=np.zeros_like(W); V.flat[parameter]=1
                _, tangent=ring_directional_check(W,V,p,len(L))
                assert np.array_equal(tangent,expected[:,:,parameter])
            print(f"PASS full independent derivative basis {key}: {len(W)**2} columns",flush=True)
        for T in range(1,len(L)+1):
            LM=L[:T].reshape(-1,len(W)**2); QM=Q[:T].reshape(-1,len(W)**2)
            for name,M in (("linear",LM),("quadratic",QM),("linear_quadratic",np.concatenate([LM,QM]))):
                rkey=key+f"_T{T}_{name}"
                rows=archive[rkey+"_minor_rows"]; cols=archive[rkey+"_minor_cols"]
                det=determinant_mod(M[np.ix_(rows,cols)],p)
                assert det and det == int(archive[rkey+"_minor_determinant"])
                total += 1
        print(f"verified {key}",flush=True)
    print(f"PASS: {total} original-matrix nonzero minors verified",flush=True)


def export_witnesses(archive_path, outpath):
    """Export three complete integer witnesses; full Jacobians remain in NPZ."""
    selected = [
        ("N14_b3_s20261215_p1009",14,3),
        ("N16_b50_s20261215_p1009",16,50),
        ("N28_b50_s20261215_p1009",28,50),
    ]
    document = {
        "schema":"arc-jet-witness-v1",
        "research_date":"2026-12-15",
        "purpose":"Exact rational lower bounds for the real ARC weight-to-jet map",
        "activation_germ":"z + z^2/2",
        "readout":{"positive_index":12,"negative_index":13,"scale":"sqrt(2) times ARC output"},
        "parameter_order":"row-major W[k,l], index k*N+l",
        "hessian_order":"times increasing; within each time upper triangle (a,b), a<=b, lexicographic",
        "input_placement":"standard basis columns at input_indices; no other input",
        "warning":"Hessian rank is not a finite-precision or learning-efficiency claim",
        "witnesses":[],
    }
    with np.load(archive_path,allow_pickle=False) as archive:
        for key,N,bound in selected:
            def certificate(T,kind):
                prefix=key+f"_T{T}_{kind}"
                indices=archive[prefix+"_minor_rows"]
                return {
                    "rank":len(indices),
                    "minor_rows":indices.tolist(),
                    "minor_cols":archive[prefix+"_minor_cols"].tolist(),
                    "minor_determinant_mod_p":int(archive[prefix+"_minor_determinant"]),
                }
            item={
                "N":N,"d":N-2,"P":N*N,"prime":1009,"horizon":4,
                "seed":20261215,"integer_weight_bound":bound,
                "input_indices":archive[key+"_input_indices"].tolist(),
                "W_integer":archive[key+"_W_integer"].tolist(),
                "quadratic_full":certificate(4,"quadratic"),
                "linear_at_same_horizon":certificate(4,"linear"),
                "quadratic_prefixes":[{"horizon":T,**certificate(T,"quadratic")} for T in (1,2,3)],
            }
            document["witnesses"].append(item)
    outpath.parent.mkdir(parents=True,exist_ok=True)
    formatted=json.dumps(document,ensure_ascii=False,indent=2)
    formatted=re.sub(r"\[\s*(-?\d+(?:,\s*-?\d+)*)\s*\]",
                     lambda match:"["+", ".join(x.strip() for x in match.group(1).split(","))+"]",
                     formatted)
    assert json.loads(formatted)==document
    outpath.write_text(formatted+"\n")
    print(f"Exported {len(document['witnesses'])} complete witnesses: {outpath} ({outpath.stat().st_size} bytes)",flush=True)


def verify_json(path):
    """Recompute all witnesses using only the small public JSON, without NPZ."""
    document=json.loads(path.read_text())
    assert document["schema"]=="arc-jet-witness-v1"
    assert document["activation_germ"]=="z + z^2/2"
    readout=document["readout"]
    assert (readout["positive_index"],readout["negative_index"])==(12,13)
    checks=0
    for item in document["witnesses"]:
        N,d,p,T=item["N"],item["d"],item["prime"],item["horizon"]
        assert N>=14 and d==N-2 and item["P"]==N*N and is_prime(p) and p>2
        assert item["input_indices"]==[i for i in range(N) if i not in (12,13)]
        W=np.array(item["W_integer"],dtype=np.int64)
        assert W.shape==(N,N)
        L,Q,A,B=jets_and_jacobian(W,p,T)
        verify_independent(W,p,L,Q,A,B,directions=2,seed=818)

        def check_minor(M,cert,expected_rank):
            nonlocal checks
            rows=np.array(cert["minor_rows"],dtype=int)
            cols=np.array(cert["minor_cols"],dtype=int)
            assert len(set(rows))==len(rows)==len(cols)==cert["rank"]==expected_rank
            assert len(set(cols))==len(cols)
            assert np.all((0<=rows)&(rows<M.shape[0]))
            assert np.all((0<=cols)&(cols<M.shape[1]))
            det=determinant_mod(M[np.ix_(rows,cols)],p)
            assert det and det==cert["minor_determinant_mod_p"]
            checks+=1
            return det

        q=d*(d+1)//2
        det=check_minor(Q.reshape(-1,N*N),item["quadratic_full"],N*N)
        check_minor(L.reshape(-1,N*N),item["linear_at_same_horizon"],d*T)
        for cert in item["quadratic_prefixes"]:
            t=cert["horizon"]
            bound=min(N*N,2*d-1+(t-1)*q)
            check_minor(Q[:t].reshape(-1,N*N),cert,bound)
        print(f"PASS JSON N={N} T={T} p={p}: quadratic rank={N*N}, "
              f"minor determinant={det}, linear rank={d*T}",flush=True)
    print(f"PASS JSON: {checks} nonzero minors verified without NPZ",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths",type=int,nargs="+",default=[14,16])
    parser.add_argument("--seeds",type=int,nargs="+",default=[20261215])
    parser.add_argument("--primes",type=int,nargs="+",default=[1009])
    parser.add_argument("--horizon",type=int,default=3)
    parser.add_argument("--directions",type=int,default=4)
    parser.add_argument("--weight-bound",type=int,default=3)
    parser.add_argument("--append",action="store_true")
    parser.add_argument("--outdir",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--verify-archive",type=Path)
    parser.add_argument("--full-basis-width-limit",type=int,default=0)
    parser.add_argument("--export-witnesses",type=Path,
                        help="read full NPZ and write jet_witnesses.json under --outdir")
    parser.add_argument("--verify-json",type=Path,
                        help="recompute the small public JSON, without needing NPZ")
    args=parser.parse_args()
    if args.export_witnesses:
        export_witnesses(args.export_witnesses,args.outdir/"jet_witnesses.json")
    elif args.verify_json:
        verify_json(args.verify_json)
    elif args.verify_archive:
        verify_archive(args.verify_archive,args.full_basis_width_limit)
    else:
        execute(args.widths,args.seeds,args.primes,args.horizon,args.outdir,args.directions,
                args.weight_bound,args.append)
