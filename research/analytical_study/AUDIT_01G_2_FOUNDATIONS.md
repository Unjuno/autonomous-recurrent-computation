# AUDIT-01G-2
Python regression source commit 0521f6363f40ed2acab728283c21def19bca194d verified by readback. Equivalent JavaScript binary64 arithmetic checks executed; Python file itself not executed in this turn. Selected scalar/decoded checks only, not full dense witnesses. Results:
```json
{
  "I-01": {
    "count": 401,
    "max": 5.1514348342607263e-14,
    "pass": true
  },
  "I-02": {
    "count": 2,
    "max": 0,
    "pass": true
  },
  "II-01": {
    "count": 2,
    "max": 1.1102230246251565e-16,
    "pass": true
  },
  "II-02": {
    "count": 28,
    "max": 0,
    "pass": true
  },
  "II-05": {
    "count": 101,
    "max": 6.661338147750939e-16,
    "pass": true
  },
  "III-04 preservation": {
    "count": 201,
    "max": 0,
    "pass": true
  },
  "III-04 nonclosure": {
    "count": 200,
    "max": 0,
    "pass": true
  },
  "III-05": {
    "count": 441,
    "max": 8.326672684688674e-17,
    "pass": true
  }
}
```
Coverage: five newly scripted IDs I-01, II-02, II-05, III-04, III-05; I-02 and II-01 already covered. Total 11/87 IDs with selected scripts, Python execution pending for new script. No CI or architecture change. Remaining I–III IDs pending.

## Python execution follow-up
CPython 3.13.5 local execution returned exit 0, all eight groups passed, 1376 conditions. Executed Git blobs match main: foundations ea9447e374437a4991942904a0545771225b9e4d, core 903ddff3cbd3044048d68f691e7a2a73e6a20db8. All group counts and maximum errors match preceding JS results. Selected executable coverage now 11/87 IDs, remaining 11 IDs in I–III pending. No CI or architecture change.

## Extended checks archived
CPython 3.13.5 rerun exit 0; all 11 groups and 12448 scalar comparisons match prior local JSON. Source commit 294b4de141acad0f7402b5f48db73c6f5fd0aa38, executed and remote blob 6dfc2520fd62da12bd4d57af4384686fa5d8bb1b. JSON archive commit 4ca43e62c764e5d51ba8eb190601390d9bcc5cca. Both readbacks exact. Selected executable coverage 22/87 IDs, all 18 I–III IDs plus four others. Repeated scalar conditions are not independent trials. No CI, independent review or architecture change. Next IV–VI.
