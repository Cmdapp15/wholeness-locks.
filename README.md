# wholeness-locks

Preregistered, SHA-256 locked predictions for the Wholeness & Separation framework (Meir Rachmani).
Each PREREG file was written and hashed **before** the test it describes. Failures are recorded together with successes.

| File | What it locks | Outcome so far |
| --- | --- | --- |
| PREREG_v1.md | H1: a0(z)=κcH(z); H2: 511 keV in M31 vs M33 | H1 superseded by v2 |
| PREREG_v2.md | minimal model, 3 ≤ a0(z≈2)/a0(0) ≤ 27 | open; minimal model later failed as cosmology (v3) |
| PREREG_v3.md | does the minimal model give an expansion history? | **failed** (0/135 parameter points) |
| PREREG_v4.md | finite-budget axis: w_a ≈ −3(1+w0) | passed a first, **non-blind** check vs DESI DR2 |

Verify: `sha256sum -c SHA256SUMS`. The commit time on GitHub is the external timestamp.
THEORY_DOC_2026-12-03.md is a snapshot of the full working document on the lock date.
