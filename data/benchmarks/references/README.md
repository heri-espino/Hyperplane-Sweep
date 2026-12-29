# Benchmark reference registries

| File | Coverage | Meaning | Stops a trajectory? |
|---|---:|---|---|
| gset-reference-values.csv | 71 | Historical G-Set reported feasible/best-known values; some rows have conditional published-optimum provenance | No |
| snap-eva-table3-reference.csv | 15 | EVA rank-25/50/100 comparison values from Table 3; adaptive remains unresolved | No |
| biqmac-reference-values.csv | 178 | Published optimal solution values from the official Biq Mac Library Tables 6–10 | Yes, for the matching method/seed only |

## BiqMac provenance and stopping semantics

Source: Angelika Wiegele, The Big Mac Library: A collection of Max-Cut and quadratic 0-1 programming instances of medium size, September 2007. Official PDF: https://biqmac.aau.at/biqmaclib.pdf

The document's introductory description says the tables report optimal solution values and, when an optimum is unknown, lower/upper bounds. The 178 native Max-Cut archive instances map to Table 6 (30 g05), Table 7 (40 pm1s/pm1d), Table 8 (60 wd/pwd), Table 9 (30 one-dimensional Ising), and Table 10 (18 toroidal Ising), printed pages 9–13.

Each row preserves the exact archive filename, family, vertex count, published value, table/page, source URL, objective convention and absolute comparison tolerance. At load time, the implementation checks exact 178-name coverage and verifies each reference's family and vertex count against the downloaded archive manifest.

A hit is recorded as published_optimum_reached; it is not an independently generated mathematical certificate. If a candidate cut exceeds the published value by more than tolerance, the trajectory fails with a reference/objective mismatch rather than treating the target as reached.

The stop scope is one method and one seed. If GW reaches the published value for seed 4, only GW/seed 4 stops; the other five methods and remaining seeds continue. Each BiqMac method/seed has a 300-second active wall-clock cap if the target is not reached. KMeansNM retains its fixed-point stop.

## Non-stopping references

G-Set values remain reported feasible/best-known references. SNAP values are EVA-derived Table 3 comparison baselines, not Max-Cut optima. Neither registry is enabled as an early-stop target. The unresolved SNAP adaptive reference remains blank.

The selected reference CSV is copied into every campaign directory as reference_registry.csv; its SHA-256 is recorded in the dataset manifest, graph identities/receipts and artifact manifest. Resume and verification reject a changed or missing reference registry.
