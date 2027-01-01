# Release gates — all open unless explicitly tested

- [x] Reference-mode CPU smoke, exact signed arc tests and basic checkpoint resume (`NUMBA_DISABLE_JIT=1`). See `provenance/VALIDATION.md`.
- [ ] Complete compiled Numba test suite (initial attempt timed out during compilation/execution; no compiled-suite pass claimed).
- [ ] Full historical dependency and license audit; confirm authors and permission for extracted code. No license assigned without owner approval.
- [ ] Port or validate high-performance E050/E057 CPU/CUDA hybrid solver, memory estimator including graph and buffers, and scalable rounding. Current CUDA stages neighbor blocks per row; current hybrid dispatch is sequential across devices, not overlap. GPU/VRAM limits and timings are unverified.
- [ ] Validate deterministic coloring, float32/float64 precision and convergence, independent stationarity audit on development cases and multi-device consistency. Freeze tolerances, precision, software lock and backend assignment.
- [ ] Verify dataset bytes and signed graph preprocessing, reference values and licenses; resolve adaptive reference or report raw cuts only. G-set text blob identities are pinned, SNAP raw checksums pending.
- [ ] Implement production scheduler, durable external artifact uploads/checksum receipt, locking, interruption and cross-worker policies; current graph runner assumes single writer, locally verified checkpoint. Within-trajectory rounding resume not implemented. Test crash recovery.
- [ ] Add resource preflight for full factor, CSR, projections and concurrent arcs; current bounds insufficient to guarantee large SNAP. Predeclare workers and timing horizons, extended-budget subset, stopping sensitivity policies and frozen config SHA. No hidden precision/rank fallback.
- [ ] Complete independent audits, per-direction and per-batch traces, peak RAM/VRAM, equal-time analysis, convergence bands, missing coverage reports and figure rebuild. Current analysis is terminal-only paired bootstrap for complete cohorts. Timing excludes JIT warm-up for arc methods; full timing validation pending.
- [ ] Test clean install with exact dependency lock, production pipelines, all figure/table builds, manuscript compilation and publication package. The main paper run is blocked deliberately.

- [ ] Audit the native Biq Mac archive and certified references and approve the proposed 48-start design.
- [ ] Verify cohort coverage before inference, reconcile the publication palette and plot layout with the manuscript, and validate timing and display horizons using the recorded measurements.

- [ ] Validate the opt-in local EVA artifact store under large-factor disk pressure, Windows restart/power-loss scenarios and cross-VM transfer. Unit tests cover publication, reuse and corruption rejection; production shared storage and legacy-factor migration remain open.
