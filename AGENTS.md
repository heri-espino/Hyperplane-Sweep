# Agent instructions

Read README, HANDOFF, the draft protocol and release gates first. Treat original MaxKCut as read-only development evidence. Never use its old result files as new experimental inputs. Preserve all new evidence, negative outcomes and failure receipts. Do not change the rank, precision, seeds, budget or convergence policy in response to results. Scientific changes require a new protocol version and affected cohort reruns. Avoid automated merge, destructive cleanup and compute launches without authorization. Run tests, document exact commit and environment, commit and push only to the designated new repository after owner access is granted. Do not claim backend equivalence or publication readiness without evidence. Do not store secrets or unbounded binary factors in Git.

Benchmark ranks: G-set prescribed rank, SNAP/DIMACS10 fixed 100. Never silently substitute the prescribed rank for a SNAP graph. E058 is development evidence, with separate diagnostic ranks and start counts; no modification or dispatch of that historical workflow.

## Main-branch infrastructure

The owner authorized the main-branch provisioning workflow. Use it to create or align the user-owned hyperplane-sweep Conda environment after Miniforge is installed, without admin access or system driver changes. Provisioning is branch-independent, never launches scientific experiments and does not authorize changing numerical protocols or merging experiment branches. See docs/VM_PROVISIONING.md.
