
# Distributed Constraints

Implemented in `src/Constraints.jl`. Everything relies on one assumption:

> If a slave DoF is **owned** by a process, all its master DoFs are **local** to that process (owned or ghost).

Hanging node, periodicity and AgFEM constraints satisfy it, provided the local triangulations are correctly built. Global constraints (e.g. zero mean) do not.

## Pipeline

1. **Global ids.** The local DOFs are colored as slaves, free masters or Dirichlet masters. A single cell-based communication gives one global numbering per color (`sDOF_gids`, `mfdof_gids`, `mddof_gids`). Their concatenation `DOF_gids = [slaves | free masters | Dirichlet masters]` is computed locally, and is the key used to communicate rows. This is the step that requires the assumption above.
2. **Owned rows.** User callbacks fill the OWNED rows, in local DOF ids. With several constraint sources, each DOF belongs to one source, each source has its own callback, and the rows are merged locally. No communication.
3. **Close.** Chains are resolved and the rows are made consistent, see below.
4. **Reindex.** The rows are converted from DOF gids to local master ids, which is what the local spaces expect. Masters that are not local are added as ghosts of `mfdof_gids` and `mddof_gids`, and have no dof in the local space.

## Closing the constraints

After merging, a slave can depend on other slaves, possibly owned by other processes. A row is *final* if it only has masters. Each round:

- Every owner substitutes, in its rows, the slaves whose row is final. Chains of owned rows are followed in the same round.
- The owners send their rows to the ghosts.

Since slaves are only replaced by final rows, an owned row never references a slave that is not local, so every row an owner waits for arrives through the ghost layer of `sDOF_gids`.

The number of rounds is `1 + C`, with `C` the maximum number of times the owner changes along a chain. Constraints from a single source take one round. Cycles are detected, both within and across processes.

A single round is not possible in general: a ghost row cannot be closed by the process that receives it, since it may depend on slaves that process does not have.

## Offsets

For affine constraints `u_s = Σ c_sm u_m + g_s`, the offset is stored in the row as the coefficient of a fictitious master, with gid one past the last DOF gid. Closing then treats it like any other entry.

## Owners of non-local masters

They are not communicated, but recovered from the gid. This relies on the gids of each color being numbered contiguously per process.
