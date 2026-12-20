#############################
## OPTION 1: Single-constraint set, generated from local spaces and local masters.

# The constraints are given, for each part, as slave tables in the dof numbering of the 
# local space, i.e. signed dofs (free > 0, Dirichlet < 0):
#   - `_sDOF_to_dof`: the slaves, in any order. Both free and Dirichlet dofs can be slaves.
#   - `_sDOF_to_dofs`, `_sDOF_to_coeffs`: their masters and coefficients.
#   - `_sDOF_to_offsets`: optional, their offsets for affine constraints,
#     i.e. `u_s = sum_m c_sm u_m + g_s`.
#
# This function REQUIRES that :
#   - all masters are LOCAL (i.e. no masters on other processors)
#   - The OWNED constraints are filled in, GHOST constraints are allocated (but will be thrown away)
#
# The reason we require this is because we rely on the local space cell_to_dofs to generate
# the global constraint and master gids. 
#
# The slaves are renumbered: the returned `sDOF_to_dof` gives the new ordering.
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace},
  _sDOF_to_dof, _sDOF_to_dofs, _sDOF_to_coeffs, _sDOF_to_offsets...
)
  DOF_is_slave = map(spaces, _sDOF_to_dof) do space, _sDOF_to_dof
    nfree = num_free_dofs(space)
    DOF_is_slave = fill(false, nfree + num_dirichlet_dofs(space))
    for dof in _sDOF_to_dof
      DOF_is_slave[FESpaces._dof_to_DOF(dof,nfree)] = true
    end
    return DOF_is_slave
  end

  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, DOF_is_slave)

  sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_row = map(
    reindex_slave_tables, spaces, sDOF_to_DOF, _sDOF_to_dof, _sDOF_to_dofs, _sDOF_to_coeffs
  ) |> tuple_of_arrays
  sDOF_to_offsets = map(_sDOF_to_offsets) do _sDOF_to_offsets
    map(getindex, _sDOF_to_offsets, sDOF_to_row)
  end

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids, 
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof,
    sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets...
  )
end

# Same as above, but with a callback to generate the master dofs and coefficients. 
# What we callback allows you to do is to wait until after the global constraint gids have been generated.
# The callback returns `(sDOF_to_DOFs, sDOF_to_coeffs)`, or `(sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets)` 
# for affine constraints.
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace}, callback::Function, dof_is_slave
)
  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, dof_is_slave)

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof,
    callback(sDOF_to_DOF, sDOF_gids)...
  )
end


###########################################################################################
###########################################################################################
###########################################################################################
## OPTION 2: Multiple-constraint sets, generated from generated from local spaces and local masters.
# See `/docs/src/dev/constraints.md` for the rationale behind this implementation.

# In the below implementation, `dof_to_constraint` is an array that, for each local dof, 
# gives the constraint set it belongs to (0 for unconstrained dofs).
# In particular we have `dof_is_slave = dof_to_constraint .> 0`.
#
# This also means that only ONE constraint can be applied to each DOF 
# (i.e. we cannot arbitrarily combine constraints from different sets on the same DOF).
# Also, this means that, for each constraint set, 
#    `` c_callback(csDOF_to_DOF, csDOF_gids) ``
# might not be asked for ALL possible slaves in that set, but only a subset of them
# (e.g. only the ones that have been selected). The callbacks need to account for that.
#
# Each callback returns `(csDOF_to_DOFs, csDOF_to_coeffs)`, or 
# `(csDOF_to_DOFs, csDOF_to_coeffs, csDOF_to_offsets)` for affine constraints.
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace}, callback::Tuple, dof_to_constraint
)

  # Create constraint gids
  dof_is_slave = map(x -> x .> 0, dof_to_constraint)
  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, dof_is_slave)

  # Generate partial constraints and merge them into (inconsistent but complete) slave tables 
  nc = length(callback)
  sDOF_to_c = map(getindex, dof_to_constraint, sDOF_to_DOF)
  c_to_csDOF_gids, sDOF_to_csDOF = split_gids_by_color(sDOF_gids, sDOF_to_c, nc)

  c_to_csDOF_to_DOF = map(sDOF_to_DOF, sDOF_to_c) do sDOF_to_DOF, sDOF_to_c
    ntuple(nc) do c
      sDOF_to_DOF[findall(==(c), sDOF_to_c)]
    end
  end |> tuple_of_arrays

  partials = map(x -> Vector{Any}(undef, nc), partition(cell_gids))
  for (c, (cb, csDOF_to_DOF, csDOF_gids)) in enumerate(zip(callback, c_to_csDOF_to_DOF, c_to_csDOF_gids))
    map(partials, cb(csDOF_to_DOF, csDOF_gids)...) do partials, csDOF_tables...
      partials[c] = csDOF_tables # (DOFs, coeffs) or (DOFs, coeffs, offsets)
    end
  end

  sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets = map(sDOF_to_c,sDOF_to_csDOF,partials) do sDOF_to_c, sDOF_to_csDOF, partials
    c_to_csDOF_DOFs = map(x -> x[1], partials)
    sDOF_to_DOFs = Arrays.merge_entries(sDOF_to_c, sDOF_to_csDOF, c_to_csDOF_DOFs...)
    c_to_csDOF_coeffs = map(x -> x[2], partials)
    sDOF_to_coeffs = Arrays.merge_entries(sDOF_to_c, sDOF_to_csDOF, c_to_csDOF_coeffs...)
    sDOF_to_offsets = eltype(sDOF_to_coeffs.data)[
      (length(partials[c]) > 2) ? partials[c][3][csDOF] : 0 for (c, csDOF) in zip(sDOF_to_c, sDOF_to_csDOF)
    ]
    return sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets
  end |> tuple_of_arrays

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof,
    sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets
  )
end

###########################################################################################
###########################################################################################
###########################################################################################
## Common to all options: From the constraint gids and the (inconsistent, open) slave tables 
## in local DOF ids, to the (consistent, closed) slave tables in local master ids.

function generate_distributed_constraints(
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof,
  sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets...
)
  DOF_gids, color_to_gid_offset = concatenate_constraint_gids(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  )

  # Close the constraints and make them consistent
  sDOF_to_gids, sDOF_to_coeffs, sDOF_to_offsets = close_distributed_constraints(
    sDOF_gids, DOF_gids, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets...
  )

  # From DOF gids to signed local master ids, adding the masters that are not local
  new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs = reindex_constraints(
    mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof,
    sDOF_to_gids, color_to_gid_offset
  )

  return sDOF_gids, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs, sDOF_to_coeffs, sDOF_to_offsets
end

###########################################################################################
###########################################################################################
###########################################################################################
# Helpers

# From slave tables in the (signed) dof ids of a local space, given in any order, to the
# tables the framework works with: one row per slave in `sDOF_to_DOF`, in that order, with
# the masters as DOFs (Dirichlet dofs "past the end" of the free ones).
#
# The input tables can have more slaves than the ones asked for. Null masters, used as 
# placeholders, are kept. Also returns, for each slave, its row in the input tables.
function reindex_slave_tables(
  space::FESpace, sDOF_to_DOF, _sDOF_to_dof, _sDOF_to_dofs::Table, _sDOF_to_coeffs::Table
)
  nfree = num_free_dofs(space)
  DOF_to_row = zeros(Int32, nfree + num_dirichlet_dofs(space))
  for (row, dof) in enumerate(_sDOF_to_dof)
    DOF_to_row[FESpaces._dof_to_DOF(dof,nfree)] = row
  end
  sDOF_to_row = DOF_to_row[sDOF_to_DOF]
  @check all(!iszero, sDOF_to_row) "There are slaves without a row in the given tables."

  _ptrs = _sDOF_to_dofs.ptrs
  ptrs = zeros(Int32, length(sDOF_to_row)+1)
  for (sDOF, row) in enumerate(sDOF_to_row)
    ptrs[sDOF+1] = _ptrs[row+1] - _ptrs[row]
  end
  Arrays.length_to_ptrs!(ptrs)

  DOFs = Vector{Int32}(undef, ptrs[end]-1)
  coeffs = Vector{eltype(_sDOF_to_coeffs.data)}(undef, ptrs[end]-1)
  for (sDOF, row) in enumerate(sDOF_to_row)
    for (k, _k) in zip(ptrs[sDOF]:(ptrs[sDOF+1]-1), _ptrs[row]:(_ptrs[row+1]-1))
      DOFs[k] = FESpaces._dof_to_DOF(_sDOF_to_dofs.data[_k],nfree)
      coeffs[k] = _sDOF_to_coeffs.data[_k]
    end
  end

  return Table(DOFs,ptrs), Table(coeffs,ptrs), sDOF_to_row
end

# `dof_is_slave` is a mask on the free dofs of each local space, or on all its DOFs 
# (free and Dirichlet) if Dirichlet dofs can also be slaves.
function generate_constraint_gids(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace}, dof_is_slave
)
  cell_to_DOFs, DOF_is_slave, DOF_to_dof = map(spaces, dof_is_slave) do space, dof_is_slave
    nfree = num_free_dofs(space)
    ndir  = num_dirichlet_dofs(space)
    if iszero(ndir)
      nlDOFs = nfree
      cell_to_DOFs = get_cell_dof_ids(space)
      DOF_is_slave = dof_is_slave
      DOF_to_dof = collect(Int32(1):Int32(nlDOFs))
    else
      nlDOFs = nfree + ndir
      dof_reindex = PosNegReindex(Int32(1):Int32(nfree),Int32(nfree+1):Int32(nlDOFs))
      cell_to_DOFs = lazy_map(Broadcasting(dof_reindex),get_cell_dof_ids(space))
      if length(dof_is_slave) == nlDOFs
        DOF_is_slave = dof_is_slave
      else
        DOF_is_slave = vcat(dof_is_slave, zeros(eltype(dof_is_slave),ndir))
      end
      DOF_to_dof = vcat(Int32(1):Int32(nfree),-(Int32(1):Int32(ndir)))
    end
    return cell_to_DOFs, DOF_is_slave, DOF_to_dof
  end |> tuple_of_arrays

  return generate_constraint_gids(
    cell_gids, cell_to_DOFs, DOF_is_slave, DOF_to_dof
  )
end

function generate_constraint_gids(
  cell_gids::PRange, cell_to_DOFs::AbstractArray, DOF_is_slave, DOF_to_dof
)
  # Create pos/neg local numberings
  DOF_to_color = map(DOF_is_slave, DOF_to_dof) do DOF_is_slave, DOF_to_dof
    DOF_to_color = zeros(Int8,length(DOF_is_slave))
    for DOF in eachindex(DOF_is_slave)
      if !iszero(DOF_is_slave[DOF]) # Slave DOF (1)
        DOF_to_color[DOF] = Int8(1)
      else # Master DOF: free (2) / dirichlet (3)
        DOF_to_color[DOF] = Int8(2) + Int8(DOF_to_dof[DOF] < 1)
      end
    end
    return DOF_to_color
  end

  # Generate global master and slave dof ids
  gids, _, color_to_clid_to_lid = generate_gids_by_color(
    cell_gids, cell_to_DOFs, DOF_to_color, 3
  )
  sDOF_gids, mfdof_gids, mddof_gids = gids

  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF = map(color_to_clid_to_lid) do color_to_clid_to_lid
    color_to_clid_to_lid[1], color_to_clid_to_lid[2], color_to_clid_to_lid[3]
  end |> tuple_of_arrays

  return sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof
end

# Distributed chain resolution: close on the owner, then communicate, and iterate.
#
# Input, per part:
#   - `sDOF_to_DOFs`, `sDOF_to_coeffs`: slave rows in LOCAL DOF ids. Only the OWNED rows
#     are read. Their masters must be local DOFs (owned or ghost).
#   - `sDOF_to_offsets`: optional, the offsets of the local slaves for affine constraints, 
#     i.e. `u_s = sum_m c_sm u_m + g_s`. Only the OWNED entries are read.
#   - `DOF_gids`: the [slaves | free masters | dirichlet masters] numbering given by
#     `concatenate_constraint_gids`. A DOF is a slave iff its gid is `<= length(sDOF_gids)`.
#
# Output, per part: the closed rows and offsets of ALL local slaves (owned and ghost). 
# The rows are given in DOF gids, since their masters do not need to be local.
#
# A row is FINAL if it has no slave entries. Each round, the owners substitute the slave
# entries whose row is final, and then send their rows to the ghosts. Since slaves are
# only ever substituted by final rows, an owned row never references a non-local slave,
# so every row an owner is waiting for arrives through the ghost layer of `sDOF_gids`.
#
# The number of rounds is 1 + C, with C the maximum number of owner changes along a
# chain of constraints. Constraints coming from a single source take one round.
#
# The offsets need no special treatment: The offset of a slave is stored in its row, as 
# the coefficient of a fictitious "unit" master whose gid is one past the last DOF gid. 
# When a slave is substituted its offset is scaled and accumulated like any other entry.
function close_distributed_constraints(
  sDOF_gids::PRange, DOF_gids::PRange, sDOF_to_DOFs, sDOF_to_coeffs, 
  sDOF_to_offsets = map(c -> zeros(eltype(c.data), length(c)), sDOF_to_coeffs);
  tol = 1000 * eps(Float64), max_rounds = 10
)
  n_sgids  = length(sDOF_gids)
  unit_gid = length(DOF_gids) + 1
  indices  = partition(sDOF_gids)

  # Owned rows in global ids, as two tables with the same pointers: master gids and
  # coefficients. Ghost rows stay empty (and not final) until they are received.
  gids, coeffs, is_final = map(
    sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets, indices, partition(DOF_gids)
  ) do sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets, sDOF_ids, DOF_ids
    DOF_to_gid = local_to_global(DOF_ids)

    ptrs = zeros(Int32, local_length(sDOF_ids) + 1)
    for s in own_to_local(sDOF_ids)
      ptrs[s+1] = length(dataview(sDOF_to_DOFs, s)) + !iszero(sDOF_to_offsets[s])
    end
    Arrays.length_to_ptrs!(ptrs)

    gids   = Table(Vector{Int}(undef, ptrs[end] - 1), ptrs)
    coeffs = Table(similar(sDOF_to_coeffs.data, ptrs[end] - 1), ptrs)
    is_final = fill(false, local_length(sDOF_ids))
    for s in own_to_local(sDOF_ids)
      n = length(dataview(sDOF_to_DOFs, s))
      copyto!(dataview(gids, s), view(DOF_to_gid, dataview(sDOF_to_DOFs, s)))
      copyto!(dataview(coeffs, s), dataview(sDOF_to_coeffs, s))
      if !iszero(sDOF_to_offsets[s])
        gids.data[ptrs[s]+n], coeffs.data[ptrs[s]+n] = unit_gid, sDOF_to_offsets[s]
      end
      is_final[s] = all(>(n_sgids), dataview(gids, s))
    end
    return gids, coeffs, is_final
  end |> tuple_of_arrays

  # Close the owned rows, send them to the ghosts, and repeat while there are open rows
  n_open = typemax(Int)
  for _ in 1:max_rounds
    gids, coeffs = map(gids, coeffs, is_final, indices) do gids, coeffs, is_final, sDOF_ids
      _close_owned_rows(gids, coeffs, is_final, sDOF_ids, n_sgids, tol)
    end |> tuple_of_arrays
    gids, coeffs = _consistent_rows(gids, coeffs, is_final, sDOF_gids)

    n_open_prev = n_open
    n_open = reduce(+, map(is_final, indices) do is_final, sDOF_ids
      count(s -> !is_final[s], own_to_local(sDOF_ids))
    end; init = 0)
    iszero(n_open) && break
    n_open < n_open_prev || error("The constraints have a cycle across processors.")
  end
  iszero(n_open) || error("""
    $n_open constraints are still open after $max_rounds rounds. The number of rounds
    needed is one plus the maximum number of processor boundaries crossed by a chain of
    constraints. Increase `max_rounds` if this is expected.
  """)

  # Take the unit masters out of the rows, into the offsets
  return map(gids, coeffs) do gids, coeffs
    offsets = zeros(eltype(coeffs.data), length(gids))
    ptrs = similar(gids.ptrs)
    ptrs[1] = k = 1
    for s in 1:length(gids)
      for (gid, coeff) in zip(dataview(gids, s), dataview(coeffs, s))
        if gid == unit_gid
          offsets[s] = coeff
        else
          gids.data[k], coeffs.data[k] = gid, coeff
          k += 1
        end
      end
      ptrs[s+1] = k
    end
    resize!(gids.data, k - 1)
    resize!(coeffs.data, k - 1)
    return Table(gids.data, ptrs), Table(coeffs.data, ptrs), offsets
  end |> tuple_of_arrays
end

# Closes the owned rows as far as the available final rows allow. Chains of owned rows
# are followed depth-first, so they never need more than one round.
function _close_owned_rows(gids::Table, coeffs::Table{T}, is_final, sDOF_ids, n_sgids, tol) where T
  rank, owner = part_id(sDOF_ids), local_to_owner(sDOF_ids)
  gid_to_sDOF = global_to_local(sDOF_ids) # Slave gids are the first block of the DOF gids

  new_rows   = Dict{Int,Vector{Pair{Int,T}}}() # sDOF => [gid => coeff, ...]
  is_pending = s -> owner[s] == rank && !is_final[s] && !haskey(new_rows, s)
  any(is_pending, 1:length(gids)) || return gids, coeffs

  stack, visiting = Int[], fill(false, length(gids))
  for root in 1:length(gids)
    is_pending(root) && push!(stack, root)
    while !isempty(stack)
      s = stack[end]
      if !is_pending(s) # Already closed through another row
        pop!(stack)
        continue
      end

      # The pending rows it depends on go first
      visiting[s] = true
      n_stack = length(stack)
      for gid in dataview(gids, s)
        gid > n_sgids && continue # True master
        t = gid_to_sDOF[gid]
        @check !iszero(t) "An owned constraint references a slave that is not local."
        is_pending(t) || continue
        visiting[t] && error("The constraints have a cycle.")
        push!(stack, t)
      end
      length(stack) > n_stack && continue
      pop!(stack)

      # Substitute the slaves whose row is final by their masters. The other slaves 
      # have to wait until their owner closes them.
      row = Pair{Int,T}[]
      for (gid, coeff) in zip(dataview(gids, s), dataview(coeffs, s))
        t = (gid > n_sgids) ? 0 : gid_to_sDOF[gid]
        if iszero(t) || !is_final[t]
          push!(row, gid => coeff)
        else
          row_t = haskey(new_rows, t) ? new_rows[t] : zip(dataview(gids, t), dataview(coeffs, t))
          append!(row, (gid_t => coeff * coeff_t for (gid_t, coeff_t) in row_t))
        end
      end

      # Sort by gid, add up the repeated entries and drop the (almost) zero ones
      sort!(row; by = first)
      n = 0
      for (gid, coeff) in row
        if n > 0 && first(row[n]) == gid
          row[n] = gid => last(row[n]) + coeff
        else
          row[n += 1] = gid => coeff
        end
      end
      resize!(row, n)
      filter!(e -> abs(last(e)) > tol, row)

      new_rows[s] = row
      is_final[s] = all(>(n_sgids) ∘ first, row)
      visiting[s] = false
    end
  end

  # New tables, with the closed rows in place of the old ones
  ptrs = similar(gids.ptrs)
  for s in 1:length(gids)
    ptrs[s+1] = haskey(new_rows, s) ? length(new_rows[s]) : length(dataview(gids, s))
  end
  Arrays.length_to_ptrs!(ptrs)

  new_gids   = Table(similar(gids.data, ptrs[end] - 1), ptrs)
  new_coeffs = Table(similar(coeffs.data, ptrs[end] - 1), ptrs)
  for s in 1:length(gids)
    if haskey(new_rows, s)
      map!(first, dataview(new_gids, s), new_rows[s])
      map!(last, dataview(new_coeffs, s), new_rows[s])
    else
      dataview(new_gids, s) .= dataview(gids, s)
      dataview(new_coeffs, s) .= dataview(coeffs, s)
    end
  end
  return new_gids, new_coeffs
end

# Overwrites the ghost rows with their owner's. The sizes go first, then the rows.
function _consistent_rows(gids, coeffs, is_final, sDOF_gids::PRange)
  indices = partition(sDOF_gids)
  n_sgids = length(sDOF_gids)

  sizes = map(gids, indices) do gids, sDOF_ids
    sizes = zeros(Int32, length(gids))
    for s in own_to_local(sDOF_ids)
      sizes[s] = length(dataview(gids, s))
    end
    return sizes
  end
  consistent!(PVector(sizes, indices)) |> wait

  gids, coeffs = map(gids, coeffs, sizes, indices) do gids, coeffs, sizes, sDOF_ids
    ptrs = pushfirst!(sizes, zero(Int32))
    Arrays.length_to_ptrs!(ptrs)
    new_gids   = Table(similar(gids.data, ptrs[end] - 1), ptrs)
    new_coeffs = Table(similar(coeffs.data, ptrs[end] - 1), ptrs)
    for s in own_to_local(sDOF_ids)
      dataview(new_gids, s) .= dataview(gids, s)
      dataview(new_coeffs, s) .= dataview(coeffs, s)
    end
    return new_gids, new_coeffs
  end |> tuple_of_arrays
  t1 = consistent!(PVector(map(jagged_array, gids), indices))
  t2 = consistent!(PVector(map(jagged_array, coeffs), indices))
  wait(t1); wait(t2)

  map(gids, is_final, indices) do gids, is_final, sDOF_ids
    for s in ghost_to_local(sDOF_ids)
      is_final[s] = all(>(n_sgids), dataview(gids, s))
    end
  end
  return gids, coeffs
end

# Converts the closed rows from DOF gids to signed local master ids (positive = mfdof,
# negative = mddof). The masters that are not local (they can also appear in owned rows!)
# are added as ghosts to `mfdof_gids` and `mddof_gids`, and have no dof in the local 
# space, i.e. `mDOF_to_dof == 0`.
#
# The owners of those masters are not communicated, they are recovered from their gids.
# This relies on `generate_gids_by_color` numbering the gids of each color contiguously 
# per processor, so that the first gid of each processor is all we need.
function reindex_constraints(
  mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof,
  sDOF_to_gids, color_to_gid_offset
)
  mfdof_owner_to_ngids, mddof_owner_to_ngids = map((mfdof_gids, mddof_gids)) do gids
    gather(map(own_length, partition(gids)); destination = :all)
  end

  new_mfdof_indices, new_mddof_indices, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs = map(
    partition(mfdof_gids), partition(mddof_gids), mfdof_owner_to_ngids, mddof_owner_to_ngids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof, sDOF_to_gids
  ) do mfdof_ids, mddof_ids, mfdof_owner_to_ngids, mddof_owner_to_ngids,
      sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_dof, sDOF_to_gids

    # For free and Dirichlet masters: local ids, first gid of each owner, new ghosts
    free, diri = map(
      (mfdof_ids, mddof_ids), (mfdof_owner_to_ngids, mddof_owner_to_ngids)
    ) do ids, owner_to_ngids
      owner_to_first_gid = cumsum(vcat(1, owner_to_ngids))
      @check all(
        searchsortedlast(owner_to_first_gid, gid) == owner
        for (gid, owner) in zip(local_to_global(ids), local_to_owner(ids))
      ) "The gids of each color must be contiguous per processor."
      return ids, owner_to_first_gid, Dict{Int,Tuple{Int32,Int32}}() # gid => (lid, owner)
    end

    mdofs = Vector{Int32}(undef, length(sDOF_to_gids.data))
    for (k, DOF_gid) in enumerate(sDOF_to_gids.data)
      @check DOF_gid > color_to_gid_offset[2] "The constraints are not closed."
      is_free = DOF_gid <= color_to_gid_offset[3]
      ids, owner_to_first_gid, new_ids = is_free ? free : diri
      gid = DOF_gid - color_to_gid_offset[is_free ? 2 : 3]
      lid = global_to_local(ids)[gid]
      if iszero(lid)
        lid, _ = get!(new_ids, gid) do
          Int32(local_length(ids) + length(new_ids) + 1), Int32(searchsortedlast(owner_to_first_gid, gid))
        end
      end
      mdofs[k] = is_free ? lid : -lid
    end
    sDOF_to_mdofs = Table(mdofs, sDOF_to_gids.ptrs)

    # mDOF_to_dof layout: [local mfdofs | new mfdofs (0) | local mddofs | new mddofs (0)]
    new_mfdof_ids = expand_gids(mfdof_ids, free[3])
    new_mddof_ids = expand_gids(mddof_ids, diri[3])
    n_mfdofs = local_length(new_mfdof_ids)
    mDOF_to_dof = zeros(Int32, n_mfdofs + local_length(new_mddof_ids))
    for (mfdof, DOF) in enumerate(mfdof_to_DOF)
      mDOF_to_dof[mfdof] = DOF_to_dof[DOF]
    end
    for (mddof, DOF) in enumerate(mddof_to_DOF)
      mDOF_to_dof[n_mfdofs + mddof] = DOF_to_dof[DOF]
    end
    sDOF_to_dof = DOF_to_dof[sDOF_to_DOF]

    return new_mfdof_ids, new_mddof_ids, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs
  end |> tuple_of_arrays

  return PRange(new_mfdof_indices), PRange(new_mddof_indices), mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs
end

# Can be replaced by union_ghost in PartitionedArrays v0.5
function expand_gids(gids, new_gids)
  rank = part_id(gids)
  n_global = global_length(gids)
  n_old = local_length(gids)
  n_new = n_old + length(new_gids)
  lid_to_gid = Vector{Int}(undef,n_new)
  lid_to_owner = Vector{Int32}(undef,n_new)
  lid_to_gid[1:n_old] .= local_to_global(gids)
  lid_to_owner[1:n_old] .= local_to_owner(gids)
  for (gid, (lid, owner)) in new_gids
    lid_to_gid[lid] = gid
    lid_to_owner[lid] = owner
  end
  return LocalIndices(n_global, rank, lid_to_gid, lid_to_owner)
end

function concatenate_constraint_gids(
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
)
  function map_b_to_a!(a_l2g,a_l2o,b2a,b_ids,o)
    @views a_l2g[b2a] .= local_to_global(b_ids) .+ o
    @views a_l2o[b2a] .= local_to_owner(b_ids)
  end
  # DOF gids = [slaves | free masters | Dirichlet masters]
  color_to_gid_offset = cumsum((0, map(length, (sDOF_gids, mfdof_gids, mddof_gids))...))
  DOF_gids_indices = map(
    partition(sDOF_gids), partition(mfdof_gids), partition(mddof_gids),
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  ) do s_ids, mf_ids, md_ids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
    n_DOFs = length(sDOF_to_DOF) + length(mfdof_to_DOF) + length(mddof_to_DOF)
    lid_to_gid   = Vector{Int}(undef, n_DOFs)
    lid_to_owner = Vector{Int32}(undef, n_DOFs)
    map_b_to_a!(lid_to_gid, lid_to_owner, sDOF_to_DOF, s_ids, color_to_gid_offset[1])
    map_b_to_a!(lid_to_gid, lid_to_owner, mfdof_to_DOF, mf_ids, color_to_gid_offset[2])
    map_b_to_a!(lid_to_gid, lid_to_owner, mddof_to_DOF, md_ids, color_to_gid_offset[3])
    LocalIndices(color_to_gid_offset[end], part_id(s_ids), lid_to_gid, lid_to_owner)
  end
  return PRange(DOF_gids_indices), color_to_gid_offset
end
