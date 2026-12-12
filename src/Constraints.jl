#############################
## OPTION 1: Single-constraint set, generated from local spaces and local masters.

# This function REQUIRES that :
#   - all `DOFs` are LOCAL (i.e. no masters on other processors)
#   - The OWNED constraints are filled in, GHOST constraints are allocated (but will be thrown away)
#
# The reason we require this is because we rely on the local space cell_to_dofs to generate
# the global constraint and master gids. 
#
# The constraints can be affine, i.e. `u_s = sum_m c_sm u_m + g_s`. The offsets `g_s` are
# optional, and given for each local slave (only the OWNED ones are read).
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace},
  _sDOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets...
)
  dof_is_slave = map(spaces, _sDOF_to_dof) do space, _sDOF_to_dof
    dof_is_slave = fill(false, num_free_dofs(space))
    dof_is_slave[_sDOF_to_dof] .= true
    return dof_is_slave
  end

  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, dof_is_slave)

  map(sDOF_to_DOF, _sDOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs) do sDOF_to_DOF, _sDOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs
    @notimplementedif sDOF_to_DOF != _sDOF_to_dof """
      TODO: Apply permutation to tables
    """
  end

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids, 
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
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
  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, dof_is_slave)

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    callback(sDOF_to_DOF, sDOF_gids)...
  )
end

function generate_distributed_constraints(
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
  sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets...
)

  DOF_gids, offsets = concatenate_constraint_gids(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  )
  new_DOFs, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets = close_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids, DOF_gids, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets...
  )

  new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof = reindex_constraints!(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, new_DOFs, offsets
  )

  return sDOF_gids, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets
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
# might not asked for ALL possible slaves in that set, but only a subset of them
# (e.g. only the ones that have been selected). The callbacks need to account for that.
#
# Each callback returns `(csDOF_to_DOFs, csDOF_to_coeffs)`, or 
# `(csDOF_to_DOFs, csDOF_to_coeffs, csDOF_to_offsets)` for affine constraints.
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace}, callback::Tuple, dof_to_constraint
)

  # Create constraint gids
  dof_is_slave = map(x -> x .> 0, dof_to_constraint)
  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof = 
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

  # Close the constraints and make them consistent
  DOF_gids, offsets = concatenate_constraint_gids(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  )
  new_DOFs, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets = close_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids, DOF_gids, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_offsets
  )

  # Reindex DOF tables to signed mDOF indices, expand mfdof/mddof gids, etc..
  new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof = reindex_constraints!(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, new_DOFs, offsets
  )
  sDOF_to_mdofs = sDOF_to_DOFs # Has been reindexed!

  return sDOF_gids, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs, sDOF_to_coeffs, sDOF_to_offsets
end

###########################################################################################
###########################################################################################
###########################################################################################
# Helpers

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
      DOF_is_slave = vcat(dof_is_slave, zeros(eltype(dof_is_slave),ndir))
      DOF_to_dof = vcat(Int32(1):Int32(nfree),-(Int32(1):Int32(ndir)))
    end
    return cell_to_DOFs, DOF_is_slave, DOF_to_dof
  end |> tuple_of_arrays

  return generate_constraint_gids(
    cell_gids, cell_to_DOFs, DOF_is_slave, DOF_to_dof
  )
end

function generate_constraint_gids(
  cell_gids::PRange, cell_to_DOFs::AbstractArray{<:Table}, DOF_is_slave, DOF_to_dof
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
  gids, DOF_to_clid, color_to_clid_to_lid = generate_gids_by_color(
    cell_gids, cell_to_DOFs, DOF_to_color, 3
  )
  sDOF_gids, mfdof_gids, mddof_gids = gids

  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF = map(
    DOF_to_clid, color_to_clid_to_lid
  ) do DOF_to_clid, color_to_clid_to_lid
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF = color_to_clid_to_lid
    n_mfdofs = length(mfdof_to_DOF)
    DOF_to_mDOF = zeros(Int32,length(DOF_to_clid))
    for (mfdof, DOF) in enumerate(mfdof_to_DOF)
      DOF_to_mDOF[DOF] = mfdof
    end
    for (mddof, DOF) in enumerate(mddof_to_DOF)
      DOF_to_mDOF[DOF] = n_mfdofs + mddof
    end
    return sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF
  end |> tuple_of_arrays

  return sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof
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
# Output, per part: the closed rows and offsets of ALL local slaves (owned and ghost), in 
# extended local DOF ids, and `new_DOFs: DOF_gid => (DOF_lid, owner)`, the masters that 
# are not local (fictitious DOFs), as expected by `reindex_constraints!`.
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
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange, DOF_gids::PRange,
  sDOF_to_DOFs, sDOF_to_coeffs, 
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

  # The owners of the masters are not communicated, they are recovered from the gids.
  # This relies on `generate_gids_by_color` numbering the DOFs of each color (slaves,
  # free masters, Dirichlet masters) contiguously per processor. The DOF gids are then
  # sorted by (color, owner), so the first gid of each (color, owner) is all we need.
  color_to_owner_to_ngids = map((sDOF_gids, mfdof_gids, mddof_gids)) do color_gids
    gather(map(own_length, partition(color_gids)); destination = :all)
  end

  # Back to local DOF ids. Masters that are not local are appended as fictitious DOFs,
  # and the unit masters are taken out of the rows, into the offsets.
  return map(
    gids, coeffs, partition(DOF_gids), color_to_owner_to_ngids...
  ) do gids, coeffs, DOF_ids, color_to_owner_to_ngids...
    n_parts = length(first(color_to_owner_to_ngids))
    first_gids = cumsum(vcat(1, color_to_owner_to_ngids...))
    find_owner(gid) = mod1(searchsortedlast(first_gids, gid), n_parts)
    @check all(
      find_owner(gid) == owner
      for (gid, owner) in zip(local_to_global(DOF_ids), local_to_owner(DOF_ids))
    ) "The gids of each color must be contiguous per processor."

    gid_to_DOF = global_to_local(DOF_ids)
    n_DOFs     = local_length(DOF_ids)
    new_DOFs   = Dict{Int,Tuple{Int32,Int32}}()
    offsets    = zeros(eltype(coeffs.data), length(gids))
    ptrs       = similar(gids.ptrs)
    DOFs       = Vector{Int32}(undef, length(gids.data))
    k = 0
    for s in 1:length(gids)
      for (gid, coeff) in zip(dataview(gids, s), dataview(coeffs, s))
        if gid == unit_gid
          offsets[s] = coeff
          continue
        end
        DOF = gid_to_DOF[gid]
        if iszero(DOF) # Remote master. Can also appear in owned rows!
          DOF, _ = get!(() -> (n_DOFs + 1, find_owner(gid)), new_DOFs, gid)
          n_DOFs = max(n_DOFs, DOF)
        end
        k += 1
        DOFs[k], coeffs.data[k] = DOF, coeff
      end
      ptrs[s+1] = k + 1
    end
    ptrs[1] = 1
    resize!(DOFs, k)
    resize!(coeffs.data, k)
    return new_DOFs, Table(DOFs, ptrs), Table(coeffs.data, ptrs), offsets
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
        elseif haskey(new_rows, t)
          append!(row, (_gid => coeff * _coeff for (_gid, _coeff) in new_rows[t]))
        else
          append!(row, (_gid => coeff * _coeff for (_gid, _coeff) in zip(dataview(gids, t), dataview(coeffs, t))))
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

# Reindexes the master DOF entries in sDOF_to_DOFs (currently holding extended local DOF
# indices after close_distributed_constraints) to signed local mDOF indices (positive = mfdof,
# negative = mddof). Also expands mfdof_gids and mddof_gids to include any fictitious
# master DOFs that arrived from other processors, and produces mDOF_to_dof / sDOF_to_dof.
#
# offsets = cumsum((0, global_length(sDOF_gids), global_length(mfdof_gids), global_length(mddof_gids)))
# new_DOFs: per-part Dict{Int,Tuple{Int32,Int32}} mapping DOF_global_gid → (DOF_lid, owner),
#           built by close_distributed_constraints.
function reindex_constraints!(
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
  sDOF_to_DOFs, new_DOFs, offsets
)
  new_mfdof_indices, new_mddof_indices, mDOF_to_dof, sDOF_to_dof = map(
    partition(mfdof_gids), partition(mddof_gids),
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, new_DOFs
  ) do mfdof_ids, mddof_ids,
      sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
      sDOF_to_DOFs, new_DOFs

    n_DOFs   = length(DOF_to_mDOF)
    n_mfdofs = length(mfdof_to_DOF)
    n_mddofs = length(mddof_to_DOF)

    # Classify each fictitious DOF as mfdof or mddof using its global DOF gid,
    # assign it a new local mDOF lid, and record the DOF_lid → signed_mDOF_lid
    # mapping needed for the sDOF_to_DOFs conversion below.
    new_mfdof = Dict{Int,Tuple{Int32,Int32}}()
    new_mddof = Dict{Int,Tuple{Int32,Int32}}()
    DOF_lid_to_signed_mDOF = Dict{Int,Int32}()
    n_new_mfdofs = 0
    n_new_mddofs = 0
    for (DOF_gid, (DOF_lid, owner)) in new_DOFs
      if DOF_gid <= offsets[3]  # mfdof: offsets[2] < DOF_gid <= offsets[3]
        n_new_mfdofs += 1
        mfdof_gid = DOF_gid - offsets[2]
        mfdof_lid = Int32(n_mfdofs + n_new_mfdofs)
        new_mfdof[mfdof_gid] = (mfdof_lid, owner)
        DOF_lid_to_signed_mDOF[DOF_lid] = mfdof_lid
      else  # mddof: offsets[3] < DOF_gid <= offsets[4]
        n_new_mddofs += 1
        mddof_gid = DOF_gid - offsets[3]
        mddof_lid = Int32(n_mddofs + n_new_mddofs)
        new_mddof[mddof_gid] = (mddof_lid, owner)
        DOF_lid_to_signed_mDOF[DOF_lid] = -mddof_lid
      end
    end

    # Reindex sDOF_to_DOFs.data in-place: local DOF indices → signed local mDOF indices
    data = sDOF_to_DOFs.data
    for k in eachindex(data)
      DOF = data[k]
      if DOF <= n_DOFs
        mDOF = DOF_to_mDOF[DOF]
        data[k] = (mDOF <= n_mfdofs) ? mDOF : -(mDOF - n_mfdofs)
      else  # fictitious DOF introduced by close_distributed_constraints
        data[k] = DOF_lid_to_signed_mDOF[DOF]
      end
    end

    # mDOF_to_dof layout: [orig mfdofs | new fictitious mfdofs (0) | orig mddofs | new fictitious mddofs (0)]
    mDOF_to_dof = zeros(Int32, n_mfdofs + n_new_mfdofs + n_mddofs + n_new_mddofs)
    for (mfdof, DOF) in enumerate(mfdof_to_DOF)
      mDOF_to_dof[mfdof] = DOF_to_dof[DOF]
    end
    mddof_offset = n_mfdofs + n_new_mfdofs
    for (mddof, DOF) in enumerate(mddof_to_DOF)
      mDOF_to_dof[mddof_offset + mddof] = DOF_to_dof[DOF]
    end

    sDOF_to_dof = DOF_to_dof[sDOF_to_DOF]

    new_mfdof_ids = expand_gids(mfdof_ids, new_mfdof)
    new_mddof_ids = expand_gids(mddof_ids, new_mddof)
    return new_mfdof_ids, new_mddof_ids, mDOF_to_dof, sDOF_to_dof
  end |> tuple_of_arrays

  new_mfdof_gids = PRange(new_mfdof_indices)
  new_mddof_gids = PRange(new_mddof_indices)
  return new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof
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
  offsets = cumsum((0, map(length, (sDOF_gids, mfdof_gids, mddof_gids))...))
  DOF_gids_indices = map(
    partition(sDOF_gids), partition(mfdof_gids), partition(mddof_gids),
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  ) do s_ids, mf_ids, md_ids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
    n_DOFs = length(sDOF_to_DOF) + length(mfdof_to_DOF) + length(mddof_to_DOF)
    lid_to_gid   = Vector{Int}(undef, n_DOFs)
    lid_to_owner = Vector{Int32}(undef, n_DOFs)
    map_b_to_a!(lid_to_gid, lid_to_owner, sDOF_to_DOF, s_ids, offsets[1])
    map_b_to_a!(lid_to_gid, lid_to_owner, mfdof_to_DOF, mf_ids, offsets[2])
    map_b_to_a!(lid_to_gid, lid_to_owner, mddof_to_DOF, md_ids, offsets[3])
    LocalIndices(offsets[end], part_id(s_ids), lid_to_gid, lid_to_owner)
  end
  return PRange(DOF_gids_indices), offsets
end

###########################################################################################
###########################################################################################
###########################################################################################
## OPTION 3: Single-constraint set, generated from global space and (possibly) non-local masters.
# TODO: I am not 100% sure how to make this useful. In what kind of situations would 
#       we have non-local masters but no global numbering? It is weird.

# This function allows for non-local masters, but REQUIRES a pre-existing global numbering 
# for the original dofs.
# function generate_constraint_gids(
#   DOF_gids::PRange, sDOF_to_DOF::AbstractArray{<:AbstractVector}, sDOF_to_DOFs, DOF_to_isdirichlet
# )
#   DOF_to_color = map(
#     partition(DOF_gids), sDOF_to_DOF, sDOF_to_DOFs, DOF_to_isdirichlet
#   ) do DOF_ids, sDOF_to_DOF, sDOF_to_DOFs, DOF_to_isdirichlet
#     DOF_to_color = zeros(Int8, length(DOF_ids))
#     DOF_to_oDOF = local_to_own(DOF_ids)
#     for (sDOF, DOF) in enumerate(sDOF_to_DOF)
#       iszero(DOF_to_oDOF[DOF]) && continue # Ghost DOF, ignore
#       DOF_to_color[DOF] = 1
#       for DOF2 in dataview(sDOF_to_DOFs, sDOF)
#         DOF_to_color[DOF2] = 2 + Int8(DOF_to_isdirichlet[DOF2])
#       end
#     end
#     return DOF_to_color
#   end
#   wait(consistent!(PVector(DOF_to_color, partition(DOF_gids))))
# 
#   sDOF_gids, mfdof_gids, mddof_gids = split_gids_by_color(
#     DOF_gids, DOF_to_color, 3
#   )
# 
#   mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF = map(
#     DOF_to_color
#   ) do DOF_to_clid, color_to_clid_to_lid
#     sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF = color_to_clid_to_lid
#     n_mfdofs = length(mfdof_to_DOF)
#     DOF_to_mDOF = zeros(Int32,length(DOF_to_clid))
#     for (mfdof, DOF) in enumerate(mfdof_to_DOF)
#       DOF_to_mDOF[DOF] = mfdof
#     end
#     for (mddof, DOF) in enumerate(mddof_to_DOF)
#       DOF_to_mDOF[DOF] = n_mfdofs + mddof
#     end
#     return sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF
#   end |> tuple_of_arrays
# 
#   return sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof
# end
