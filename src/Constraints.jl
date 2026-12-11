#############################
## OPTION 1: Single-constraint set, generated from local spaces and local masters.

# This function REQUIRES that :
#   - all `DOFs` are LOCAL (i.e. no masters on other processors)
#   - The OWNED constraints are filled in, GHOST constraints are allocated (but will be thrown away)
#
# The reason we require this is because we rely on the local space cell_to_dofs to generate
# the global constraint and master gids. 
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace},
  _sDOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs
)
  dof_is_slave = map(spaces, _sDOF_to_dof) do space, _sDOF_to_dof
    dof_is_slave = fill(false, num_free_dofs(space))
    dof_is_slave[_sDOF_to_dof] .= true
    return dof_is_slave
  end

  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, dof_is_slave)

  sDOF_to_DOFs, sDOF_to_coeffs = permute_constraints!(
    sDOF_to_DOF, _sDOF_to_dof, DOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs
  )

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids, 
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, sDOF_to_coeffs, spaces
  )
end

# Same as above, but with a callback to generate the master dofs and coefficients. 
# What we callback allows you to do is to wait until after the global constraint gids have been generated.
function generate_distributed_constraints(
  cell_gids::PRange, spaces::AbstractArray{<:FESpace}, callback::Function, dof_is_slave
)
  sDOF_gids, mfdof_gids, mddof_gids, sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof = 
    generate_constraint_gids(cell_gids, spaces, dof_is_slave)

  sDOF_to_DOFs, sDOF_to_coeffs = callback(sDOF_to_DOF, sDOF_gids)

  return generate_distributed_constraints(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, sDOF_to_coeffs, spaces
  )
end

function generate_distributed_constraints(
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
  sDOF_to_DOFs, sDOF_to_coeffs, spaces
)

  DOF_gids, offsets = concatenate_constraint_gids(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  )
  new_DOFs = consistent_constraints!(
    sDOF_gids, DOF_gids, sDOF_to_DOFs, sDOF_to_coeffs
  )

  new_n_fdofs, new_n_ddofs, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof = reindex_constraints!(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, new_DOFs, offsets, spaces
  )

  return sDOF_gids, new_n_fdofs, new_n_ddofs, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs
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
    csDOF_to_DOFs, csDOF_to_coeffs, csDOF_to_closeable = cb(csDOF_to_DOF, csDOF_gids)
    map(partials, csDOF_to_DOFs, csDOF_to_coeffs, csDOF_to_closeable) do partials, csDOF_to_DOFs, csDOF_to_coeffs, csDOF_to_closeable
      partials[c] = (csDOF_to_DOFs, csDOF_to_coeffs, csDOF_to_closeable)
    end
  end

  sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_closeable = map(sDOF_to_c, sDOF_to_csDOF, partials) do sDOF_to_c, sDOF_to_csDOF, partials
    c_to_csDOF_DOFs = map(first, partials)
    sDOF_to_DOFs = Arrays.merge_entries(sDOF_to_c, sDOF_to_csDOF, c_to_csDOF_DOFs...)

    c_to_csDOF_coeffs = map(x -> x[2], partials)
    sDOF_to_coeffs = Arrays.merge_entries(sDOF_to_c, sDOF_to_csDOF, c_to_csDOF_coeffs...)
    
    c_to_csDOF_closeable = map(last, partials)
    # sDOF_to_closeable not a table
    sDOF_to_closeable = [c_to_csDOF_closeable[c][i] for (c, i) in zip(sDOF_to_c, sDOF_to_csDOF)]

    return sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_closeable
  end |> tuple_of_arrays

  # Close closeable constraint tables and reorder sDOF_ids
  sDOF_indices, sDOF_to_DOF, closed_sDOF_to_DOFs, closed_sDOF_to_coeffs, unclosed_sDOF_to_DOFs, unclosed_sDOF_to_coeffs = map(
    spaces, sDOF_to_DOF, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_closeable, partition(sDOF_gids)
  ) do space, sDOF_to_DOF, sDOF_to_DOFs, sDOF_to_coeffs, sDOF_to_closeable, sDOF_ids

    n_DOFs = num_free_dofs(space) + num_dirichlet_dofs(space)

    # 1. Extract closeable rows and close them locally
    closeable_sDOF_indices = findall(sDOF_to_closeable)
    non_closeable_sDOF_indices = findall(!, sDOF_to_closeable)

    _sDOF_to_DOF = sDOF_to_DOF[closeable_sDOF_indices]
    _sDOF_to_DOFs, _sDOF_to_coeffs = reindex_tables(closeable_sDOF_indices, sDOF_to_DOFs, sDOF_to_coeffs)

    closed_sDOF_to_DOF, closed_sDOF_to_DOFs, closed_sDOF_to_coeffs, _ = FESpaces.close_slave_constraint_tables(
      n_DOFs, n_DOFs, _sDOF_to_DOF, _sDOF_to_DOFs, _sDOF_to_coeffs;
      keys = local_to_global(sDOF_ids)[closeable_sDOF_indices]
    )
    # close_slave_constraint_tables returns its input tables when there are no chains,
    # and new tables with other eltypes (e.g. Int data) otherwise. Whether a part has
    # chains is local, so we convert back to the input types: these tables are later
    # exchanged as JaggedArrays, which requires the same eltype on every part
    closed_sDOF_to_DOFs   = _convert_table(_sDOF_to_DOFs, closed_sDOF_to_DOFs)
    closed_sDOF_to_coeffs = _convert_table(_sDOF_to_coeffs, closed_sDOF_to_coeffs)

    # 2. Compute full permutation: [DAG-permuted closeable entries | non-closeable entries]
    DOF_to_sDOF = find_inverse_index_map(sDOF_to_DOF, n_DOFs)
    closeable_perm = DOF_to_sDOF[closed_sDOF_to_DOF]
    full_perm = vcat(closeable_perm, non_closeable_sDOF_indices)

    # 3. Rebuild LocalIndices with the new permutation
    new_sDOF_ids = LocalIndices(
      global_length(sDOF_ids),
      part_id(sDOF_ids),
      local_to_global(sDOF_ids)[full_perm],
      local_to_owner(sDOF_ids)[full_perm]
    )
    new_sDOF_to_DOF = sDOF_to_DOF[full_perm]

    # 4. Extract unclosed (I,H) rows
    unclosed_sDOF_to_DOFs, unclosed_sDOF_to_coeffs = reindex_tables(non_closeable_sDOF_indices, sDOF_to_DOFs, sDOF_to_coeffs)

    return new_sDOF_ids, new_sDOF_to_DOF, closed_sDOF_to_DOFs, closed_sDOF_to_coeffs, unclosed_sDOF_to_DOFs, unclosed_sDOF_to_coeffs
  end |> tuple_of_arrays
  sDOF_gids = PRange(sDOF_indices)

  # Extend to ghost with closeable from other processors
  closed_sDOF_to_DOFs, closed_sDOF_to_coeffs = 
    extend_to_ghost(sDOF_gids, closed_sDOF_to_DOFs, closed_sDOF_to_coeffs)

  # Concatenate to pass to global DOF numbering
  DOF_gids, offsets = concatenate_constraint_gids(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF
  )

  resolved_sDOF_to_DOFs, resolved_sDOF_to_owners, resolved_sDOF_to_coeffs, closed_sDOF_to_owners = 
    compute_non_closeable_constraints!(
      sDOF_gids, DOF_gids, sDOF_to_DOF, 
      closed_sDOF_to_DOFs, closed_sDOF_to_coeffs, 
      unclosed_sDOF_to_DOFs, unclosed_sDOF_to_coeffs
    )

  # Make constraints consistent
  new_DOFs, sDOF_to_DOFs, sDOF_to_coeffs = consistent_constraints!(
    sDOF_gids, DOF_gids,
    closed_sDOF_to_DOFs, closed_sDOF_to_owners, closed_sDOF_to_coeffs,
    resolved_sDOF_to_DOFs, resolved_sDOF_to_owners, resolved_sDOF_to_coeffs
  )

  # Reindex DOF tables to signed mDOF indices, expand mfdof/mddof gids, etc..
  new_n_fdofs, new_n_ddofs, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof = reindex_constraints!(
    sDOF_gids, mfdof_gids, mddof_gids,
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, new_DOFs, offsets, spaces
  )
  sDOF_to_mdofs = sDOF_to_DOFs # Has been reindexed!

  return sDOF_gids, new_n_fdofs, new_n_ddofs, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs, sDOF_to_coeffs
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

function extend_to_ghost(sDOF_gids::PRange, closed_sDOF_to_DOFs, closed_sDOF_to_coeffs)

  # 1. Count master DOFs on owned closeable entries and exchange row sizes across processors
  sDOF_to_nldofs = map(closed_sDOF_to_DOFs, partition(sDOF_gids)) do closed_DOFs, sDOF_ids
    n_local = length(sDOF_ids)
    n_closeable = length(closed_DOFs)
    nldofs = zeros(Int32, n_local)
    rank = part_id(sDOF_ids)
    l2o = local_to_owner(sDOF_ids)
    for lid in 1:n_closeable
      if l2o[lid] == rank
        nldofs[lid] = closed_DOFs.ptrs[lid+1] - closed_DOFs.ptrs[lid]
      end
    end
    return nldofs
  end
  consistent!(PVector(sDOF_to_nldofs, partition(sDOF_gids))) |> wait
  
  # 2. Allocate full tables of length n_local and populate owned closeable entries
  extended_sDOF_to_DOFs, extended_sDOF_to_coeffs = map(
    closed_sDOF_to_DOFs, closed_sDOF_to_coeffs, sDOF_to_nldofs, partition(sDOF_gids)
  ) do closed_DOFs, closed_coeffs, sDOF_to_nldofs, sDOF_ids
    n_local = length(sDOF_to_nldofs)
    n_closeable = length(closed_DOFs)
    rank = part_id(sDOF_ids)
    l2o = local_to_owner(sDOF_ids)
    ptrs = zeros(Int32, n_local + 1)
    ptrs[1] = 1
    for i in 1:n_local
      ptrs[i+1] = ptrs[i] + sDOF_to_nldofs[i]
    end
    ndata = ptrs[end] - 1
    # Allocate full data arrays
    data_DOFs   = zeros(eltype(closed_DOFs.data), ndata)
    data_coeffs = zeros(eltype(closed_coeffs.data), ndata)
    # Fill owned closeable rows (ghosts and non-closeable entries remain 0 placeholders)
    for lid in 1:n_closeable
      if l2o[lid] == rank
        src_range = closed_DOFs.ptrs[lid]:(closed_DOFs.ptrs[lid+1] - 1)
        dst_range = ptrs[lid]:(ptrs[lid+1] - 1)
        data_DOFs[dst_range]   .= closed_DOFs.data[src_range]
        data_coeffs[dst_range] .= closed_coeffs.data[src_range]
      end
    end
    return Table(data_DOFs, ptrs), Table(data_coeffs, ptrs)
  end |> tuple_of_arrays

  return extended_sDOF_to_DOFs, extended_sDOF_to_coeffs
end

function compute_non_closeable_constraints!(
  sDOF_gids::PRange, DOF_gids::PRange, sDOF_to_DOF,
  closed_sDOF_to_DOFs, closed_sDOF_to_coeffs,
  unclosed_sDOF_to_DOFs, unclosed_sDOF_to_coeffs;
  tol::Float64 = 1000 * eps(Float64)
)

  # 1. Record master owners on owned closeable entries & map to global DOFs
  closed_sDOF_to_owners = map(closed_sDOF_to_DOFs, partition(DOF_gids)) do closed_DOFs, DOF_ids
    l2g = local_to_global(DOF_ids)
    l2o = local_to_owner(DOF_ids)
    data = closed_DOFs.data
    owners = zeros(eltype(l2o), length(data))
    for k in eachindex(data)
      iszero(data[k]) && continue
      owners[k] = l2o[data[k]]
      data[k]   = l2g[data[k]]
    end
    return Table(owners, closed_DOFs.ptrs)
  end

  # Communicate closeable DOFs, master owners, and coeffs to ghosts
  t1 = consistent!(PVector(map(jagged_array, closed_sDOF_to_DOFs), partition(sDOF_gids)))
  t2 = consistent!(PVector(map(jagged_array, closed_sDOF_to_owners), partition(sDOF_gids)))
  t3 = consistent!(PVector(map(jagged_array, closed_sDOF_to_coeffs), partition(sDOF_gids)))
  wait(t1); wait(t2); wait(t3)

  # 2. Close owned (I,H) rows and track master owners
  resolved_sDOF_to_DOFs, resolved_sDOF_to_owners, resolved_sDOF_to_coeffs = map(
      closed_sDOF_to_DOFs, closed_sDOF_to_owners, closed_sDOF_to_coeffs,
      unclosed_sDOF_to_DOFs, unclosed_sDOF_to_coeffs,
      sDOF_to_DOF, partition(sDOF_gids), partition(DOF_gids)
    ) do closed_DOFs, closed_owners, closed_coeffs,
        unclosed_DOFs, unclosed_coeffs,
        sDOF_to_DOF, sDOF_ids, DOF_ids

    rank     = part_id(sDOF_ids)
    l2o_s    = local_to_owner(sDOF_ids)
    l2g_dofs = local_to_global(DOF_ids)
    l2o_dofs = local_to_owner(DOF_ids)

    n_non_closeable = length(unclosed_DOFs)
    n_closeable     = length(sDOF_ids) - n_non_closeable

    resolved_ih_DOFs   = Vector{Vector{Int}}(undef, n_non_closeable)
    resolved_ih_owners = Vector{Vector{Int32}}(undef, n_non_closeable)
    resolved_ih_coeffs = Vector{Vector{Float64}}(undef, n_non_closeable)

    acc        = Dict{Int, Float64}()
    acc_owners = Dict{Int, Int32}()

    DOF_to_sDOF = find_inverse_index_map(sDOF_to_DOF, length(DOF_ids))

    for k in 1:n_non_closeable
      lid = n_closeable + k
      if l2o_s[lid] != rank
        resolved_ih_DOFs[k]   = Int[]
        resolved_ih_owners[k] = Int32[]
        resolved_ih_coeffs[k] = Float64[]
        continue
      end

      empty!(acc)
      empty!(acc_owners)
      unclosed_master_lids   = dataview(unclosed_DOFs, k)
      unclosed_master_coeffs = dataview(unclosed_coeffs, k)

      for (d_lid, c) in zip(unclosed_master_lids, unclosed_master_coeffs)
        @assert !iszero(d_lid) "Invalid master DOF 0 encountered in unclosed AMR constraint for slave DOF (lid=$lid)."

        slave_lid = DOF_to_sDOF[d_lid]
        if !iszero(slave_lid)
          # (I,F) slave -> substitute using closed row (which includes owner ranks!)
          sub_masters = dataview(closed_DOFs, slave_lid)
          sub_owners  = dataview(closed_owners, slave_lid)
          sub_coeffs  = dataview(closed_coeffs, slave_lid)
          for (gm, om, cm) in zip(sub_masters, sub_owners, sub_coeffs)
            acc[gm]        = get(acc, gm, 0.0) + c * cm
            acc_owners[gm] = om
          end
        else
          # True master -> local to this rank
          g              = l2g_dofs[d_lid]
          acc[g]         = get(acc, g, 0.0) + c
          acc_owners[g]  = l2o_dofs[d_lid]
        end
      end

      # Filter out near-zero entries
      row_dofs   = Int[]
      row_owners = Int32[]
      row_coeffs = Float64[]
      for (gm, cm) in acc
        if abs(cm) > tol
          push!(row_dofs, gm)
          push!(row_owners, acc_owners[gm])
          push!(row_coeffs, cm)
        end
      end

      # Deterministic sorting by master GID
      if !isempty(row_dofs)
        p = sortperm(row_dofs)
        permute!(row_dofs, p)
        permute!(row_owners, p)
        permute!(row_coeffs, p)
      end

      resolved_ih_DOFs[k]   = row_dofs
      resolved_ih_owners[k] = row_owners
      resolved_ih_coeffs[k] = row_coeffs
    end

    return resolved_ih_DOFs, resolved_ih_owners, resolved_ih_coeffs
  end |> tuple_of_arrays

  return resolved_sDOF_to_DOFs, resolved_sDOF_to_owners, resolved_sDOF_to_coeffs, closed_sDOF_to_owners
end

function consistent_constraints!(
  sDOF_gids::PRange, DOF_gids::PRange, sDOF_to_DOFs, sDOF_to_coeffs
)

  # Map to global dofs
  sDOF_to_owners = map(sDOF_to_DOFs, partition(DOF_gids)) do sDOF_to_DOFs, DOF_ids
    l2g = local_to_global(DOF_ids)
    l2o = local_to_owner(DOF_ids)
    data = sDOF_to_DOFs.data
    owners = zeros(eltype(l2o), length(data))
    for k in eachindex(data)
      iszero(data[k]) && continue
      owners[k] = l2o[data[k]]
      data[k] = l2g[data[k]]
    end
    return Table(owners, sDOF_to_DOFs.ptrs)
  end

  t1 = consistent!(PVector(map(jagged_array,sDOF_to_DOFs), partition(sDOF_gids)))
  t2 = consistent!(PVector(map(jagged_array,sDOF_to_owners), partition(sDOF_gids)))
  t3 = consistent!(PVector(map(jagged_array,sDOF_to_coeffs), partition(sDOF_gids)))
  wait(t1); wait(t2);

  # Map to local dofs, gather external DOFs
  new_DOFs = map(sDOF_to_DOFs, sDOF_to_owners, partition(DOF_gids), partition(sDOF_gids)) do sDOF_to_DOFs, sDOF_to_owners, DOF_ids, sDOF_ids
    rank = part_id(DOF_ids)
    n_DOF = length(DOF_ids)
    ptrs = sDOF_to_DOFs.ptrs
    data = sDOF_to_DOFs.data
    owners = sDOF_to_owners.data
    g2l = global_to_local(DOF_ids)
    new_DOFs = Dict{Int,Tuple{Int32,Int32}}()
    for (sdof,owner) in enumerate(local_to_owner(sDOF_ids))
      for k in ptrs[sdof]:ptrs[sdof+1]-1
        @assert !iszero(data[k]) && !iszero(owners[k])
        gid = data[k]
        lid = g2l[gid]
        if iszero(lid) # Remote DOF
          _dof_owner = owners[k]
          lid, dof_owner = get!(new_DOFs,gid,(n_DOF+1,_dof_owner))
          @assert isequal(dof_owner, _dof_owner) "$dof_owner != $_dof_owner"
          @assert !isequal(dof_owner, rank) "$dof_owner == $rank"
          @assert !isequal(owner, rank) "$owner == $rank"
          n_DOF += isequal(lid,n_DOF+1) # Only increment if new
        end
        data[k] = lid
      end
    end
    return new_DOFs
  end

  wait(t3)
  return new_DOFs
end

function consistent_constraints!(
  sDOF_gids::PRange, DOF_gids::PRange,
  closed_sDOF_to_DOFs, closed_sDOF_to_owners, closed_sDOF_to_coeffs,
  resolved_sDOF_to_DOFs, resolved_sDOF_to_owners, resolved_sDOF_to_coeffs
)

  # 1. Exchange row sizes across processors
  sDOF_to_nldofs = map(
    closed_sDOF_to_DOFs, resolved_sDOF_to_DOFs, partition(sDOF_gids)
  ) do closed_DOFs, resolved_DOFs, sDOF_ids
    n_local         = length(sDOF_ids)
    n_non_closeable = length(resolved_DOFs)
    n_closeable     = n_local - n_non_closeable
    nldofs          = zeros(Int32, n_local)
    rank            = part_id(sDOF_ids)
    l2o             = local_to_owner(sDOF_ids)

    for lid in 1:n_closeable
      nldofs[lid] = closed_DOFs.ptrs[lid+1] - closed_DOFs.ptrs[lid]
    end
    for k in 1:n_non_closeable
      lid = n_closeable + k
      if l2o[lid] == rank
        nldofs[lid] = length(resolved_DOFs[k])
      end
    end
    return nldofs
  end
  consistent!(PVector(sDOF_to_nldofs, partition(sDOF_gids))) |> wait

  # 2. Allocate unified tables and directly copy owned rows (both DOFs and owners)
  sDOF_to_DOFs, sDOF_to_owners, sDOF_to_coeffs = map(
    closed_sDOF_to_DOFs, closed_sDOF_to_owners, closed_sDOF_to_coeffs,
    resolved_sDOF_to_DOFs, resolved_sDOF_to_owners, resolved_sDOF_to_coeffs,
    sDOF_to_nldofs, partition(sDOF_gids)
  ) do closed_DOFs, closed_owners, closed_coeffs,
       resolved_DOFs, resolved_owners, resolved_coeffs,
       sDOF_to_nldofs, sDOF_ids

    rank            = part_id(sDOF_ids)
    l2o_s           = local_to_owner(sDOF_ids)
    n_local         = length(sDOF_ids)
    n_non_closeable = length(resolved_DOFs)
    n_closeable     = n_local - n_non_closeable

    ptrs = zeros(Int32, n_local + 1)
    ptrs[1] = 1
    for i in 1:n_local
      ptrs[i+1] = ptrs[i] + sDOF_to_nldofs[i]
    end
    ndata = ptrs[end] - 1

    data_DOFs   = zeros(eltype(closed_DOFs.data), ndata)
    data_owners = zeros(Int32, ndata)
    data_coeffs = zeros(eltype(closed_coeffs.data), ndata)

    # 2a. Fill closeable rows (1:n_closeable) on owners
    for lid in 1:n_closeable
      if l2o_s[lid] == rank
        src_range = closed_DOFs.ptrs[lid]:(closed_DOFs.ptrs[lid+1] - 1)
        dst_range = ptrs[lid]:(ptrs[lid+1] - 1)
        data_DOFs[dst_range]   .= closed_DOFs.data[src_range]
        data_owners[dst_range] .= closed_owners.data[src_range]
        data_coeffs[dst_range] .= closed_coeffs.data[src_range]
      end
    end

    # 2b. Fill (I,H) rows ((n_closeable+1):n_local) on owners
    for k in 1:n_non_closeable
      lid = n_closeable + k
      if l2o_s[lid] == rank
        dst_range = ptrs[lid]:(ptrs[lid+1] - 1)
        data_DOFs[dst_range]   .= resolved_DOFs[k]
        data_owners[dst_range] .= resolved_owners[k]
        data_coeffs[dst_range] .= resolved_coeffs[k]
      end
    end

    return Table(data_DOFs, ptrs), Table(data_owners, ptrs), Table(data_coeffs, ptrs)
  end |> tuple_of_arrays

  # 3. Synchronize constraints and master owners across processors
  t1 = consistent!(PVector(map(jagged_array, sDOF_to_DOFs), partition(sDOF_gids)))
  t2 = consistent!(PVector(map(jagged_array, sDOF_to_owners), partition(sDOF_gids)))
  t3 = consistent!(PVector(map(jagged_array, sDOF_to_coeffs), partition(sDOF_gids)))
  wait(t1); wait(t2)

  # 4. Map global DOFs to local DOFs and gather remote DOFs (new_DOFs)
  new_DOFs = map(
    sDOF_to_DOFs, sDOF_to_owners, partition(DOF_gids), partition(sDOF_gids)
  ) do sDOF_to_DOFs, sDOF_to_owners, DOF_ids, sDOF_ids
    rank     = part_id(DOF_ids)
    n_DOF    = length(DOF_ids)
    ptrs     = sDOF_to_DOFs.ptrs
    data     = sDOF_to_DOFs.data
    owners   = sDOF_to_owners.data
    g2l      = global_to_local(DOF_ids)
    new_DOFs = Dict{Int,Tuple{Int32,Int32}}()

    for (sdof, owner) in enumerate(local_to_owner(sDOF_ids))
      for k in ptrs[sdof]:(ptrs[sdof+1]-1)
        @assert !iszero(data[k]) && !iszero(owners[k])
        gid = data[k]
        lid = g2l[gid]
        if iszero(lid) # Remote DOF
          _dof_owner = owners[k]
          lid, dof_owner = get!(new_DOFs, gid, (n_DOF + 1, _dof_owner))
          @assert isequal(dof_owner, _dof_owner) "$dof_owner != $_dof_owner"
          @assert !isequal(dof_owner, rank) "$dof_owner == $rank"
          @assert !isequal(owner, rank) "$owner == $rank"
          n_DOF += isequal(lid, n_DOF + 1)
        end
        data[k] = lid
      end
    end
    return new_DOFs
  end

  wait(t3)
  return new_DOFs, sDOF_to_DOFs, sDOF_to_coeffs
end

# Reindexes the master DOF entries in sDOF_to_DOFs (currently holding extended local DOF
# indices after consistent_constraints!) to signed local mDOF indices (positive = mfdof,
# negative = mddof). Also expands mfdof_gids and mddof_gids to include any fictitious
# master DOFs that arrived from other processors, and produces mDOF_to_dof / sDOF_to_dof.
#
# offsets = cumsum((0, global_length(sDOF_gids), global_length(mfdof_gids), global_length(mddof_gids)))
# new_DOFs: per-part Dict{Int,Tuple{Int32,Int32}} mapping DOF_global_gid → (DOF_lid, owner),
#           built by consistent_constraints!.
function reindex_constraints!(
  sDOF_gids::PRange, mfdof_gids::PRange, mddof_gids::PRange,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
  sDOF_to_DOFs, new_DOFs, offsets, spaces
)
  new_n_fdofs, new_n_ddofs, new_mfdof_indices, new_mddof_indices, mDOF_to_dof, sDOF_to_dof = map(
    partition(mfdof_gids), partition(mddof_gids),
    sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
    sDOF_to_DOFs, new_DOFs, spaces
  ) do mfdof_ids, mddof_ids,
  sDOF_to_DOF, mfdof_to_DOF, mddof_to_DOF, DOF_to_mDOF, DOF_to_dof,
  sDOF_to_DOFs, new_DOFs, spaces

    n_DOFs   = length(DOF_to_mDOF)
    n_mfdofs = length(mfdof_to_DOF)
    n_mddofs = length(mddof_to_DOF)

    n_fdofs = num_free_dofs(spaces)
    n_ddofs = num_dirichlet_dofs(spaces)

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
    new_n_fdofs = n_fdofs + n_new_mfdofs
    new_n_ddofs = n_ddofs + n_new_mddofs

    data = sDOF_to_DOFs.data
    for k in eachindex(data)
      DOF = data[k]
      if DOF <= n_DOFs
        mDOF = DOF_to_mDOF[DOF]
        if mDOF == 0
          @error "Entry k=$k in sDOF_to_DOFs has DOF=$DOF which is a SLAVE DOF (not a master)! Slave chain across ranks was not closed."
        end
      end
    end

    # Reindex sDOF_to_DOFs.data in-place: local DOF indices → signed local mdof indices
    data = sDOF_to_DOFs.data
    for k in eachindex(data)
      DOF = data[k]
      if DOF <= n_DOFs
        mDOF = DOF_to_mDOF[DOF]
        data[k] = (mDOF <= n_mfdofs) ? mDOF : -(mDOF - n_mfdofs)
      else  # fictitious DOF introduced by consistent_constraints!
        data[k] = DOF_lid_to_signed_mDOF[DOF]
      end
    end

    # mDOF_to_dof layout: [orig mfdofs | new fictitious mfdofs (0) | orig mddofs | new fictitious mddofs (0)]
    mDOF_to_dof = zeros(Int32, n_mfdofs + n_new_mfdofs + n_mddofs + n_new_mddofs)
    for (mfdof, DOF) in enumerate(mfdof_to_DOF)
      mDOF_to_dof[mfdof] = DOF_to_dof[DOF]
    end
    mDOF_to_dof[(n_mfdofs+1):(n_mfdofs+n_new_mfdofs)] .= Int32.(n_fdofs .+ (1:n_new_mfdofs)) # new fictitious fdofs
    mddof_offset = n_mfdofs + n_new_mfdofs
    for (mddof, DOF) in enumerate(mddof_to_DOF)
      mDOF_to_dof[mddof_offset+mddof] = DOF_to_dof[DOF]
    end
    mDOF_to_dof[(mddof_offset+n_mddofs+1):end] .= Int32.(-n_ddofs .- (1:n_new_mddofs)) # new fictitious ddofs

    sDOF_to_dof = DOF_to_dof[sDOF_to_DOF]

    new_mfdof_ids = expand_gids(mfdof_ids, new_mfdof)
    new_mddof_ids = expand_gids(mddof_ids, new_mddof)
    return new_n_fdofs, new_n_ddofs, new_mfdof_ids, new_mddof_ids, mDOF_to_dof, sDOF_to_dof
  end |> tuple_of_arrays

  new_mfdof_gids = PRange(new_mfdof_indices)
  new_mddof_gids = PRange(new_mddof_indices)
  return new_n_fdofs, new_n_ddofs, new_mfdof_gids, new_mddof_gids, mDOF_to_dof, sDOF_to_dof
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

# Returns `table` with the data and ptrs eltypes of `ref`
function _convert_table(ref::Table{T,Vd,Vp}, table::Table) where {T,Vd,Vp}
  Table(convert(Vd, table.data), convert(Vp, table.ptrs))
end

function reindex_table(table::Table, p::AbstractVector)
  ptrs = table.ptrs
  data = table.data
  n_rows = length(p)
  new_ptrs = similar(ptrs, eltype(ptrs), n_rows + 1)
  new_ptrs[1] = 1
  @inbounds for (i, id) in enumerate(p)
    new_ptrs[i+1] = ptrs[id+1] - ptrs[id]
  end
  Arrays.length_to_ptrs!(new_ptrs)
  ndata = new_ptrs[end] - 1
  new_data = similar(data, eltype(data), ndata)
  @inbounds for (i, id) in enumerate(p)
    n = ptrs[id+1] - ptrs[id]
    p1 = new_ptrs[i] - 1
    p2 = ptrs[id] - 1
    for j in 1:n
      new_data[p1+j] = data[p2+j]
    end
  end
  return Table(new_data, new_ptrs)
end

function reindex_tables(p::AbstractVector, sDOF_to_DOFs::Table, sDOF_to_coeffs::Table)
  dof_ptrs = sDOF_to_DOFs.ptrs
  coeff_ptrs = sDOF_to_coeffs.ptrs
  n_rows = length(p)
  new_ptrs = similar(dof_ptrs, eltype(dof_ptrs), n_rows + 1)
  new_ptrs[1] = 1
  @inbounds for (i, id) in enumerate(p)
    new_ptrs[i+1] = dof_ptrs[id+1] - dof_ptrs[id]
  end
  Arrays.length_to_ptrs!(new_ptrs)
  ndata = new_ptrs[end] - 1
  new_dofs_data = similar(sDOF_to_DOFs.data, eltype(sDOF_to_DOFs.data), ndata)
  new_coeffs_data = similar(sDOF_to_coeffs.data, eltype(sDOF_to_coeffs.data), ndata)
  @inbounds for (i, id) in enumerate(p)
    n = dof_ptrs[id+1] - dof_ptrs[id]
    p_dst = new_ptrs[i] - 1
    p_dof = dof_ptrs[id] - 1
    p_coeff = coeff_ptrs[id] - 1
    for j in 1:n
      new_dofs_data[p_dst+j] = sDOF_to_DOFs.data[p_dof+j]
      new_coeffs_data[p_dst+j] = sDOF_to_coeffs.data[p_coeff+j]
    end
  end
  return Table(new_dofs_data, new_ptrs), Table(new_coeffs_data, copy(new_ptrs))
end

function permute_constraints!(
  sDOF_to_DOF, _sDOF_to_dof, DOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs
)
  map(sDOF_to_DOF, _sDOF_to_dof, DOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs) do sDOF_to_DOF, _sDOF_to_dof, DOF_to_dof, sDOF_to_DOFs, sDOF_to_coeffs
    sDOF_to_DOF == _sDOF_to_dof && return sDOF_to_DOFs, sDOF_to_coeffs
    sDOF_to_dof = DOF_to_dof[sDOF_to_DOF]
    p = indexin(sDOF_to_dof, _sDOF_to_dof)
    sDOF_to_DOFs, sDOF_to_coeffs = reindex_tables(p, sDOF_to_DOFs, sDOF_to_coeffs)
    return sDOF_to_DOFs, sDOF_to_coeffs
  end |> tuple_of_arrays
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
