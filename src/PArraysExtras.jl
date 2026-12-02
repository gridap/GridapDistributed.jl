
"""
    permuted_variable_partition(n_own,gids,owners; n_global, start)

Create indices which are a permuted version of a variable_partition.
The advantage of this w.r.t. the `LocalIndices` type, is that we can compute 
dof owners with minimal communications, since we only need the size of the blocks.

NOTE: This is the type for our FESpace dof_ids.
"""
function permuted_variable_partition(
  n_own::AbstractArray{<:Integer},
  gids::AbstractArray{<:AbstractArray{<:Integer}},
  owners::AbstractArray{<:AbstractArray{<:Integer}};
  n_global=reduction(+,n_own,destination=:all,init=zero(eltype(n_own))),
  start=scan(+,n_own,type=:exclusive,init=one(eltype(n_own)))
)
  ranks = linear_indices(n_own)
  np = length(ranks)
  map(ranks,n_own,n_global,start,gids,owners) do rank,n_own,n_global,start,gids,owners
    n_local = length(gids)
    n_ghost = n_local - n_own
    perm = fill(zero(Int32),n_local)
    ghost_gids = fill(zero(Int),n_ghost)
    ghost_owners = fill(zero(Int32),n_ghost)

    n_ghost = 0
    for (lid,(gid,owner)) in enumerate(zip(gids,owners))
      if owner == rank
        perm[lid] = gid-start+1
      else
        n_ghost += 1
        ghost_gids[n_ghost] = gid
        ghost_owners[n_ghost] = owner
        perm[lid] = n_own + n_ghost
      end
    end
    @assert n_ghost == n_local - n_own

    ghost = GhostIndices(n_global,ghost_gids,ghost_owners)
    dof_ids = PartitionedArrays.LocalIndicesWithVariableBlockSize(
      CartesianIndex((rank,)),(np,),(n_global,),((1:n_own).+(start-1),),ghost
    )
    permute_indices(dof_ids,perm)
  end
end

"""
    unpermute(indices::AbstractLocalIndices)

Given local indices, reorders them to (locally) have own indices first, 
followed by ghost indices.
"""
function unpermute(indices::AbstractLocalIndices) 
  @notimplemented
end

unpermute(indices::PermutedLocalIndices) = unpermute(indices.indices)
unpermute(indices::PartitionedArrays.LocalIndicesInBlockPartition) = indices
unpermute(indices::OwnAndGhostIndices) = indices

function unpermute(indices::LocalIndices)
  nglobal = global_length(indices)
  rank = part_id(indices)
  own = OwnIndices(nglobal,rank,own_to_global(indices))
  ghost = GhostIndices(nglobal,ghost_to_global(indices),ghost_to_owner(indices))
  OwnAndGhostIndices(own,ghost)
end

"""
    locally_repartition(v::PVector,new_indices)

Map the values of a PVector to a new partitioning of the indices.

Similar to `PartitionedArrays.repartition`, but without any communications. Instead, 
it is assumed that the local-to-local mapping can be done locally.
"""
function locally_repartition(v::PVector,new_indices)
  w = similar(v,PRange(new_indices))
  locally_repartition!(w,v)
end

function locally_repartition!(w::PVector,v::PVector)
  # Fill own values
  map(copy!,own_values(w),own_values(v))

  # Fill ghost values
  new_indices = partition(axes(w,1))
  old_indices = partition(axes(v,1))
  map(partition(w),partition(v),new_indices,old_indices) do w,v,new_ids,old_ids
    old_gid_to_lid = global_to_local(old_ids)
    for (lid,gid) in zip(ghost_to_local(new_ids),ghost_to_global(new_ids))
      old_lid = old_gid_to_lid[gid]
      w[lid] = v[old_lid]
    end
  end

  return w
end


"""
    filter_and_replace_ghost(indices,gids)

Replace ghost ids in `indices` with the ghost ids within `gids`.

NOTE: The issue is that `replace_ghost` does not check if all gids are ghosts or whether
they are repeated. It also shifts ownership of the ghosts. Its all quite messy and not what we
would need. TODO: Make me better.
"""
function filter_and_replace_ghost(indices,gids)
  owners = find_owner(indices,gids)
  new_indices = map(indices,gids,owners) do indices, gids, owners
    ghost_gids, ghost_owners = _filter_ghost(indices,gids,owners)
    replace_ghost(indices, ghost_gids, ghost_owners)
  end
  return new_indices
end

# Block variant: union a slice of distributed gid arrays (e.g. I[i,:] or J[:,j])
# before calling the standard filter_and_replace_ghost.
function filter_and_replace_ghost(gids_block::Vector{<:AbstractArray}, ids)
  union_gids = map(to_parray_of_arrays(gids_block)) do chunks
    vcat(chunks...)
  end
  filter_and_replace_ghost(map(unpermute,ids), union_gids)
end

# Same as PartitionedArrays.filter_ghost, but we do not exclude ghost indices that 
# belong to `indices`. This could eventually be a flag in the original function.
function _filter_ghost(indices,gids,owners)
  ghosts = Set{Int}()
  part_owner = part_id(indices)

  n_ghost = 0
  for (gid,owner) in zip(gids,owners)
    if gid < 1
      continue
    end
    if (owner != part_owner) && !(gid in ghosts)
      n_ghost += 1
      push!(ghosts,gid)
    end
  end

  new_ghost_to_global = zeros(Int,n_ghost)
  new_ghost_to_owner = zeros(Int32,n_ghost)

  empty!(ghosts)
  n_ghost = 0
  for (gid,owner) in zip(gids,owners)
    if gid < 1
      continue
    end
    if (owner != part_owner) && !(gid in ghosts)
      n_ghost += 1
      new_ghost_to_global[n_ghost] = gid
      new_ghost_to_owner[n_ghost] = owner
      push!(ghosts,gid)
    end
  end

  return new_ghost_to_global, new_ghost_to_owner
end

# function PArrays.remove_ghost(indices::PermutedLocalIndices)
#   n_global = global_length(indices) 
#   own = OwnIndices(n_global,part_id(indices),own_to_global(indices))
#   ghost = GhostIndices(n_global,Int[],Int32[])
#   OwnAndGhostIndices(own,ghost)
# end

function PArrays.remove_ghost(indices::PermutedLocalIndices)
  @check indices.perm[own_to_local(indices)] == 1:own_length(indices)
  return remove_ghost(unpermute(indices))
end

# This function computes a mapping among the local identifiers of a and b
# for which the corresponding global identifiers are both in a and b. 
# Note that the haskey check is necessary because in the general case 
# there might be gids in b which are not present in a
function local_to_local_map(a::AbstractLocalIndices,b::AbstractLocalIndices)
  a_lid_to_b_lid = fill(zero(Int32),local_length(a))

  b_local_to_global  = local_to_global(b)
  a_global_to_local  = global_to_local(a)
  for b_lid in 1:local_length(b)
    gid = b_local_to_global[b_lid]
    a_lid = a_global_to_local[gid]
    if !iszero(a_lid)
      a_lid_to_b_lid[a_lid] = b_lid
    end  
  end
  a_lid_to_b_lid
end

# SubSparseMatrix extensions

function SparseArrays.findnz(A::PartitionedArrays.SubSparseMatrix)
  I,J,V = findnz(A.parent)
  rowmap, colmap = A.inv_indices
  for k in eachindex(I)
    I[k] = rowmap[I[k]]
    J[k] = colmap[J[k]]
  end
  mask = map((i,j) -> (i > 0 && j > 0), I, J)
  return I[mask], J[mask], V[mask]
end

# Consistent sparse matrices, for non-split (CSC/CSR) local matrices
#
# PartitionedArrays implements `consistent(A::PSparseMatrix,rows_co;reuse)` and
# `consistent!(B,A,cache)` only for split-format local matrices. These methods add the
# non-split case, and are meant to be moved to PartitionedArrays. There, `FakeTask() do` becomes
# `@fake_async` (the macro does not work outside PartitionedArrays: it is not hygienic).

function PArrays.psparse_consistent_impl(
  A,
  ::Type{<:AbstractSparseMatrix},
  rows_co;
  reuse=Val(false)
)
  function setup_snd(A,parts_snd,lids_snd,rows_fa,rows_co,cols_fa)
    # For each own row, the parts that have it as a ghost
    local_to_own_row_co = local_to_own(rows_co)
    own_to_ps_ptrs = zeros(Int32,own_length(rows_co)+1)
    for lids in lids_snd
      for li in lids
        own_to_ps_ptrs[local_to_own_row_co[li]+1] += 1
      end
    end
    PArrays.length_to_ptrs!(own_to_ps_ptrs)
    own_to_ps_data = zeros(Int32,own_to_ps_ptrs[end]-1)
    for (p,lids) in enumerate(lids_snd)
      for li in lids
        o = local_to_own_row_co[li]
        own_to_ps_data[own_to_ps_ptrs[o]] = p
        own_to_ps_ptrs[o] += 1
      end
    end
    PArrays.rewind_ptrs!(own_to_ps_ptrs)
    own_to_ps = JaggedArray(own_to_ps_data,own_to_ps_ptrs)
    # Send the own rows of A. Its ghost rows are ignored (A is assembled).
    local_to_own_row = local_to_own(rows_fa)
    local_to_global_row = local_to_global(rows_fa)
    local_to_global_col = local_to_global(cols_fa)
    ptrs = zeros(Int32,length(parts_snd)+1)
    for (i,j,v) in nziterator(A)
      o = local_to_own_row[i]
      o == 0 && continue
      for p in own_to_ps[o]
        ptrs[p+1] += 1
      end
    end
    PArrays.length_to_ptrs!(ptrs)
    ndata = ptrs[end]-1
    I_snd = JaggedArray(zeros(Int,ndata),ptrs)
    J_snd = JaggedArray(zeros(Int,ndata),ptrs)
    V_snd = JaggedArray(zeros(eltype(A),ndata),ptrs)
    k_snd = JaggedArray(zeros(Int32,ndata),ptrs)
    for (k,(i,j,v)) in enumerate(nziterator(A))
      o = local_to_own_row[i]
      o == 0 && continue
      for p in own_to_ps[o]
        q = ptrs[p]
        I_snd.data[q] = local_to_global_row[i]
        J_snd.data[q] = local_to_global_col[j]
        V_snd.data[q] = v
        k_snd.data[q] = k
        ptrs[p] += 1
      end
    end
    PArrays.rewind_ptrs!(ptrs)
    (;parts_snd,I_snd,J_snd,V_snd,k_snd)
  end
  function finalize(A,cache_snd,parts_rcv,I_rcv,J_rcv,V_rcv,rows_fa,rows_co,cols_co)
    # Coo triplets of B: the nonzeros of A, then the received ones.
    # The ghost rows of A get row id 0, and are skipped by sparse_matrix.
    # The local col ids of A are still valid in cols_co, since union_ghost
    # only appends new ghosts.
    local_to_own_row = local_to_own(rows_fa)
    own_to_local_row = own_to_local(rows_co)
    I_A = zeros(Int,nnz(A))
    J_A = zeros(Int,nnz(A))
    for (k,(i,j,v)) in enumerate(nziterator(A))
      o = local_to_own_row[i]
      I_A[k] = o == 0 ? 0 : own_to_local_row[o]
      J_A[k] = j
    end
    map_global_to_local!(I_rcv.data,rows_co)
    map_global_to_local!(J_rcv.data,cols_co)
    I = vcat(I_A,I_rcv.data)
    J = vcat(J_A,J_rcv.data)
    V = vcat(nonzeros(A),V_rcv.data)
    m = local_length(rows_co)
    n = local_length(cols_co)
    values, K = sparse_matrix(typeof(A),I,J,V,m,n;reuse=true)
    K_own = K[1:nnz(A)]
    K_rcv = K[(nnz(A)+1):end]
    parts_snd = cache_snd.parts_snd
    k_snd = cache_snd.k_snd
    V_snd = cache_snd.V_snd
    cache = (;parts_snd,parts_rcv,k_snd,V_snd,V_rcv,K_own,K_rcv)
    values, cache
  end
  @assert PArrays.matching_own_indices(axes(A,1),PRange(rows_co))
  rows_fa = partition(axes(A,1))
  cols_fa = partition(axes(A,2))
  # snd and rcv are swapped on purpose
  parts_rcv, parts_snd = assembly_neighbors(rows_co)
  _, lids_snd = assembly_local_indices(rows_co)
  cache_snd = map(setup_snd,partition(A),parts_snd,lids_snd,rows_fa,rows_co,cols_fa)
  I_snd = map(i->i.I_snd,cache_snd)
  J_snd = map(i->i.J_snd,cache_snd)
  V_snd = map(i->i.V_snd,cache_snd)
  graph = ExchangeGraph(parts_snd,parts_rcv)
  t_I = exchange(I_snd,graph)
  t_J = exchange(J_snd,graph)
  t_V = exchange(V_snd,graph)
  PArrays.FakeTask() do
    I_rcv = fetch(t_I)
    J_rcv = fetch(t_J)
    V_rcv = fetch(t_V)
    J_rcv_data = map(x->x.data,J_rcv)
    J_rcv_owner = find_owner(cols_fa,J_rcv_data)
    cols_co = map(union_ghost,cols_fa,J_rcv_data,J_rcv_owner)
    values, cache = map(
      finalize,partition(A),cache_snd,parts_rcv,I_rcv,J_rcv,V_rcv,rows_fa,rows_co,cols_co
    ) |> tuple_of_arrays
    B = PSparseMatrix(values,rows_co,cols_co,A.assembled)
    if PArrays.val_parameter(reuse) == false
      B
    else
      B, cache
    end
  end
end

function PArrays.psparse_consistent_impl!(B,A,::Type{<:AbstractSparseMatrix},cache)
  function setup_snd(A,cache)
    msg = "consistent!(B,A,cache) needs B,cache = consistent(A0,rows;reuse=true)|>fetch, with A0 of the same sparsity pattern as A"
    @assert nnz(A) == length(cache.K_own) msg
    A_nonzeros = nonzeros(A)
    V_snd_data = cache.V_snd.data
    for (p,k) in enumerate(cache.k_snd.data)
      V_snd_data[p] = A_nonzeros[k]
    end
  end
  function setup_own(B,A,cache)
    sparse_matrix!(B,nonzeros(A),cache.K_own)
  end
  function setup_rcv(B,cache)
    sparse_matrix!(B,cache.V_rcv.data,cache.K_rcv;reset=false)
  end
  foreach(setup_snd,partition(A),cache)
  parts_snd = map(i->i.parts_snd,cache)
  parts_rcv = map(i->i.parts_rcv,cache)
  V_snd = map(i->i.V_snd,cache)
  V_rcv = map(i->i.V_rcv,cache)
  graph = ExchangeGraph(parts_snd,parts_rcv)
  t = exchange!(V_rcv,V_snd,graph)
  foreach(setup_own,partition(B),partition(A),cache) # Overlaps with the communication
  PArrays.FakeTask() do
    wait(t)
    foreach(setup_rcv,partition(B),cache)
    B
  end
end

# Split format -> sparse matrix conversion
#
# PartitionedArrays stores local matrices in split format (`AbstractSplitMatrix`: own/ghost
# blocks, plus row/col permutations to the local numbering). Without these methods, converting
# one to a sparse matrix falls back to the generic (dense, O(m*n)) `AbstractMatrix` methods.
# These build the local sparse matrix (local numbering, all four blocks) in O(nnz). They are
# meant to be moved to PartitionedArrays.

function Base.convert(
  ::Type{SparseMatrixCSC{Tv,Ti}},a::PArrays.AbstractSplitMatrix) where {Tv,Ti}
  I,J,V = _split_matrix_to_coo(a,Tv,Ti)
  m,n = size(a)
  PArrays.compresscoo(SparseMatrixCSC{Tv,Ti},I,J,V,m,n)
end

function Base.convert(
  ::Type{SparseMatrixCSR{Bi,Tv,Ti}},a::PArrays.AbstractSplitMatrix) where {Bi,Tv,Ti}
  I,J,V = _split_matrix_to_coo(a,Tv,Ti)
  m,n = size(a)
  PArrays.compresscoo(SparseMatrixCSR{Bi,Tv,Ti},I,J,V,m,n)
end

# COO triplets of the local matrix, in local numbering.
function _split_matrix_to_coo(a::PArrays.AbstractSplitMatrix,::Type{Tv},::Type{Ti}) where {Tv,Ti}
  blocks = a.blocks
  n_own_rows, n_own_cols = size(blocks.own_own)
  # `row_permutation[lid]` is the (own, then ghost) block id of local id `lid`: invert it.
  block_to_local_row = invperm(a.row_permutation)
  block_to_local_col = invperm(a.col_permutation)
  n_nz = nnz(blocks.own_own) + nnz(blocks.own_ghost) + nnz(blocks.ghost_own) + nnz(blocks.ghost_ghost)
  I = Vector{Ti}(undef,n_nz)
  J = Vector{Ti}(undef,n_nz)
  V = Vector{Tv}(undef,n_nz)
  k = 0
  k = _split_block_to_coo!(I,J,V,k,blocks.own_own,block_to_local_row,block_to_local_col,0,0)
  k = _split_block_to_coo!(I,J,V,k,blocks.own_ghost,block_to_local_row,block_to_local_col,0,n_own_cols)
  k = _split_block_to_coo!(I,J,V,k,blocks.ghost_own,block_to_local_row,block_to_local_col,n_own_rows,0)
  k = _split_block_to_coo!(I,J,V,k,blocks.ghost_ghost,block_to_local_row,block_to_local_col,n_own_rows,n_own_cols)
  @assert k == n_nz
  return I, J, V
end

function _split_block_to_coo!(I,J,V,k,block,block_to_local_row,block_to_local_col,row_offset,col_offset)
  for (i,j,v) in PArrays.nziterator(block)
    k += 1
    I[k] = block_to_local_row[i+row_offset]
    J[k] = block_to_local_col[j+col_offset]
    V[k] = v
  end
  return k
end

# Async tasks

const empty_async_task = PartitionedArrays.FakeTask(() -> nothing)

Base.copy(a::MPIArray) = map(copy, a)

# Linear algebra

# NOTE: `LinearAlgebra.axpy!(::Number,::PVector,::PVector)` comes from PartitionedArrays
# (>= 0.5.8). It only updates the own values of `y`, i.e. ghost values are NOT made consistent.


function Algebra.axpy_entries!(
  α::Number, A::PSparseMatrix, B::PSparseMatrix;
  check::Bool=true
)
# We should definitely check here that the index partitions are the same. 
# However: Because the different matrices are assembled separately, the objects are not the 
# same (i.e can't use ===). Checking the index partitions would then be costly...
  @assert reduce(&,map(PArrays.matching_local_indices,partition(axes(A,1)),partition(axes(B,1))))
  @assert reduce(&,map(PArrays.matching_local_indices,partition(axes(A,2)),partition(axes(B,2))))
  foreach(partition(A),partition(B)) do A, B
    Algebra.axpy_entries!(α,A,B;check)
  end
  return B
end


# Array of PArrays -> PArray of Arrays 
# TODO: I think this is now implemented in PartitionedArrays.jl (check)
function to_parray_of_arrays(a::AbstractArray{<:MPIArray})
  indices = linear_indices(first(a))
  map(indices) do i
    map(a) do aj
      PartitionedArrays.getany(aj)
    end
  end
end

function to_parray_of_arrays(a::AbstractArray{<:DebugArray})
  indices = linear_indices(first(a))
  map(indices) do i
    map(a) do aj
      aj.items[i]
    end
  end
end

# To local/to global for blocks 

function to_local_indices!(I,ids::PRange;kwargs...)
  foreach(to_local!,I,partition(ids))
  return I
end

function to_global_indices!(I,ids::PRange;kwargs...)
  foreach(to_global!,I,partition(ids))
  return I
end

# This type is required because MPIArray from PArrays 
# cannot be instantiated with a NULL communicator
struct MPIVoidVector{T} <: AbstractVector{T}
  comm::MPI.Comm
  function MPIVoidVector(::Type{T}) where {T}
    new{T}(MPI.COMM_NULL)
  end
end

Base.size(a::MPIVoidVector) = (0,)
Base.IndexStyle(::Type{<:MPIVoidVector}) = IndexLinear()
function Base.getindex(a::MPIVoidVector,i::Int)
  error("Indexing of MPIVoidVector not possible.")
end
function Base.setindex!(a::MPIVoidVector,v,i::Int)
  error("Indexing of MPIVoidVector not possible.")
end
function Base.show(io::IO,k::MIME"text/plain",data::MPIVoidVector)
  println(io,"MPIVoidVector")
end

# Communication extras, subpartitioning extras

function num_parts(comm::MPI.Comm)
  if comm != MPI.COMM_NULL
    nparts = MPI.Comm_size(comm)
  else
    nparts = -1
  end
  nparts
end
@inline num_parts(comm::MPIArray) = num_parts(comm.comm)
@inline num_parts(comm::DebugArray) = length(comm.items)
@inline num_parts(comm::MPIVoidVector) = num_parts(comm.comm)

function get_part_id(comm::MPI.Comm)
  if comm != MPI.COMM_NULL
    id = MPI.Comm_rank(comm)+1
  else
    id = -1
  end
  id
end
@inline get_part_id(comm::MPIArray) = get_part_id(comm.comm)
@inline get_part_id(comm::MPIVoidVector) = get_part_id(comm.comm)

"""
    i_am_in(comm) -> Bool

Return `true` if the current MPI rank belongs to the (sub-)communicator `comm`.
In `DebugArray` mode always returns `true`.

Use this to guard code that should only run on a subset of ranks:

```julia
coarse_ranks = generate_subparts(ranks, 2)
if i_am_in(coarse_ranks)
  # only executed on ranks 1–2
end
```
"""
function i_am_in(comm::MPI.Comm)
  get_part_id(comm) >=0
end
@inline i_am_in(comm::MPIArray) = i_am_in(comm.comm)
@inline i_am_in(comm::MPIVoidVector) = i_am_in(comm.comm)
@inline i_am_in(comm::DebugArray) = true

function change_parts(x::Union{MPIArray,DebugArray,Nothing,MPIVoidVector}, new_parts; default=nothing)
  x_new = map(new_parts) do p
    if isa(x,MPIArray)
      PartitionedArrays.getany(x)
    elseif isa(x,DebugArray) && (p <= length(x.items))
      x.items[p]
    else
      default
    end
  end
  return x_new
end

# Apply `f` to `x` (unless `x` is `nothing`, i.e. this rank had no data) before changing parts.
change_parts(f::Function, x, new_parts; kwargs...) = change_parts(f(x), new_parts; kwargs...)
change_parts(f::Function, x::Nothing, new_parts; kwargs...) = change_parts(nothing, new_parts; kwargs...)

"""
    generate_subparts(parts, new_comm_size) -> AbstractArray

Return a new distributed array of rank indices with `new_comm_size` entries,
formed from the first `new_comm_size` ranks of `parts`. Ranks outside the new
sub-communicator receive an `MPIVoidVector` (a null communicator placeholder).

Use [`i_am_in`](@ref) to check whether the current rank belongs to the returned
sub-communicator before executing sub-communicator-specific code.
"""
function generate_subparts(parts::MPIArray,new_comm_size)
  root_comm = parts.comm
  root_size = MPI.Comm_size(root_comm)
  rank = MPI.Comm_rank(root_comm)

  @static if isdefined(MPI,:MPI_UNDEFINED)
    mpi_undefined = MPI.MPI_UNDEFINED[]
  else
    mpi_undefined = MPI.API.MPI_UNDEFINED[]
  end
  
  if root_size == new_comm_size
    return parts
  else
    if rank < new_comm_size
      comm = MPI.Comm_split(root_comm,0,0)
      return distribute_with_mpi(LinearIndices((new_comm_size,));comm=comm,duplicate_comm=false)
    else
      comm = MPI.Comm_split(root_comm,mpi_undefined,mpi_undefined)
      return MPIVoidVector(eltype(parts))
    end
  end
end

function generate_subparts(parts::DebugArray,new_comm_size)
  DebugArray(LinearIndices((new_comm_size,)))
end

# TODO: This comes from master! Still needed? Probably not. 
# This is copied from PArrays v0.5, which is not yet supported. It is necessary to get 
# more than one layers of ghosts.

function _uniform_partition(rank,np,n,args...)
  @assert prod(np) == length(rank)
  indices = map(rank) do rank
    _block_with_constant_size(rank,np,n,args...)
  end
  if length(args) == 0
    map(indices) do indices
      cache = assembly_cache(indices)
      copy!(cache,empty_assembly_cache())
    end
  else
    assembly_neighbors(indices;symmetric=true)
  end
  indices
end

function _block_with_constant_size(rank,np,n,ghost,periodic=map(i->false,ghost))
  N = length(n)
  p = CartesianIndices(np)[rank]
  own_ranges = map(_local_range,Tuple(p),np,n)
  local_ranges = map(_local_range,Tuple(p),np,n,ghost,periodic)
  owners = map(Tuple(p), np, n, local_ranges) do p, np, n, lr
    myowners = zeros(Int32,length(lr))
    i = 1
    for p in Iterators.cycle(1:np)
      plr = _local_range(p, np, n)
      while mod(lr[i]-1, n)+1 in plr
        myowners[i] = p
        (i += 1) > length(myowners) && return myowners
      end
    end
  end
  n_local = prod(map(length, local_ranges))
  n_own = prod(map(length, own_ranges))
  n_ghost = n_local - n_own

  ghost_to_global = zeros(Int,n_ghost)
  ghost_to_owner = zeros(Int32,n_ghost)
  perm = zeros(Int32,n_local)
  i_ghost = 0
  i_own = 0

  cis = CartesianIndices(map(length,local_ranges))
  lis = CircularArray(LinearIndices(n))
  local_cis = CartesianIndices(local_ranges)
  owner_lis = LinearIndices(np)
  for (i,ci) in enumerate(cis)
    flags = map(Tuple(ci), own_ranges, local_ranges) do i, or, lr
      i in (or .- first(lr) .+ 1)
    end
    if !all(flags)
      i_ghost += 1
      ghost_to_global[i_ghost] = lis[local_cis[i]]
      o = map(getindex,owners,Tuple(ci))
      o_ci = CartesianIndex(o)
      ghost_to_owner[i_ghost] = owner_lis[o_ci]
      perm[i] = i_ghost + n_own
    else
      i_own += 1
      perm[i] = i_own
    end
  end
  ghostids = GhostIndices(prod(n),ghost_to_global,ghost_to_owner)
  ids = PartitionedArrays.LocalIndicesWithConstantBlockSize(p,np,n,ghostids)
  PartitionedArrays.PermutedLocalIndices(ids,perm)
end

function _local_range(p,np,n,ghost=false,periodic=false)
  l, rem = divrem(n, np)
  offset = l * (p-1)
  if rem >= (np-p+1)
    l += 1
    offset += p - (np-rem) - 1
  end
  start = 1+offset-ghost
  stop = l+offset+ghost

  periodic && return start:stop
  return max(1, start):min(n,stop)
end
