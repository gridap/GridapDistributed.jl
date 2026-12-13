module ConstraintsTests

using Gridap
using Gridap.Arrays: Table, dataview
using Gridap.Geometry: get_node_coordinates
using GridapDistributed
using GridapDistributed: generate_distributed_constraints, close_distributed_constraints
using PartitionedArrays
using Test

# Local DOF index of the node at (x,y), or nothing if not in this part's local index.
function dof_at(sp, x, y; tol=1e-10)
  for (i, c) in enumerate(get_node_coordinates(get_triangulation(sp)))
    abs(c[1]-x) < tol && abs(c[2]-y) < tol && return i
  end
  return nothing
end

# For the slave at (sx,sy), return sorted [(master_local_dof, coeff)] pairs.
# master_local_dof = mDOF_to_dof[m] for an mfdof entry m > 0;
# entries with mDOF_to_dof = 0 are fictitious (master not in this part's local index).
function slave_data(sp, sdof_vec, smdofs, scoeffs, mdof_to_dof, sx, sy)
  ld  = dof_at(sp, sx, sy)
  ld  === nothing && return nothing
  idx = findfirst(==(Int32(ld)), sdof_vec)
  idx === nothing && return nothing
  mdofs = [m > 0 ? Int(mdof_to_dof[m]) : error("unexpected mddof") for m in dataview(smdofs, idx)]
  return sort!(collect(zip(mdofs, dataview(scoeffs, idx))))
end

# 4×2 Cartesian mesh on [0,1]². No Dirichlet BCs.
#
# Node layout:
#   y=1:  (0,1)   (¼,1)  (½,1)  (¾,1)  (1,1)
#   y=½:  (0,½)   (¼,½)  (½,½)  (¾,½)  (1,½)
#   y=0:  (0,0)   (¼,0)  (½,0)  (¾,0)  (1,0)
#
# Three constraints, with offsets 2, 0 and -1:
#   S1: (¼,½) = 0.5·(¼,0) + 0.5·(¼,1)
#   S2: (¾,0) = 1.0·(½,0)
#   S3: (¾,½) = 0.5·(½,½) + 0.5·(1,½)
#
# Parts that have a slave as ghost may not have its masters: they are then fictitious.
function test_mesh_constraints(distribute, parts)
  ranks = distribute(LinearIndices((prod(parts),)))
  model = CartesianDiscreteModel(ranks, parts, (0,1,0,1), (4,2))
  V     = FESpace(model, ReferenceFE(lagrangian, Float64, 1))
  cell_gids = GridapDistributed.get_cell_gids(model)
  spaces    = local_views(V)
  dof_ids   = partition(get_free_dof_ids(V))

  owned_constraints = Dict(
    (0.25, 0.5) => ([(0.25, 0.0), (0.25, 1.0)], [0.5, 0.5],  2.0), # S1
    (0.75, 0.0) => ([(0.50, 0.0)],              [1.0],       0.0), # S2
    (0.75, 0.5) => ([(0.50, 0.5), (1.00, 0.5)], [0.5, 0.5], -1.0), # S3
  )

  # Owned rows are filled in, ghost rows are allocated with zeros
  sDOF_to_dof_in, sDOF_to_DOFs, sDOF_to_coeffs_in, sDOF_to_offsets_in = map(spaces, dof_ids) do sp, ids
    l2own = local_to_own(ids)
    entries = Tuple{Int32, Vector{Int32}, Vector{Float64}, Float64}[]
    for ((sx, sy), (mcoords, cs, g)) in owned_constraints
      ld = dof_at(sp, sx, sy)
      ld === nothing && continue
      if !iszero(l2own[ld])
        push!(entries, (ld, Int32[dof_at(sp, mc...) for mc in mcoords], cs, g))
      else
        push!(entries, (ld, zeros(Int32, length(mcoords)), zeros(length(mcoords)), 0.0))
      end
    end
    sort!(entries; by = first)
    map(k -> getindex.(entries, k), (1, 2, 3, 4))
  end |> tuple_of_arrays
  sDOF_to_DOFs, sDOF_to_coeffs_in = map(Table, sDOF_to_DOFs), map(Table, sDOF_to_coeffs_in)

  _, _, _, mDOF_to_dof, sDOF_to_dof, sDOF_to_mdofs, sDOF_to_coeffs, sDOF_to_offsets =
    generate_distributed_constraints(cell_gids, spaces, sDOF_to_dof_in, sDOF_to_DOFs, sDOF_to_coeffs_in)
  _, _, _, _, sDOF_to_dof_a, sDOF_to_mdofs_a, sDOF_to_coeffs_a, sDOF_to_offsets_a =
    generate_distributed_constraints(cell_gids, spaces, sDOF_to_dof_in, sDOF_to_DOFs, sDOF_to_coeffs_in, sDOF_to_offsets_in)

  # Every part that has a slave (as owner or as ghost) gets its row
  map(spaces, sDOF_to_dof, sDOF_to_mdofs, sDOF_to_coeffs, mDOF_to_dof) do sp, sdofs, smdofs, scoeffs, mdof_to_dof
    for ((sx, sy), (mcoords, cs, _)) in owned_constraints
      dof_at(sp, sx, sy) === nothing && continue
      mdofs = [something(dof_at(sp, mc...), 0) for mc in mcoords] # 0 when fictitious
      @test slave_data(sp, sdofs, smdofs, scoeffs, mdof_to_dof, sx, sy) == sort(collect(zip(mdofs, cs)))
    end
  end

  # Offsets: zero if not given. Otherwise, every part gets the owner's, with the same rows.
  map(o -> (@test all(iszero, o)), sDOF_to_offsets)
  map(spaces, sDOF_to_dof_a, sDOF_to_offsets_a) do sp, sdofs, offsets
    for (ld, g) in zip(sdofs, offsets)
      c = get_node_coordinates(get_triangulation(sp))[ld]
      @test g == owned_constraints[(c[1], c[2])][3]
    end
  end
  map(sDOF_to_mdofs, sDOF_to_mdofs_a, sDOF_to_coeffs, sDOF_to_coeffs_a) do m, ma, c, ca
    @test m == ma && c == ca
  end
end

# The tests below call `close_distributed_constraints` on hand-built index partitions.
# The data is given for the first ranks, the other ranks are empty.
on_rank(data, r) = (r <= length(data)) ? data[r] : empty(first(data))
indices(ranks, n, l2g, l2o) = PRange(map(r -> LocalIndices(n, r, on_rank(l2g, r), on_rank(l2o, r)), ranks))
tables(ranks, rows) = map(r -> Table(on_rank(rows, r)), ranks)

# A chain of constraints that crosses two processor boundaries: three rounds.
#
# DOF gids: slaves S=1 (rank 1), M=2 (rank 2), N=3 (rank 3) | masters C=4 (rank 1), A=5, B=6 (rank 3)
# Rows:     S -> 0.5 M + 0.5 C + 1 ;  M -> N + 2 ;  N -> 0.5 A + 0.5 B + 4
# Closed:   S -> 0.5 C + 0.25 A + 0.25 B + 4 ;  M, N -> 0.5 A + 0.5 B + (6, 4)
function test_chain_across_processors(ranks)
  l2g = [[1, 4, 2], [2, 3, 1], [3, 5, 6, 1]]
  l2o = [Int32[1, 1, 2], Int32[2, 3, 1], Int32[3, 3, 3, 1]]
  s2D = [[1, 3], [1, 2, 3], [1, 4]] # Local slaves, as local DOF ids
  DOF_gids  = indices(ranks, 6, l2g, l2o)
  sDOF_gids = indices(ranks, 3, map(getindex, l2g, s2D), map(getindex, l2o, s2D))
  # Owned rows in local DOF ids, ghost rows are empty
  DOFs    = tables(ranks, [[Int32[3, 2], Int32[]], [Int32[2], Int32[], Int32[]], [Int32[2, 3], Int32[]]])
  coeffs  = tables(ranks, [[[0.5, 0.5], Float64[]], [[1.0], Float64[], Float64[]], [[0.5, 0.5], Float64[]]])
  offsets = map(r -> on_rank([[1.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0]], r), ranks)

  @test_throws ErrorException close_distributed_constraints(sDOF_gids, DOF_gids, DOFs, coeffs; max_rounds = 2)
  gids, coeffs, offsets = close_distributed_constraints(sDOF_gids, DOF_gids, DOFs, coeffs, offsets; max_rounds = 3)

  # Every part that has a slave (as owner or as ghost) gets its closed row, in DOF gids
  rows = Dict(1 => [4 => 0.5, 5 => 0.25, 6 => 0.25], 2 => [5 => 0.5, 6 => 0.5], 3 => [5 => 0.5, 6 => 0.5])
  map(gids, coeffs, offsets, partition(sDOF_gids)) do gids, coeffs, offsets, sDOF_ids
    for (s, sgid) in enumerate(local_to_global(sDOF_ids))
      @test map(Pair, dataview(gids, s), dataview(coeffs, s)) == rows[sgid]
      @test offsets[s] == Dict(1 => 4.0, 2 => 6.0, 3 => 4.0)[sgid]
    end
  end
end

# Chains inside one processor are closed in one round, and cycles are detected.
function test_chains_and_cycles(ranks)
  # DOF gids: slaves S1, S2, S3 = 1, 2, 3 (rank 1) | master M = 4 (rank 2)
  # Rows: S1 -> 0.5 S3 + 0.5 S2 + 1 ; S2 -> S3 ; S3 -> 2 M + 3. All of them close to 2 M.
  DOF_gids  = indices(ranks, 4, [[1, 2, 3, 4], [4]], [Int32[1, 1, 1, 2], Int32[2]])
  sDOF_gids = indices(ranks, 3, [[1, 2, 3], Int[]], [Int32[1, 1, 1], Int32[]])
  DOFs    = tables(ranks, [[Int32[3, 2], Int32[3], Int32[4]], Vector{Int32}[]])
  coeffs  = tables(ranks, [[[0.5, 0.5], [1.0], [2.0]], Vector{Float64}[]])
  offsets = map(r -> on_rank([[1.0, 0.0, 3.0], Float64[]], r), ranks)
  gids, coeffs, offsets = close_distributed_constraints(sDOF_gids, DOF_gids, DOFs, coeffs, offsets; max_rounds = 1)
  map(gids, coeffs, offsets, ranks) do gids, coeffs, offsets, r
    r == 1 && @test gids.data == [4, 4, 4] && coeffs.data == [2.0, 2.0, 2.0] && offsets == [4.0, 3.0, 3.0]
  end

  # Cycle inside one processor: S1 -> S2 -> S1. Only that processor errors: With MPI 
  # that aborts the run, so it cannot be tested there.
  if !isa(ranks, MPIArray)
    DOFs   = tables(ranks, [[Int32[2], Int32[1], Int32[4]], Vector{Int32}[]])
    coeffs = tables(ranks, [[[1.0], [1.0], [2.0]], Vector{Float64}[]])
    @test_throws ErrorException close_distributed_constraints(sDOF_gids, DOF_gids, DOFs, coeffs)
  end

  # Cycle across processors: S (rank 1) -> M (rank 2) -> S
  DOF_gids = indices(ranks, 2, [[1, 2], [2, 1]], [Int32[1, 2], Int32[2, 1]])
  DOFs   = tables(ranks, [[Int32[2], Int32[]], [Int32[2], Int32[]]])
  coeffs = tables(ranks, [[[1.0], Float64[]], [[1.0], Float64[]]])
  @test_throws ErrorException close_distributed_constraints(DOF_gids, DOF_gids, DOFs, coeffs)
end

function main(distribute, parts)
  test_mesh_constraints(distribute, parts)

  ranks = distribute(LinearIndices((prod(parts),)))
  length(ranks) >= 3 && test_chain_across_processors(ranks)
  length(ranks) >= 2 && test_chains_and_cycles(ranks)
end

end # module
