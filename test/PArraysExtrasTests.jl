module PArraysExtrasTests

using Test, LinearAlgebra, SparseArrays, SparseMatricesCSR

using Gridap
using GridapDistributed
using PartitionedArrays
const PArrays = PartitionedArrays

# Every local row of B (own and ghost) is the matching row of the global matrix A_global
function test_rows_match_global(B,A_global)
  foreach(partition(B),partition(axes(B,1)),partition(axes(B,2))) do b, rows, cols
    I, J, V = findnz(b)
    b_global = sparse(I,local_to_global(cols)[J],V,size(b,1),size(A_global,2))
    @test b_global == A_global[local_to_global(rows),:]
  end
end

# Changes the values of A, not its sparsity pattern
function change_values!(A)
  foreach(a -> nonzeros(a) .= 2 .* nonzeros(a) .+ 1, partition(A))
  A
end

# B = consistent(A,rows_co), then the reuse path after changing the values of A
function test_consistent(A,rows_co)
  B = consistent(A,rows_co) |> fetch
  @test B.assembled
  @test partition(axes(B,1)) === rows_co
  @test PArrays.matching_own_indices(axes(B,2),axes(A,2))
  test_rows_match_global(B,centralize(A))

  B, cache = consistent(A,rows_co;reuse=true) |> fetch
  change_values!(A)
  consistent!(B,A,cache) |> wait
  test_rows_match_global(B,centralize(A))
  C = consistent(A,rows_co) |> fetch
  @test PArrays.matching_local_indices(axes(B,2),axes(C,2))
  foreach((b,c) -> @test(b == c),partition(B),partition(C))
  consistent!(B,A,cache) |> wait # Refilling twice does not accumulate
  test_rows_match_global(B,centralize(A))
end

function test_consistent_gd_matrix(ranks,parts,matrix_type)
  model = CartesianDiscreteModel(ranks,parts,(0,1,0,1),(8,8))
  reffe = ReferenceFE(lagrangian,Float64,2)
  V = TestFESpace(model,reffe;dirichlet_tags="boundary")
  U = TrialFESpace(V)
  dΩ = Measure(Triangulation(model),4)
  a(u,v) = ∫( ∇(v)⋅∇(u) )dΩ
  assem = SparseMatrixAssembler(matrix_type,Vector{Float64},U,V)

  # GD matrices have values in their ghost rows (partial sums left by the assembly), so
  # test_rows_match_global also checks that the ghost rows of A are ignored.
  A = assemble_matrix(a,assem,U,V)
  @test eltype(partition(A)) <: matrix_type
  dof_ids = partition(get_free_dof_ids(V))
  test_consistent(A,map(GridapDistributed.unpermute,dof_ids)) # Own-first rows
  test_consistent(A,dof_ids)                                  # Permuted rows
end

function test_consistent_pa_matrix(ranks,parts)
  I, J, V, rows, cols = laplacian_fem((10,10),parts,ranks)
  A = psparse(I,J,V,rows,cols;split_format=false) |> fetch
  rows_co = partition(axes(A,2))
  test_consistent(A,rows_co)

  # Same result as PartitionedArrays' split-format implementation
  A = psparse(I,J,V,rows,cols;split_format=false) |> fetch
  A_split = psparse(I,J,V,rows,cols) |> fetch
  B = consistent(A,rows_co) |> fetch
  B_split = consistent(A_split,rows_co) |> fetch
  @test PArrays.matching_local_indices(axes(B,2),axes(B_split,2))
  foreach((b,b_split) -> @test(b == b_split),partition(B),partition(B_split))
end

const SPARSE_TYPES = (
  SparseMatrixCSC{Float64,Int}, SparseMatrixCSC{Float64,Int32},
  SparseMatrixCSR{0,Float64,Int32}, SparseMatrixCSR{1,Float64,Int})

function test_split_to_sparse(a::PArrays.AbstractSplitMatrix)
  dense = Matrix(a) # Reference, through getindex
  for T in SPARSE_TYPES
    b = convert(T,a)
    @test b isa T
    @test b == dense
  end
end

function test_split_to_sparse(ranks,parts)
  # Split-format matrices built by PartitionedArrays: assembled, and sub-assembled
  # (non-empty ghost rows)
  I, J, V, rows, cols = laplacian_fem((10,10),parts,ranks)
  A = psparse(I,J,V,rows,cols) |> fetch
  A_sub = psparse(I,J,V,rows,cols;assemble=false) |> fetch
  foreach(test_split_to_sparse,partition(A))
  foreach(test_split_to_sparse,partition(A_sub))

  # Non-identity row/col permutations (GenericSplitMatrix), and CSR blocks
  oo = sparse([1,2,3,3],[1,2,1,3],[1.0,2.0,3.0,4.0],3,3)
  og = sparse([1,3],[2,1],[5.0,6.0],3,2)
  go = sparse([2],[3],[7.0],2,3)
  gg = sparse([1,2],[1,2],[8.0,9.0],2,2)
  a = PArrays.split_matrix(PArrays.split_matrix_blocks(oo,og,go,gg),[4,1,5,2,3],[2,5,1,4,3])
  @test a isa PArrays.GenericSplitMatrix
  test_split_to_sparse(a)
  csr(b) = convert(SparseMatrixCSR{1,Float64,Int},b)
  a = PArrays.split_matrix(PArrays.split_matrix_blocks(csr(oo),csr(og),csr(go),csr(gg)),1:5,1:5)
  test_split_to_sparse(a)
end

function main(distribute,parts)
  ranks = distribute(LinearIndices((prod(parts),)))
  @testset "consistent(::PSparseMatrix), non-split" begin
    test_consistent_gd_matrix(ranks,parts,SparseMatrixCSC{Float64,Int})
    test_consistent_gd_matrix(ranks,parts,SparseMatrixCSR{0,Float64,Int})
    test_consistent_gd_matrix(ranks,parts,SparseMatrixCSR{1,Float64,Int32})
    test_consistent_pa_matrix(ranks,parts)
  end
  @testset "convert(::Type{<:SparseMatrix},::AbstractSplitMatrix)" begin
    test_split_to_sparse(ranks,parts)
  end
end

end # module
