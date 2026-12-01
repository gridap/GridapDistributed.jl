module PArraysExtrasMPIDriver

using GridapDistributed
using PartitionedArrays
using MPI

include(joinpath(@__DIR__, "..", "..", "PArraysExtrasTests.jl"))

with_mpi() do distribute
  nprocs = MPI.Comm_size(MPI.COMM_WORLD)
  parts = nprocs == 4 ? (2, 2) : (1, 1)
  PArraysExtrasTests.main(distribute, parts)
end

end # module
