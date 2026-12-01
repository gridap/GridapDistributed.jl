module HcurlProjectionMPIDriver

using GridapDistributed
using PartitionedArrays
const PArrays = PartitionedArrays
using MPI

include(joinpath(@__DIR__, "..", "..", "HcurlProjectionTests.jl"))

with_mpi() do distribute
  nprocs = MPI.Comm_size(MPI.COMM_WORLD)
  parts = nprocs == 4 ? (2, 2) : (1, 1)
  HcurlProjectionTests.main(distribute, parts)
  HcurlProjectionTests.main(distribute, (parts..., 1))
end

end # module
