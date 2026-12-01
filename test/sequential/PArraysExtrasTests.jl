module PArraysExtrasTestsSeq
using PartitionedArrays
include("../PArraysExtrasTests.jl")
with_debug() do distribute
  PArraysExtrasTests.main(distribute,(2,2))
end
end # module
