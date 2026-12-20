module ConstraintsTestsSeq

using PartitionedArrays
include("../ConstraintsTests.jl")

with_debug() do distribute
  ConstraintsTests.main(distribute,(2,1))
  ConstraintsTests.main(distribute,(2,2))
end

end # module
