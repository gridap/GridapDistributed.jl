module GeometryTests

using Gridap
using GridapDistributed
using PartitionedArrays
using LinearAlgebra
using Test

using Gridap.Geometry

function test_local_part_face_labelings_consistency(lmodel::CartesianDiscreteModel{D},gids,gmodel) where {D}
  local_topology         = lmodel.grid_topology
  global_topology        = gmodel.grid_topology
  local_labelings        = lmodel.face_labeling
  global_labelings       = gmodel.face_labeling
  l_d_to_dface_to_entity = local_labelings.d_to_dface_to_entity
  g_d_to_dface_to_entity = global_labelings.d_to_dface_to_entity
  loc_to_glo             = local_to_global(gids)
  #traverse local cells
  for cell_lid=1:num_cells(lmodel)
    cell_gid=loc_to_glo[cell_lid]
    for d = 0:D-1
      local_cell_to_faces = local_topology.n_m_to_nface_to_mfaces[D+1,d+1]
      global_cell_to_faces = global_topology.n_m_to_nface_to_mfaces[D+1,d+1]
      la = local_cell_to_faces.ptrs[cell_lid]
      lb = local_cell_to_faces.ptrs[cell_lid+1]
      ga = global_cell_to_faces.ptrs[cell_gid]
      gb = global_cell_to_faces.ptrs[cell_gid+1]
      @assert (lb-la)==(gb-ga)
      for i = 0:lb-la-1
        face_lid = local_cell_to_faces.data[la+i]
        face_gid = global_cell_to_faces.data[ga+i]
        local_entity = l_d_to_dface_to_entity[d+1][face_lid]
        global_entity = g_d_to_dface_to_entity[d+1][face_gid]
        if (local_entity != global_entity)
          return false
        end
      end
    end
  end
  return true
end

function test_model(model)
  D = num_cell_dims(model)

  grid = get_grid(model)
  labels = get_grid(model)

  topo = get_grid_topology(model)
  GridapDistributed.isconsistent_faces(topo)

  for d in 0:D
    fgids = get_face_gids(model,d)
    trian = Triangulation(no_ghost,ReferenceFE{d},model)
    @test num_cells(trian) == length(fgids)
    trian = Triangulation(with_ghost,ReferenceFE{d},model)
    @test num_cells(trian) == length(fgids)
  end

  Ω = Triangulation(with_ghost,model)
  @test num_cells(Ω) == num_cells(model)

  Ω = Triangulation(no_ghost,model)
  @test num_cells(Ω) == num_cells(model)

  Γ = Boundary(with_ghost,model,tags="boundary")
  nbfacets = num_cells(Γ)

  Γ = Boundary(no_ghost,model,tags="boundary")
  @test num_cells(Γ) == nbfacets

  # Assembly strategies select the local cells of a triangulation: ghost cells are
  # kept for LocallyAssembled, and dropped for Assembled and SubAssembled.
  nlocal(t) = map(num_cells,local_views(t))
  same(a,b) = reduce(&,map(==,a,b),init=true)
  @test same(nlocal(Triangulation(LocallyAssembled(),model)),nlocal(Triangulation(with_ghost,model)))
  @test same(nlocal(Triangulation(Assembled(),model)),nlocal(Triangulation(no_ghost,model)))
  @test same(nlocal(Triangulation(SubAssembled(),model)),nlocal(Triangulation(no_ghost,model)))

  return true
end

function main_cartesian(distribute,parts)
  ranks = distribute(LinearIndices((prod(parts),)))
  output = mkpath(joinpath(@__DIR__,"output"))

  if length(parts) == 2
    domain = (0,4,0,4)
    cells = (4,4)
  elseif length(parts) == 3
    domain = (0,4,0,4,0,4)
    cells = (4,4,4)
  end

  model = CartesianDiscreteModel(ranks,parts,domain,cells)
  writevtk(model,joinpath(output,"model"))

  @test test_model(model)
  @test num_cells(model) == prod(cells)
  @test num_vertices(model) == prod(cells .+ 1)
  @test num_cell_dims(model) == length(cells)
  @test num_point_dims(model) == length(cells)

  gmodel = CartesianDiscreteModel(domain,cells)

  if length(cells) == 2 && prod(cells) == 16
    smodel = simplexify(gmodel)
    if length(parts) == 4
      cell_to_part = [
        1,1,1,1,1,1,1,1,
        1,2,2,2,2,2,2,3,
        3,3,3,3,3,3,3,3,
        3,3,4,4,4,4,4,4]
    else
      cell_to_part = fill(1,num_cells(smodel))
    end
    cell_graph = GridapDistributed.compute_cell_graph(smodel)
    @test LinearAlgebra.issymmetric(cell_graph)
    @test LinearAlgebra.ishermitian(cell_graph)
    dmodel = DiscreteModel(ranks,smodel,cell_to_part)
    writevtk(dmodel,joinpath(output,"dmodel"))
  end

  cell_gids = get_cell_gids(model)
  map(local_views(model),partition(cell_gids)) do lmodel,gids
    @test test_local_part_face_labelings_consistency(lmodel,gids,gmodel)
  end

  function is_in(coords)
    R = 1.6
    n = length(coords)
    x = (1/n)*sum(coords) - 2.0
    d = x[1]^2 + x[2]^2 - R^2
    d < 0
  end

  cell_to_entity = map(local_views(model)) do model
    grid = get_grid(model)
    cell_to_coords = get_cell_coordinates(grid)
    cell_to_is_solid = lazy_map(is_in,cell_to_coords)
    cell_to_is_fluid = lazy_map(!,cell_to_is_solid)
    labels = get_face_labeling(model)
    cell_to_entity = labels.d_to_dface_to_entity[end]
    solid = maximum(cell_to_entity) + 1
    fluid = solid + 1
    cell_to_entity[Gridap.Arrays.collect1d(cell_to_is_solid)] .= solid
    cell_to_entity[Gridap.Arrays.collect1d(cell_to_is_fluid)] .= fluid
    add_tag!(labels,"solid",[solid])
    add_tag!(labels,"fluid",[fluid])
    cell_to_entity
  end
  cell_gids = get_cell_gids(model)
  consistent!(PVector(cell_to_entity,partition(cell_gids))) |> wait # Make tags consistent

  Ωs = Interior(model,tags="solid")
  Ωf = Interior(model,tags="fluid")
  Γfs = Interface(Ωf,Ωs)

  # CompositeTriangulations
  Γf = Boundary(Ωf)
  Λf = Skeleton(Ωf)
  Λs = Skeleton(Ωs)
  Γs = Boundary(Ωs)

  # Multiple ghost layers
  model = CartesianDiscreteModel(ranks,parts,domain,cells;ghost=map(i->2,parts))
  @test test_model(model)

  # Unstructured conversion
  model = Geometry.UnstructuredDiscreteModel(
    CartesianDiscreteModel(ranks,parts,domain,cells)
  )
  @test test_model(model)

  # Simplexify
  model = simplexify(
    CartesianDiscreteModel(ranks,parts,domain,cells)
  )
  @test test_model(model)

end

function main_polytopal(distribute,parts)
  ranks = distribute(LinearIndices((prod(parts),)))

  if length(parts) == 2
    domain = (0,4,0,4)
    cells = (4,4)
  elseif length(parts) == 3
    domain = (0,4,0,4,0,4)
    cells = (4,4,4)
  end

  model = Geometry.PolytopalDiscreteModel(
    CartesianDiscreteModel(ranks,parts,domain,cells)
  )
  @test test_model(model)

  model = Geometry.PolytopalDiscreteModel(
    simplexify(CartesianDiscreteModel(ranks,parts,domain,cells))
  )
  @test test_model(model)

end

function main(distribute,parts)
  main_cartesian(distribute,parts)
  main_polytopal(distribute,parts)
end

end # module
